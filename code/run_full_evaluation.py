"""
run_full_evaluation.py
=======================
Ties verification + confidence + industrial KPIs together into the
final operator-facing outputs. This supersedes the dashboard portion
of run_comparison.py with a richer one (adds Confidence, computation
time, safety margin, control effort) while leaving run_comparison.py
itself untouched (it's still the source of the MPC-vs-PID evidence).

Run from the code/ directory: python run_full_evaluation.py
"""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from demo.mock_simulator import WellSimulator
from control.identification import run_step_test, identify_from_holds
from control.model import GainScheduledModel
from control.mpc import MPCController
from control import verification, confidence as conf_mod, industrial_kpis as ikpi
from control.evaluate import constraint_summary

OUT_DIR = "outputs"
DT = 1.0
LIMITS = {"WHP": (140.0, 400.0), "FLP": (100.0, 140.0), "BHP": (2600.0, 3100.0)}
HORIZON = 6
MAX_RAMP = 5.0
MOVE_RES = 0.5
SAFETY_MARGIN = 3.0


def identify_and_verify():
    sim_id = WellSimulator(seed=7)
    sim_id.reset(20)
    levels = [10, 25, 40, 55, 70, 85, 100]
    holds = run_step_test(sim_id, levels)
    us, gain_table, tau_table = identify_from_holds(holds)
    model = GainScheduledModel(us, gain_table, tau_table)

    checks = verification.run_all_checks(holds, us, gain_table, tau_table,
                                          simulator=WellSimulator(seed=999))
    report = verification.format_report(checks)

    # pull the low-SNR output list straight out of the fit-quality check's
    # detail text is fragile; recompute the same way verification.py does
    fit_check = next(c for c in checks if "fit quality" in c["name"])
    low_snr_outputs = []
    for out in ("Q", "WHP", "FLP", "BHP"):
        if f"'{out}'" in fit_check["detail"] and "noise-dominated" in fit_check["detail"]:
            low_snr_outputs.append(out)

    from control.identification import fit_fopdt, _fopdt
    fit_quality = {k: [] for k in ("Q", "WHP", "FLP", "BHP")}
    for h in holds:
        t = h["t"]
        for k in fit_quality:
            y = h[k]
            y0, yss, tau = fit_fopdt(t, y)
            yhat = _fopdt(t, y0, yss, tau)
            ss_res = np.sum((y - yhat) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            fit_quality[k].append(1 - ss_res / max(ss_tot, 1e-9))
    fit_quality = {k: float(np.median(v)) for k, v in fit_quality.items()}

    return model, checks, report, fit_quality, low_snr_outputs


def run_closed_loop_timed(ctrl, plant, choke0, target_fn, n_steps):
    choke = choke0
    Q, WHP, FLP, BHP = plant.reset(choke0)
    log = {k: [] for k in ["t", "u", "Q", "WHP", "FLP", "BHP", "target"]}
    step_times = []
    for i in range(n_steps):
        target = target_fn(i)
        state = {"Q": Q, "WHP": WHP, "FLP": FLP, "BHP": BHP}
        t0 = time.perf_counter()
        choke, info = ctrl.step(state, choke, target)
        step_times.append(time.perf_counter() - t0)
        Q, WHP, FLP, BHP = plant.step(choke)
        log["t"].append(i * DT); log["u"].append(choke)
        log["Q"].append(Q); log["WHP"].append(WHP); log["FLP"].append(FLP); log["BHP"].append(BHP)
        log["target"].append(target)
    for k in log:
        log[k] = np.array(log[k])
    return log, step_times


def plot_enhanced_dashboard(cards, fname):
    fig, axes = plt.subplots(1, len(cards), figsize=(4.6 * len(cards), 4.2))
    if len(cards) == 1:
        axes = [axes]
    for ax, c in zip(axes, cards):
        ax.axis("off")
        color = {"HIGH": "#1a7a3c", "MEDIUM": "#b8860b", "LOW": "#a33"}[c["confidence"]]
        rec_color = "#1a7a3c" if c["recommendation"] == "DEPLOY" else "#b8860b"
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                    facecolor=rec_color, alpha=0.08, edgecolor=rec_color, lw=2))
        y = 0.95
        ax.text(0.5, y, f'Scenario {c["scenario"]}', ha="center", fontsize=13, fontweight="bold", transform=ax.transAxes); y -= 0.12
        ax.text(0.5, y, f'Target: {c["target"]:.0f} bbl/hr   ->   Achieved: {c["achieved"]:.1f} bbl/hr',
                ha="center", fontsize=9.3, transform=ax.transAxes); y -= 0.11
        ax.text(0.5, y, f'Safety margin (min): {c["min_margin"]*100:.0f}% of band',
                ha="center", fontsize=9.3, transform=ax.transAxes); y -= 0.10
        ax.text(0.5, y, f'Control effort: {c["effort"]:.0f}% total move, avg {c["avg_move"]:.2f}%/step',
                ha="center", fontsize=9.3, transform=ax.transAxes); y -= 0.10
        ax.text(0.5, y, f'Compute: {c["comp_ms"]:.2f} ms/step',
                ha="center", fontsize=9.3, transform=ax.transAxes); y -= 0.13
        ax.text(0.5, y, f'Confidence: {c["confidence"]}', ha="center", fontsize=12, fontweight="bold",
                color=color, transform=ax.transAxes); y -= 0.10
        reason_wrapped = c["confidence_reason"]
        if len(reason_wrapped) > 62:
            reason_wrapped = reason_wrapped[:62] + "..."
        ax.text(0.5, y, reason_wrapped, ha="center", fontsize=7.5, color="#444",
                transform=ax.transAxes)
        ax.text(0.5, 0.05, c["recommendation"], ha="center", fontsize=15, fontweight="bold",
                color=rec_color, transform=ax.transAxes)
    fig.suptitle("Operator Dashboard — Recommendation, Confidence & Operational KPIs", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{fname}", dpi=140)
    plt.close(fig)


def plot_industrial_kpi_table(rows, fname):
    fig, ax = plt.subplots(figsize=(12.5, 1.6 + 0.4 * len(rows)))
    ax.axis("off")
    cols = ["Scenario", "Constraint\nviolations", "Min safety\nmargin (%)",
            "Total actuator\nmovement (%)", "Sum sq.\nmove", "Mean compute\n(ms/step)",
            "Max compute\n(ms/step)", "Trajectories\nevaluated"]
    cell_text = [[r[c] for c in
                  ["scenario", "violations", "min_margin", "movement", "sum_sq", "mean_ms", "max_ms", "trajectories"]]
                 for r in rows]
    table = ax.table(cellText=cell_text, colLabels=cols, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 2.0)
    for j in range(len(cols)):
        table[0, j].set_facecolor("#1f3864")
        table[0, j].set_text_props(color="white", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{fname}", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    model, checks, ver_report, fit_quality, low_snr_outputs = identify_and_verify()
    print(ver_report)

    ctrl = MPCController(model, LIMITS, horizon=HORIZON, dt_hr=DT,
                          max_ramp_pct=MAX_RAMP, move_resolution=MOVE_RES,
                          w_track=1.0, w_move=0.02, w_barrier=5e4,
                          safety_margin=SAFETY_MARGIN)
    n_candidates = len(ctrl._candidate_moves())

    scenarios = [
        ("A", 10.0, (lambda i: 85.0), 80, 101),
        ("B", 20.0, (lambda i: 70.0 if i < 60 else 90.0), 120, 102),
        ("C", 20.0, (lambda i: 130.0), 80, 103),
    ]

    cards, ikpi_rows = [], []
    for name, choke0, target_fn, n_steps, seed in scenarios:
        plant = WellSimulator(seed=seed)
        log, step_times = run_closed_loop_timed(ctrl, plant, choke0, target_fn, n_steps)

        _, total_breach = constraint_summary(log, LIMITS)
        sm = ikpi.safety_margin_stats(log, LIMITS)
        ce = ikpi.control_effort(log)
        ct = ikpi.computation_time_stats(step_times)
        opt = ikpi.optimization_search_stats(n_candidates, n_steps, HORIZON)

        final_state = {"WHP": log["WHP"][-1], "FLP": log["FLP"][-1], "BHP": log["BHP"][-1]}
        final_u = log["u"][-1]
        target_feasible = abs(log["Q"][-10:].mean() - log["target"][-1]) / max(log["target"][-1], 1.0) < 0.05
        m_conf = conf_mod.model_confidence(final_u, model, fit_quality, known_low_snr_outputs=low_snr_outputs)
        c_conf = conf_mod.controller_confidence(final_state, LIMITS, margin_used=SAFETY_MARGIN)
        overall = conf_mod.overall_confidence(m_conf, c_conf, target_feasible=target_feasible)

        achieved = log["Q"][-10:].mean()
        target = log["target"][-1]
        safe = total_breach == 0
        rec = "DEPLOY" if safe and overall["label"] != "LOW" else "INVESTIGATE"

        cards.append({
            "scenario": name, "target": target, "achieved": achieved,
            "min_margin": sm["min_safety_margin_frac"], "effort": ce["total_abs_movement_pct"],
            "avg_move": ce["avg_abs_move_per_step_pct"], "comp_ms": ct["mean_ms"],
            "confidence": overall["label"], "confidence_reason": overall["reasons"][0],
            "recommendation": rec,
        })
        ikpi_rows.append({
            "scenario": name, "violations": str(total_breach),
            "min_margin": f'{sm["min_safety_margin_frac"]*100:.1f}',
            "movement": f'{ce["total_abs_movement_pct"]:.1f}',
            "sum_sq": f'{ce["sum_sq_move"]:.1f}',
            "mean_ms": f'{ct["mean_ms"]:.3f}',
            "max_ms": f'{ct["max_ms"]:.3f}',
            "trajectories": str(opt["total_trajectories_evaluated"]),
        })

        print(f"\nScenario {name}: confidence={overall['label']} "
              f"(model={overall['model_confidence']}, controller={overall['controller_confidence']})")
        for r in overall["reasons"]:
            print(f"   - {r}")

    plot_enhanced_dashboard(cards, "operator_dashboard.png")
    plot_industrial_kpi_table(ikpi_rows, "industrial_kpi_table.png")

    print("\nSaved: outputs/operator_dashboard.png (enhanced), outputs/industrial_kpi_table.png")
    return cards, ikpi_rows


if __name__ == "__main__":
    main()
