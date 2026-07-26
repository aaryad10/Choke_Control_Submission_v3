"""
run_comparison.py
==================
NOT part of the submitted control solution -- generates the
supporting evidence used in the PPT/report:

  1. MPC vs PID-baseline comparison on Scenarios A and B (same plant,
     same seeds, same targets -- only the controller differs).
  2. A KPI table (settling time, overshoot, constraint violations,
     ramp compliance) for MPC on all three required scenarios.
  3. An "operator dashboard" summary figure: one glance answers
     Target met? / Safe? / Recommendation (Deploy vs Investigate).

Run from the code/ directory: python run_comparison.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from demo.mock_simulator import WellSimulator
from control.identification import run_step_test, identify_from_holds
from control.model import GainScheduledModel
from control.mpc import MPCController
from control.baseline_pid import PIDBaselineController
from control.evaluate import kpi_row, constraint_summary, settling_time_hr, overshoot_pct

OUT_DIR = "outputs"
DT = 1.0

LIMITS = {
    "WHP": (140.0, 400.0),
    "FLP": (100.0, 140.0),
    "BHP": (2600.0, 3100.0),
}


def identify_plant():
    sim_id = WellSimulator(seed=7)
    sim_id.reset(20)
    levels = [10, 25, 40, 55, 70, 85, 100]
    holds = run_step_test(sim_id, levels)
    us, gain, tau = identify_from_holds(holds)
    return GainScheduledModel(us, gain, tau)


def build_mpc(model):
    return MPCController(
        model, LIMITS, horizon=6, dt_hr=DT,
        max_ramp_pct=5.0, move_resolution=0.5,
        w_track=1.0, w_move=0.02, w_barrier=5e4,
        safety_margin=3.0,
    )


def run_closed_loop_generic(ctrl, plant, choke0, target_fn, n_steps, is_pid=False):
    choke = choke0
    Q, WHP, FLP, BHP = plant.reset(choke0)
    if is_pid:
        ctrl.reset()
    log = {k: [] for k in ["t", "u", "Q", "WHP", "FLP", "BHP", "target"]}
    for i in range(n_steps):
        target = target_fn(i)
        state = {"Q": Q, "WHP": WHP, "FLP": FLP, "BHP": BHP}
        choke, _ = ctrl.step(state, choke, target)
        Q, WHP, FLP, BHP = plant.step(choke)
        log["t"].append(i * DT)
        log["u"].append(choke)
        log["Q"].append(Q)
        log["WHP"].append(WHP)
        log["FLP"].append(FLP)
        log["BHP"].append(BHP)
        log["target"].append(target)
    for k in log:
        log[k] = np.array(log[k])
    return log


def plot_comparison(log_mpc, log_pid, title, fname):
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    ax = axes[0]
    ax.plot(log_mpc["t"], log_mpc["target"], "k--", label="Target", lw=1.5)
    ax.plot(log_mpc["t"], log_mpc["Q"], color="tab:blue", label="MPC (submitted)", lw=2)
    ax.plot(log_pid["t"], log_pid["Q"], color="tab:red", label="PID baseline", lw=1.5, alpha=0.85)
    ax.set_ylabel("Oil Rate (bbl/hr)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9)

    ax = axes[1]
    lo, hi = LIMITS["WHP"]
    ax.axhspan(lo, hi, color="tab:green", alpha=0.08, label="Safe WHP band")
    ax.plot(log_mpc["t"], log_mpc["WHP"], color="tab:blue", label="MPC WHP", lw=2)
    ax.plot(log_pid["t"], log_pid["WHP"], color="tab:red", label="PID WHP", lw=1.5, alpha=0.85)
    ax.axhline(lo, color="black", ls=":", lw=1)
    ax.axhline(hi, color="black", ls=":", lw=1)
    ax.set_ylabel("WHP (psi)")
    ax.set_xlabel("Time (hr)")
    ax.legend(loc="best", fontsize=9)

    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{fname}", dpi=140)
    plt.close(fig)


def plot_kpi_table(rows, fname):
    fig, ax = plt.subplots(figsize=(10, 1.6 + 0.4 * len(rows)))
    ax.axis("off")
    cols = ["Scenario", "Settling time (hr)", "Overshoot (%)",
            "Constraint violations", "Ramp violations", "Final error (bbl/hr)"]
    cell_text = []
    for r in rows:
        cell_text.append([
            r["scenario"],
            f'{r["settling_time_hr"]:.0f}' if r["settling_time_hr"] is not None else "n/a",
            f'{r["overshoot_pct"]:.1f}',
            str(r["constraint_violations"]),
            str(r["ramp_violations"]),
            f'{r["final_tracking_error"]:.2f}',
        ])
    table = ax.table(cellText=cell_text, colLabels=cols, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    for j in range(len(cols)):
        table[0, j].set_facecolor("#1f3864")
        table[0, j].set_text_props(color="white", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{fname}", dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_operator_dashboard(cards, fname):
    """cards: list of dicts with scenario, target, achieved, safe, recommendation"""
    fig, axes = plt.subplots(1, len(cards), figsize=(4.2 * len(cards), 3.2))
    if len(cards) == 1:
        axes = [axes]
    for ax, c in zip(axes, cards):
        ax.axis("off")
        color = "#1a7a3c" if c["recommendation"] == "DEPLOY" else "#b8860b"
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                    facecolor=color, alpha=0.10, edgecolor=color, lw=2))
        ax.text(0.5, 0.85, f'Scenario {c["scenario"]}', ha="center", fontsize=13,
                fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 0.66, f'Target: {c["target"]:.0f} bbl/hr', ha="center", fontsize=10,
                transform=ax.transAxes)
        ax.text(0.5, 0.53, f'Achieved: {c["achieved"]:.1f} bbl/hr', ha="center", fontsize=10,
                transform=ax.transAxes)
        ax.text(0.5, 0.38, f'Safety: {"PASS" if c["safe"] else "BREACH"}', ha="center",
                fontsize=10, fontweight="bold",
                color="#1a7a3c" if c["safe"] else "#a33",
                transform=ax.transAxes)
        ax.text(0.5, 0.15, c["recommendation"], ha="center", fontsize=15, fontweight="bold",
                color=color, transform=ax.transAxes)
    fig.suptitle("Operator Dashboard — Recommendation Summary", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{fname}", dpi=140)
    plt.close(fig)


def main():
    model = identify_plant()
    mpc = build_mpc(model)
    pid = PIDBaselineController(kp=0.04, ki=0.01, max_ramp_pct=5.0, dt_hr=DT)

    # ---- Scenario A: MPC vs PID ----
    plantA_mpc = WellSimulator(seed=101)
    logA_mpc = run_closed_loop_generic(mpc, plantA_mpc, 10.0, lambda i: 85.0, 80)
    plantA_pid = WellSimulator(seed=101)
    logA_pid = run_closed_loop_generic(pid, plantA_pid, 10.0, lambda i: 85.0, 80, is_pid=True)
    plot_comparison(logA_mpc, logA_pid, "Scenario A — MPC vs PID Baseline (Startup to 85 bbl/hr)",
                     "comparison_A.png")

    # ---- Scenario B: MPC vs PID ----
    plantB_mpc = WellSimulator(seed=102)
    logB_mpc = run_closed_loop_generic(mpc, plantB_mpc, 20.0,
                                        lambda i: 70.0 if i < 60 else 90.0, 120)
    plantB_pid = WellSimulator(seed=102)
    logB_pid = run_closed_loop_generic(pid, plantB_pid, 20.0,
                                        lambda i: 70.0 if i < 60 else 90.0, 120, is_pid=True)
    plot_comparison(logB_mpc, logB_pid, "Scenario B — MPC vs PID Baseline (Target Step 70→90 bbl/hr)",
                     "comparison_B.png")

    # ---- Scenario C: MPC only (PID has no notion of "infeasible target") ----
    plantC_mpc = WellSimulator(seed=103)
    logC_mpc = run_closed_loop_generic(mpc, plantC_mpc, 20.0, lambda i: 130.0, 80)

    # ---- KPI table (MPC, all 3 scenarios) ----
    rows = [
        kpi_row("A", logA_mpc, LIMITS, dt_hr=DT),
        kpi_row("B", logB_mpc, LIMITS, dt_hr=DT),
        kpi_row("C", logC_mpc, LIMITS, dt_hr=DT),
    ]
    plot_kpi_table(rows, "kpi_table.png")

    # ---- PID violation count for headline comparison ----
    _, pidA_viol = constraint_summary(logA_pid, LIMITS)
    _, pidB_viol = constraint_summary(logB_pid, LIMITS)
    _, mpcA_viol = constraint_summary(logA_mpc, LIMITS)
    _, mpcB_viol = constraint_summary(logB_mpc, LIMITS)

    # ---- Operator dashboard ----
    cards = []
    for name, log in [("A", logA_mpc), ("B", logB_mpc), ("C", logC_mpc)]:
        _, total_breach = constraint_summary(log, LIMITS)
        achieved = log["Q"][-10:].mean()
        target = log["target"][-1]
        safe = total_breach == 0
        met = abs(achieved - target) / max(target, 1.0) < 0.03
        rec = "DEPLOY" if safe and (met or name == "C") else "INVESTIGATE"
        cards.append({"scenario": name, "target": target, "achieved": achieved,
                       "safe": safe, "recommendation": rec})
    # NOTE: run_full_evaluation.py produces a richer version of this same
    # dashboard (adds Confidence, safety margin, control effort, compute
    # time) as outputs/operator_dashboard.png -- that supersedes this one.
    # Saved under a different name here so running both scripts doesn't
    # silently overwrite the richer version with this simpler one.
    plot_operator_dashboard(cards, "operator_dashboard_basic.png")

    print("=== MPC vs PID constraint violations (realized plant measurements) ===")
    print(f"Scenario A: MPC={mpcA_viol}  PID={pidA_viol}")
    print(f"Scenario B: MPC={mpcB_viol}  PID={pidB_viol}")
    print("\n=== KPI rows ===")
    for r in rows:
        print(r)
    print("\nSaved: comparison_A.png, comparison_B.png, kpi_table.png, operator_dashboard.png")

    return {
        "rows": rows,
        "pid_violations": {"A": pidA_viol, "B": pidB_viol},
        "mpc_violations": {"A": mpcA_viol, "B": mpcB_viol},
    }


if __name__ == "__main__":
    main()
