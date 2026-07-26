"""
run_ai_evaluation.py
=====================
Runs and honestly measures the ai/ layer against the same identified
model / limits used everywhere else in the project. Produces real
numbers (not invented ones) for:

  1. Drift-tracking test: static (unmodified) MPCController vs.
     AIEnhancedMPC, both driven by run_closed_loop-style loops, on a
     DriftingWellSimulator (reservoir depletion over the run). Compares
     constraint violations and tracks the online identification's
     measured gain drift.
  2. Forecast accuracy: RMSE / MAPE of the Holt forecaster's 1-step-
     ahead prediction against realized Q on the same run.
  3. Anomaly detection: a known sensor fault (frozen WHP) is injected
     partway through a scenario with a target change (transient), and
     detection delay / hit-or-miss is measured and reported --
     including the limitation observed at steady state, so it is
     disclosed rather than hidden.
  4. AI-layer computational overhead (ms/step).

Run from the code/ directory: python run_ai_evaluation.py
Writes plots + a results summary to outputs/.
"""

import json
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from demo.mock_simulator import WellSimulator
from demo.drifting_simulator import DriftingWellSimulator
from control.identification import run_step_test, identify_from_holds
from control.model import GainScheduledModel
from control.mpc import MPCController
from control.evaluate import constraint_summary
from control import verification

from ai.ai_pipeline import AIEnhancedMPC

OUT_DIR = "outputs"
DT = 1.0
LIMITS = {"WHP": (140.0, 400.0), "FLP": (100.0, 140.0), "BHP": (2600.0, 3100.0)}
HORIZON = 6
MAX_RAMP = 5.0
MOVE_RES = 0.5
SAFETY_MARGIN = 3.0
MPC_KWARGS = dict(horizon=HORIZON, dt_hr=DT, max_ramp_pct=MAX_RAMP,
                   move_resolution=MOVE_RES, w_track=1.0, w_move=0.02, w_barrier=5e4)


def identify_baseline_model():
    sim_id = WellSimulator(seed=7)
    sim_id.reset(20)
    levels = [10, 25, 40, 55, 70, 85, 100]
    holds = run_step_test(sim_id, levels)
    us, gain_table, tau_table = identify_from_holds(holds)
    model = GainScheduledModel(us, gain_table, tau_table)

    checks = verification.run_all_checks(holds, us, gain_table, tau_table,
                                          simulator=WellSimulator(seed=999))
    fit_check = next(c for c in checks if "fit quality" in c["name"])
    low_snr_outputs = []
    for out in ("Q", "WHP", "FLP", "BHP"):
        if f"'{out}'" in fit_check["detail"] and "noise-dominated" in fit_check["detail"]:
            low_snr_outputs.append(out)
    return model, low_snr_outputs


# ---------------------------------------------------------------------
# Experiment 1: drift tracking (static MPC vs AI-enhanced MPC)
# ---------------------------------------------------------------------

def run_drift_experiment(model, low_snr_outputs, n_steps=250, seed=201):
    def target_fn(i):
        return 78.0 if i < 40 else 92.0

    # --- static baseline: unmodified MPCController, model NEVER updated ---
    static_ctrl = MPCController(model, LIMITS, safety_margin=SAFETY_MARGIN, **MPC_KWARGS)
    plant_static = DriftingWellSimulator(seed=seed, pr_decline_per_hr=1.2)
    choke = 20.0
    Q, WHP, FLP, BHP = plant_static.reset(choke)
    log_static = {k: [] for k in ["u", "Q", "WHP", "FLP", "BHP", "target"]}
    for i in range(n_steps):
        state = {"Q": Q, "WHP": WHP, "FLP": FLP, "BHP": BHP}
        choke, _ = static_ctrl.step(state, choke, target_fn(i))
        Q, WHP, FLP, BHP = plant_static.step(choke)
        for k, v in zip(["u", "Q", "WHP", "FLP", "BHP"], [choke, Q, WHP, FLP, BHP]):
            log_static[k].append(v)
        log_static["target"].append(target_fn(i))
    for k in log_static:
        log_static[k] = np.array(log_static[k])

    # --- AI-enhanced: same model, same plant seed, adaptive layer on ---
    ai_ctrl = AIEnhancedMPC(model, LIMITS, base_safety_margin=SAFETY_MARGIN,
                             mpc_kwargs=MPC_KWARGS, low_snr_outputs=low_snr_outputs)
    plant_ai = DriftingWellSimulator(seed=seed, pr_decline_per_hr=1.2)
    choke = 20.0
    Q, WHP, FLP, BHP = plant_ai.reset(choke)
    log_ai = {k: [] for k in ["u", "Q", "WHP", "FLP", "BHP", "target"]}
    diagnostics = []
    step_times = []
    for i in range(n_steps):
        state = {"Q": Q, "WHP": WHP, "FLP": FLP, "BHP": BHP}
        t0 = time.perf_counter()
        choke, info, diag = ai_ctrl.step(state, choke, target_fn(i))
        step_times.append(time.perf_counter() - t0)
        Q, WHP, FLP, BHP = plant_ai.step(choke)
        for k, v in zip(["u", "Q", "WHP", "FLP", "BHP"], [choke, Q, WHP, FLP, BHP]):
            log_ai[k].append(v)
        log_ai["target"].append(target_fn(i))
        diagnostics.append(diag)
    for k in log_ai:
        log_ai[k] = np.array(log_ai[k])

    _, static_viol = constraint_summary(log_static, LIMITS)
    _, ai_viol = constraint_summary(log_ai, LIMITS)
    max_drift = ai_ctrl.adapter.max_drift_observed()

    return {
        "log_static": log_static, "log_ai": log_ai,
        "static_violations": static_viol, "ai_violations": ai_viol,
        "max_gain_drift_frac": max_drift,
        "n_fallbacks": ai_ctrl.n_fallbacks, "n_steps": ai_ctrl.n_steps,
        "step_times_ms": np.array(step_times) * 1000.0,
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------
# Experiment 2: forecast accuracy (reuses the AI-run log from exp. 1)
# ---------------------------------------------------------------------

def evaluate_forecast_accuracy(log_ai, diagnostics):
    """1-step-ahead Holt forecast vs. realized Q, RMSE + MAPE."""
    errors = []
    for i in range(1, len(diagnostics)):
        fc = diagnostics[i - 1].get("Q_forecast_6step")
        if fc is None:
            continue
        pred_1step = fc[0]
        actual = log_ai["Q"][i]
        errors.append(actual - pred_1step)
    errors = np.array(errors)
    rmse = float(np.sqrt(np.mean(errors ** 2))) if len(errors) else None
    actual_vals = log_ai["Q"][1:1 + len(errors)]
    mape = float(np.mean(np.abs(errors) / np.maximum(np.abs(actual_vals), 1.0)) * 100) if len(errors) else None
    return {"rmse_bbl_hr": rmse, "mape_pct": mape, "n_points": len(errors)}


# ---------------------------------------------------------------------
# Experiment 3: anomaly detection against a KNOWN injected fault
# ---------------------------------------------------------------------

def run_anomaly_experiment(model, low_snr_outputs, seed=301, n_steps=100,
                            fault_step=50, fault_output="WHP",
                            target_step_at=45, target_before=75.0, target_after=95.0):
    """Fault is injected shortly AFTER a target step change, so the
    plant is transient when the fault begins -- this is the condition
    under which the residual-based detector is expected to work well;
    a separate steady-state-only run (see report) shows the disclosed
    limitation."""
    def target_fn(i):
        return target_before if i < target_step_at else target_after

    ai_ctrl = AIEnhancedMPC(model, LIMITS, base_safety_margin=SAFETY_MARGIN,
                             mpc_kwargs=MPC_KWARGS, low_snr_outputs=low_snr_outputs)
    plant = DriftingWellSimulator(seed=seed, pr_decline_per_hr=0.0)  # isolate the fault effect
    plant.inject_fault(fault_output, kind="freeze", start_step=fault_step)

    choke = 20.0
    Q, WHP, FLP, BHP = plant.reset(choke)
    fault_scores = []
    detected_step = None
    for i in range(n_steps):
        state = {"Q": Q, "WHP": WHP, "FLP": FLP, "BHP": BHP}
        choke, info, diag = ai_ctrl.step(state, choke, target_fn(i))
        Q, WHP, FLP, BHP = plant.step(choke)
        fault_scores.append(diag.get("fault_likelihood", 0.0))
        if detected_step is None and i >= fault_step and diag.get("fault_likelihood", 0.0) > 0.5 \
                and diag.get("suspect_output") == fault_output:
            detected_step = i

    detection_delay = None if detected_step is None else detected_step - fault_step
    return {
        "fault_scores": np.array(fault_scores), "fault_step": fault_step,
        "detected_step": detected_step, "detection_delay_steps": detection_delay,
        "target_step_at": target_step_at,
    }


def run_anomaly_steady_state_limitation(model, low_snr_outputs, seed=302,
                                         n_steps=100, fault_step=50, fault_output="WHP"):
    """Companion run: SAME fault, but injected while the plant is at
    steady state with NO further target changes -- to honestly measure
    the documented limitation (frozen reading can coincide with the
    settled true value, so the residual-based detector may miss it
    until the next transient)."""
    ai_ctrl = AIEnhancedMPC(model, LIMITS, base_safety_margin=SAFETY_MARGIN,
                             mpc_kwargs=MPC_KWARGS, low_snr_outputs=low_snr_outputs)
    plant = DriftingWellSimulator(seed=seed, pr_decline_per_hr=0.0)
    plant.inject_fault(fault_output, kind="freeze", start_step=fault_step)

    choke = 20.0
    Q, WHP, FLP, BHP = plant.reset(choke)
    fault_scores = []
    detected_step = None
    target = 78.0  # constant target -> plant settles, no further transient
    for i in range(n_steps):
        state = {"Q": Q, "WHP": WHP, "FLP": FLP, "BHP": BHP}
        choke, info, diag = ai_ctrl.step(state, choke, target)
        Q, WHP, FLP, BHP = plant.step(choke)
        fault_scores.append(diag.get("fault_likelihood", 0.0))
        if detected_step is None and i >= fault_step and diag.get("fault_likelihood", 0.0) > 0.5 \
                and diag.get("suspect_output") == fault_output:
            detected_step = i
    detection_delay = None if detected_step is None else detected_step - fault_step
    return {"fault_scores": np.array(fault_scores), "fault_step": fault_step,
            "detected_step": detected_step, "detection_delay_steps": detection_delay}


# ---------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------

def plot_drift_comparison(drift_result, fname):
    log_s, log_a = drift_result["log_static"], drift_result["log_ai"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    ax.plot(log_s["Q"], label="Static MPC", color="#a33", alpha=0.85)
    ax.plot(log_a["Q"], label="AI-enhanced MPC", color="#1a7a3c", alpha=0.85)
    ax.plot(log_s["target"], "k--", lw=1, label="Target")
    ax.set_title("Oil flow Q under reservoir drift")
    ax.set_xlabel("Control step"); ax.set_ylabel("Q (bbl/hr)"); ax.legend(fontsize=8)

    ax = axes[0, 1]
    for k, c in zip(["WHP", "FLP", "BHP"], ["#1f77b4", "#ff7f0e", "#7f3fa3"]):
        ax.plot(log_a[k], label=f"{k} (AI)", color=c)
        lo, hi = LIMITS[k]
        ax.axhline(lo, color=c, ls=":", lw=0.8); ax.axhline(hi, color=c, ls=":", lw=0.8)
    ax.set_title("AI-enhanced run: constrained outputs vs. limits")
    ax.set_xlabel("Control step"); ax.legend(fontsize=7)

    ax = axes[1, 0]
    drift_series = [d.get("max_gain_drift_frac", 0.0) for d in drift_result["diagnostics"]]
    ax.plot(np.array(drift_series) * 100, color="#1a7a3c")
    ax.set_title("Online identification: tracked gain-table drift")
    ax.set_xlabel("Control step"); ax.set_ylabel("Max |correction| (%)")

    ax = axes[1, 1]
    margins = [d.get("safety_margin_used", SAFETY_MARGIN) for d in drift_result["diagnostics"]]
    ax.plot(margins, color="#b8860b")
    ax.axhline(SAFETY_MARGIN, color="k", ls="--", lw=1, label="base margin")
    ax.set_title("Adaptive safety margin used")
    ax.set_xlabel("Control step"); ax.set_ylabel("psi"); ax.legend(fontsize=8)

    fig.suptitle(f"AI layer vs static MPC under reservoir drift  |  "
                 f"violations: static={drift_result['static_violations']}, "
                 f"AI={drift_result['ai_violations']}", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(f"{OUT_DIR}/{fname}", dpi=140)
    plt.close(fig)


def plot_anomaly(transient_result, steady_result, fname):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, res, title in [
        (axes[0], transient_result, "Fault during transient (target change)"),
        (axes[1], steady_result, "Fault at steady state (no further transient)"),
    ]:
        ax.plot(res["fault_scores"], color="#a33")
        ax.axvline(res["fault_step"], color="k", ls="--", lw=1, label="fault injected")
        if res["detected_step"] is not None:
            ax.axvline(res["detected_step"], color="#1a7a3c", ls="--", lw=1, label="detected")
            title += f"\ndetected after {res['detection_delay_steps']} steps"
        else:
            title += "\nNOT detected within window"
        ax.axhline(0.5, color="gray", ls=":", lw=0.8)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Control step"); ax.set_ylabel("Fault likelihood")
        ax.legend(fontsize=8)
    fig.suptitle("Anomaly detection: transient exposure vs. steady-state limitation",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(f"{OUT_DIR}/{fname}", dpi=140)
    plt.close(fig)


def main():
    model, low_snr_outputs = identify_baseline_model()

    print("Running drift-tracking experiment (static vs AI-enhanced MPC)...")
    drift = run_drift_experiment(model, low_snr_outputs)
    print(f"  static violations={drift['static_violations']}  "
          f"ai violations={drift['ai_violations']}  "
          f"max gain drift tracked={drift['max_gain_drift_frac']*100:.2f}%  "
          f"fallbacks={drift['n_fallbacks']}/{drift['n_steps']}")
    print(f"  AI-layer step time: mean={drift['step_times_ms'].mean():.3f} ms, "
          f"max={drift['step_times_ms'].max():.3f} ms")

    print("Evaluating forecast accuracy...")
    fc_eval = evaluate_forecast_accuracy(drift["log_ai"], drift["diagnostics"])
    print(f"  RMSE={fc_eval['rmse_bbl_hr']:.3f} bbl/hr  MAPE={fc_eval['mape_pct']:.3f}%  "
          f"(n={fc_eval['n_points']})")

    print("Running anomaly-detection experiment (fault during transient)...")
    anomaly_transient = run_anomaly_experiment(model, low_snr_outputs)
    print(f"  detected_step={anomaly_transient['detected_step']}  "
          f"delay={anomaly_transient['detection_delay_steps']} steps")

    print("Running anomaly-detection experiment (fault at steady state)...")
    anomaly_steady = run_anomaly_steady_state_limitation(model, low_snr_outputs)
    print(f"  detected_step={anomaly_steady['detected_step']}  "
          f"delay={anomaly_steady['detection_delay_steps']} steps")

    plot_drift_comparison(drift, "ai_drift_comparison.png")
    plot_anomaly(anomaly_transient, anomaly_steady, "ai_anomaly_detection.png")

    summary = {
        "drift_experiment": {
            "static_violations": drift["static_violations"],
            "ai_violations": drift["ai_violations"],
            "max_gain_drift_frac": drift["max_gain_drift_frac"],
            "n_fallbacks": drift["n_fallbacks"],
            "n_steps": drift["n_steps"],
            "ai_step_time_ms_mean": float(drift["step_times_ms"].mean()),
            "ai_step_time_ms_max": float(drift["step_times_ms"].max()),
        },
        "forecast_accuracy": fc_eval,
        "anomaly_transient": {
            "fault_step": anomaly_transient["fault_step"],
            "detected_step": anomaly_transient["detected_step"],
            "detection_delay_steps": anomaly_transient["detection_delay_steps"],
        },
        "anomaly_steady_state": {
            "fault_step": anomaly_steady["fault_step"],
            "detected_step": anomaly_steady["detected_step"],
            "detection_delay_steps": anomaly_steady["detection_delay_steps"],
        },
    }
    with open(f"{OUT_DIR}/ai_evaluation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved: outputs/ai_drift_comparison.png, outputs/ai_anomaly_detection.png, "
          "outputs/ai_evaluation_summary.json")
    return summary


if __name__ == "__main__":
    main()
