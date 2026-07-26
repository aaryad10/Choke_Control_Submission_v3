"""
run_scenarios.py
=================
Top-level script tying the submitted solution together and validating
it on the three required demonstration scenarios.

Important validation design decision: the controller is identified on
one WellSimulator instance (`sim_id`), but then tested closed-loop
against a SEPARATE, independently-seeded WellSimulator instance
(`plant`) with its own sensor noise draw. Testing a controller only
against the exact model it was built from is circular -- of course it
looks perfect, because the model IS the plant in that case. Using an
independent instance with real measurement noise is what actually
stress-tests the identification + control pipeline, and is what
surfaced a real near-limit constraint issue during development that we
then fixed with the `safety_margin` parameter in MPCController.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from demo.mock_simulator import WellSimulator
from control.identification import run_step_test, identify_from_holds
from control.model import GainScheduledModel
from control.mpc import MPCController

OUT_DIR = "outputs"
DT = 1.0  # hr, per the 1-hour control interval specified


def identify_plant():
    sim_id = WellSimulator(seed=7)
    sim_id.reset(20)
    levels = [10, 25, 40, 55, 70, 85, 100]
    holds = run_step_test(sim_id, levels)
    us, gain, tau = identify_from_holds(holds)
    model = GainScheduledModel(us, gain, tau)
    return model, holds


def build_controller(model):
    # Safe operating envelope. Chosen so that pushing the choke fully
    # open is NOT safe (WHP lower limit becomes active around u~65-70%,
    # ahead of where flow would otherwise plateau) -- this makes the
    # infeasible-target scenario (C) genuinely constraint-driven, not
    # just "asked for more than the well can physically give".
    limits = {
        "WHP": (140.0, 400.0),
        "FLP": (100.0, 140.0),
        "BHP": (2600.0, 3100.0),
    }
    ctrl = MPCController(
        model, limits,
        horizon=6, dt_hr=DT,
        max_ramp_pct=5.0, move_resolution=0.5,
        w_track=1.0, w_move=0.02, w_barrier=5e4,
        safety_margin=3.0,   # absorbs sensor noise / model error
    )
    return ctrl, limits


def run_closed_loop(ctrl, plant, choke0, target_fn, n_steps):
    """target_fn(step_idx) -> target Q at that step (allows step B to
    change target mid-run)."""
    choke = choke0
    Q, WHP, FLP, BHP = plant.reset(choke0)
    log = {k: [] for k in ["t", "u", "Q", "WHP", "FLP", "BHP", "target", "violation"]}
    for i in range(n_steps):
        target = target_fn(i)
        state = {"Q": Q, "WHP": WHP, "FLP": FLP, "BHP": BHP}
        choke, info = ctrl.step(state, choke, target)
        Q, WHP, FLP, BHP = plant.step(choke)

        log["t"].append(i * DT)
        log["u"].append(choke)
        log["Q"].append(Q)
        log["WHP"].append(WHP)
        log["FLP"].append(FLP)
        log["BHP"].append(BHP)
        log["target"].append(target)
        log["violation"].append(info["any_violation"])
    for k in log:
        log[k] = np.array(log[k])
    return log


def check_hard_constraints(log, limits):
    """Independent post-hoc check against the ACTUAL plant measurements
    (not the controller's predictions) -- did the true, realized process
    ever leave the safe operating envelope?"""
    breaches = []
    for k in ("WHP", "FLP", "BHP"):
        lo, hi = limits[k]
        bad = (log[k] < lo) | (log[k] > hi)
        if bad.any():
            breaches.append((k, int(bad.sum())))
    ramp = np.abs(np.diff(log["u"]))
    ramp_breach = (ramp > 5.0 + 1e-6).sum()
    return breaches, ramp_breach


def plot_scenario(log, title, fname, limits):
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)

    ax = axes[0]
    ax.plot(log["t"], log["target"], "k--", label="Target Oil Rate")
    ax.plot(log["t"], log["Q"], color="tab:blue", label="Actual Oil Rate")
    ax.set_ylabel("Oil Rate (bbl/hr)")
    ax.legend(loc="best", fontsize=8)
    ax.set_title(title)

    ax = axes[1]
    ax.plot(log["t"], log["WHP"], label="WHP")
    ax.plot(log["t"], log["FLP"], label="FLP")
    ax.plot(log["t"], log["BHP"] / 10.0, label="BHP / 10")
    ax.axhline(limits["WHP"][0], color="tab:blue", ls=":", lw=1)
    ax.axhline(limits["FLP"][0], color="tab:orange", ls=":", lw=1)
    ax.axhline(limits["FLP"][1], color="tab:orange", ls=":", lw=1)
    ax.set_ylabel("Pressure (psi, BHP scaled /10)")
    ax.legend(loc="best", fontsize=8)

    ax = axes[2]
    ax.plot(log["t"], log["u"], color="tab:green")
    ax.set_ylabel("Choke Position (%)")
    ax.set_xlabel("Time (hr)")
    ax.set_ylim(-2, 102)

    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{fname}", dpi=130)
    plt.close(fig)


def main():
    model, id_holds = identify_plant()
    ctrl, limits = build_controller(model)

    results = {}

    # --- Scenario A: startup to target -------------------------------
    plantA = WellSimulator(seed=101)
    logA = run_closed_loop(ctrl, plantA, choke0=10.0,
                            target_fn=lambda i: 85.0, n_steps=80)
    plot_scenario(logA, "Scenario A - Startup to Target (85 bbl/hr)",
                  "scenario_A.png", limits)
    results["A"] = logA

    # --- Scenario B: target changes during operation ------------------
    plantB = WellSimulator(seed=102)
    logB = run_closed_loop(
        ctrl, plantB, choke0=20.0,
        target_fn=lambda i: 70.0 if i < 60 else 90.0,
        n_steps=120)
    plot_scenario(logB, "Scenario B - Target Tracking (70 to 90 bbl/hr)",
                  "scenario_B.png", limits)
    results["B"] = logB

    # --- Scenario C: infeasible target ---------------------------------
    plantC = WellSimulator(seed=103)
    logC = run_closed_loop(ctrl, plantC, choke0=20.0,
                            target_fn=lambda i: 130.0, n_steps=80)
    plot_scenario(logC, "Scenario C - Infeasible Target (130 bbl/hr requested)",
                  "scenario_C.png", limits)
    results["C"] = logC

    print("\n=== Post-hoc validation against realized plant measurements ===")
    for name, log in results.items():
        breaches, ramp_breach = check_hard_constraints(log, limits)
        final_Q = log["Q"][-10:].mean()
        final_target = log["target"][-1]
        print(f"Scenario {name}: final avg Q={final_Q:6.2f} bbl/hr "
              f"(target={final_target:.1f}) | "
              f"constraint breaches={breaches} | ramp breaches={ramp_breach}")

    return results, model, ctrl, limits, id_holds


if __name__ == "__main__":
    main()
