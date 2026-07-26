"""
industrial_kpis.py
===================
NOT part of the control algorithm -- expands the KPI set beyond basic
tracking error into the metrics an industrial reviewer actually asks
about: how expensive is this to run, how hard is it moving the
actuator, how much safety margin does it carry, and how much of the
candidate search is actually doing useful work. Operates only on
logged data (plus optional per-step timing collected by the caller);
does not change control/mpc.py.
"""

import numpy as np

OUTPUTS = ("WHP", "FLP", "BHP")


def control_effort(log):
    """Total and average |choke move| per step (%), and sum of squared
    moves (what the MPC's own w_move penalty term is proportional to)."""
    du = np.diff(log["u"])
    return {
        "total_abs_movement_pct": float(np.sum(np.abs(du))),
        "avg_abs_move_per_step_pct": float(np.mean(np.abs(du))) if len(du) else 0.0,
        "sum_sq_move": float(np.sum(du ** 2)),
    }


def safety_margin_stats(log, limits):
    """Fractional distance from the REALIZED (not predicted) plant
    measurement to the nearest active-constraint edge, as a fraction of
    that constraint's band width, at every step. Reports the worst
    (min) and average over the run -- the worst-case number is the one
    that matters for a safety claim; the average shows typical
    operating comfort."""
    fracs = []
    n = len(log["t"])
    for i in range(n):
        worst = 1.0
        for k in OUTPUTS:
            lo, hi = limits[k]
            band = hi - lo
            v = log[k][i]
            dist = min(v - lo, hi - v)
            worst = min(worst, dist / max(band, 1e-6))
        fracs.append(worst)
    fracs = np.array(fracs)
    return {
        "min_safety_margin_frac": float(fracs.min()),
        "mean_safety_margin_frac": float(fracs.mean()),
        "pct_steps_margin_below_10pct": float(np.mean(fracs < 0.10) * 100),
    }


def computation_time_stats(step_times_sec):
    """step_times_sec: list of wall-clock seconds for each ctrl.step()
    call, timed by the caller (time.perf_counter around the call).
    Reported in milliseconds -- relevant to whether this fits inside a
    1 hr control interval with large margin (it does, by ~5 orders of
    magnitude, which is itself worth stating explicitly)."""
    t = np.array(step_times_sec) * 1000.0  # ms
    return {
        "mean_ms": float(t.mean()),
        "max_ms": float(t.max()),
        "p95_ms": float(np.percentile(t, 95)),
        "control_interval_ms": 3600 * 1000.0,
        "utilization_pct_of_interval": float(t.max() / (3600 * 1000.0) * 100),
    }


def optimization_search_stats(n_candidates_per_step, n_steps, horizon):
    """Brute-force search size bookkeeping -- makes the search space
    explicit rather than implicit. n_candidates_per_step comes from
    MPCController._candidate_moves() length (a property of max_ramp
    and move_resolution, both already-tunable parameters -- see
    Engineering Tradeoffs doc)."""
    total_trajectories = n_candidates_per_step * n_steps
    total_model_evaluations = total_trajectories * horizon
    return {
        "candidates_evaluated_per_step": n_candidates_per_step,
        "total_trajectories_evaluated": int(total_trajectories),
        "total_model_evaluations": int(total_model_evaluations),
    }


def constraint_margin_series(log, limits):
    """Per-step worst-case fractional margin, for plotting a margin
    trend line alongside the existing scenario plots."""
    n = len(log["t"])
    out = np.zeros(n)
    for i in range(n):
        worst = 1.0
        for k in OUTPUTS:
            lo, hi = limits[k]
            band = hi - lo
            v = log[k][i]
            dist = min(v - lo, hi - v)
            worst = min(worst, dist / max(band, 1e-6))
        out[i] = worst
    return out
