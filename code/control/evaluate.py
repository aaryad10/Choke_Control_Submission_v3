"""
evaluate.py
===========
NOT part of the submitted control solution -- KPI computation used to
turn scenario logs into judge-readable numbers (settling time,
overshoot, constraint safety, ramp compliance). Operates only on the
logged Q/WHP/FLP/BHP/u/target arrays produced by run_closed_loop(),
so it works identically for the MPC controller or the PID baseline.
"""

import numpy as np

OUTPUTS = ["WHP", "FLP", "BHP"]


def settling_time_hr(log, band_frac=0.02, dt_hr=1.0):
    """First time index (in hours) after which Q stays within
    band_frac of the FINAL target and never leaves it again.
    Returns None if it never settles."""
    target_final = log["target"][-1]
    band = band_frac * max(abs(target_final), 1.0)
    Q = log["Q"]
    for i in range(len(Q)):
        if np.all(np.abs(Q[i:] - target_final) <= band):
            return i * dt_hr
    return None


def overshoot_pct(log):
    """Max overshoot of Q above the final target, as % of that target."""
    target_final = log["target"][-1]
    if target_final <= 0:
        return 0.0
    peak = log["Q"].max()
    return max(0.0, (peak - target_final) / target_final * 100.0)


def constraint_summary(log, limits, margin=0.0):
    """Count of samples outside [lo+margin, hi-margin] for each of
    WHP/FLP/BHP, using the REALIZED plant measurements (not
    predictions) -- this is the same post-hoc, non-circular check
    run_scenarios.py already uses."""
    breaches = {}
    total = 0
    for k in OUTPUTS:
        lo, hi = limits[k]
        bad = (log[k] < lo + margin) | (log[k] > hi - margin)
        n = int(bad.sum())
        breaches[k] = n
        total += n
    return breaches, total


def ramp_compliance(log, max_ramp_pct=5.0):
    ramp = np.abs(np.diff(log["u"]))
    breaches = int((ramp > max_ramp_pct + 1e-6).sum())
    return breaches, float(ramp.mean())


def final_tracking_error(log, n=10):
    return float(log["Q"][-n:].mean() - log["target"][-1])


def kpi_row(name, log, limits, max_ramp_pct=5.0, dt_hr=1.0):
    st = settling_time_hr(log, dt_hr=dt_hr)
    ov = overshoot_pct(log)
    breaches, total_breach = constraint_summary(log, limits)
    ramp_breach, avg_ramp = ramp_compliance(log, max_ramp_pct)
    err = final_tracking_error(log)
    return {
        "scenario": name,
        "settling_time_hr": st,
        "overshoot_pct": round(ov, 2),
        "constraint_violations": total_breach,
        "ramp_violations": ramp_breach,
        "avg_ramp_pct": round(avg_ramp, 2),
        "final_tracking_error": round(err, 2),
    }
