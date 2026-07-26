"""
verification.py
================
NOT part of the control algorithm -- this module verifies the
ASSUMPTIONS the identification and modeling pipeline relies on, before
any closed-loop validation is trusted.

Pipeline position:
    Identification  ->  VERIFICATION (this file)  ->  Validation (run_scenarios.py)

Verification asks "is the model allowed to be trusted?"
Validation asks "does the closed-loop system perform?"
These are different questions and conflating them is a common weak
point -- a controller can validate well on a lucky seed while resting
on an unverified/false assumption. Every check below is a plain
engineering assertion computed from the already-collected step-test
data; nothing here changes identification.py, model.py, or mpc.py.

Each check returns a dict: {name, status, detail}
  status in {"PASS", "WARN", "FAIL"}
"""

import numpy as np


def check_settling_achieved(holds, strict_slope_frac=0.005, check_window=6):
    """Assumption: each open-loop hold reached (near-)steady-state before
    the next choke change, so the FOPDT fit's yss is meaningful.
    Re-checks with a STRICTER slope threshold than the adaptive stopping
    criterion used during data collection (settle_slope_frac=0.0015 there
    is the stopping rule; here we independently re-verify with margin)."""
    results = []
    for h in holds:
        worst_slope_frac = 0.0
        for k in ("Q", "WHP", "FLP", "BHP"):
            window = h[k][-check_window:]
            scale = max(abs(np.mean(window)), 1.0)
            slope = abs(window[-1] - window[0]) / check_window
            worst_slope_frac = max(worst_slope_frac, slope / scale)
        results.append((h["u"], worst_slope_frac))
    worst = max(r[1] for r in results)
    status = "PASS" if worst <= strict_slope_frac else ("WARN" if worst <= 3 * strict_slope_frac else "FAIL")
    detail = (f"Worst residual slope across all holds: {worst:.4f} "
              f"(threshold {strict_slope_frac}). Per-hold worst: "
              + ", ".join(f"u={u:.0f}%:{s:.4f}" for u, s in results))
    return {"name": "Settling achieved before each hold ended", "status": status, "detail": detail}


def check_fopdt_fit_quality(holds, min_r2=0.85, min_snr=4.0):
    """Assumption: a first-order response is an adequate structural fit
    to each hold's transient. A raw R^2 across ALL holds/outputs is the
    wrong test: when a hold's true dynamic span is only a few multiples
    of the sensor noise floor, R^2 becomes near-random regardless of
    fit quality. So: estimate each hold/output's noise floor from the
    sample-to-sample scatter in its final samples, score FOPDT R^2 only
    where span/noise >= min_snr, and report low-SNR hold-outputs
    separately -- if an entire OUTPUT is low-SNR everywhere, that's a
    real, reportable finding (e.g. FLP's transient in this simulator is
    only ~2-4x the noise floor at every tested point, so its fitted
    time constant should be trusted less than Q/WHP/BHP)."""
    from control.identification import fit_fopdt, _fopdt
    scored = []
    low_snr_by_output = {}
    for h in holds:
        t = h["t"]
        for k in ("Q", "WHP", "FLP", "BHP"):
            y = h[k]
            noise_proxy = float(np.std(np.diff(y[-6:]))) if len(y) >= 7 else 1e-6
            span = float(y.max() - y.min())
            snr = span / max(noise_proxy, 1e-6)
            y0, yss, tau = fit_fopdt(t, y)
            yhat = _fopdt(t, y0, yss, tau)
            ss_res = np.sum((y - yhat) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - ss_res / max(ss_tot, 1e-9)
            if snr >= min_snr:
                scored.append((h["u"], k, r2, snr))
            else:
                low_snr_by_output.setdefault(k, []).append((h["u"], snr))

    always_low_snr = [k for k in ("Q", "WHP", "FLP", "BHP")
                       if k in low_snr_by_output and len(low_snr_by_output[k]) == len(holds)]

    if scored:
        worst = min(r2 for _, _, r2, _ in scored)
        mean = float(np.mean([r2 for _, _, r2, _ in scored]))
    else:
        worst, mean = float("nan"), float("nan")

    if always_low_snr:
        status = "WARN"
    elif scored and worst < min_r2:
        status = "FAIL" if worst < min_r2 - 0.15 else "WARN"
    else:
        status = "PASS"

    detail_parts = [
        f"Scored {len(scored)}/{len(holds)*4} hold-output pairs with SNR>={min_snr}: "
        f"mean R^2={mean:.3f}, worst={worst:.3f} (threshold {min_r2})."
    ]
    if always_low_snr:
        detail_parts.append(
            f"Output(s) {always_low_snr} have span < {min_snr}x noise floor at EVERY tested "
            f"point -- their fitted time constants are noise-dominated, not structurally "
            f"unfit; treat those tau estimates as low-confidence (see Failure Analysis)."
        )
    if low_snr_by_output and not always_low_snr:
        detail_parts.append(f"Some individual hold-outputs excluded for low SNR: "
                             f"{ {k: len(v) for k, v in low_snr_by_output.items()} }")
    return {"name": "First-order structure adequate (FOPDT fit quality)",
            "status": status, "detail": " ".join(detail_parts)}


def check_no_dead_time(holds, dt_hr=1.0, first_step_frac_threshold=0.05):
    """Assumption stated in identification.py: no resolvable dead time
    at a 1 hr control interval, i.e. the response begins moving within
    the first sample after a step. Verify by checking the first-sample
    fractional move relative to the total transient for each hold."""
    fracs = []
    for h in holds:
        for k in ("Q", "WHP", "FLP", "BHP"):
            y = h[k]
            total_move = abs(y[-1] - y[0])
            if total_move < 1e-6:
                continue
            first_move = abs(y[1] - y[0]) if len(y) > 1 else 0.0
            fracs.append(first_move / total_move)
    if not fracs:
        return {"name": "No resolvable dead time at 1 hr interval", "status": "WARN",
                "detail": "No usable holds to check (degenerate case)."}
    worst = float(min(fracs))
    status = "PASS" if worst >= first_step_frac_threshold else "WARN"
    detail = (f"Smallest first-sample fractional move across holds/outputs: {worst:.3f} "
              f"(threshold {first_step_frac_threshold}). Low values would suggest a delay "
              f"the FOPDT-with-no-deadtime assumption is not modeling.")
    return {"name": "No resolvable dead time at 1 hr interval", "status": status, "detail": detail}


def check_operating_range_coverage(operating_points, full_range=(0.0, 100.0), max_gap=20.0):
    """Assumption: the tested choke levels span the operating range
    densely enough that interpolation (not extrapolation) covers most
    of normal operation."""
    us = np.sort(np.asarray(operating_points, dtype=float))
    gaps = np.diff(us)
    lo_gap = us[0] - full_range[0]
    hi_gap = full_range[1] - us[-1]
    worst_gap = max(gaps.max() if len(gaps) else 0.0, lo_gap, hi_gap)
    status = "PASS" if worst_gap <= max_gap else "WARN"
    detail = (f"Tested points: {list(us)}. Largest interpolation/extrapolation gap: "
              f"{worst_gap:.1f}% (threshold {max_gap}%). Low choke end "
              f"({full_range[0]}-{us[0]:.0f}%) relies on clamped extrapolation.")
    return {"name": "Operating range coverage", "status": status, "detail": detail}


def check_time_constants_physical(tau_table, lo=0.2, hi=300.0, margin=0.5):
    """Assumption: fitted time constants are physically meaningful, not
    an artifact of the optimizer running to a bound (fit_fopdt bounds
    tau in [0.2, 300] hr -- if fits cluster at either edge, the fit is
    not well-determined by the data)."""
    flags = []
    for k, arr in tau_table.items():
        arr = np.asarray(arr, dtype=float)
        near_lo = np.sum(arr <= lo * (1 + margin))
        near_hi = np.sum(arr >= hi * (1 - margin))
        if near_lo or near_hi:
            flags.append(f"{k}: {near_lo} near lower bound, {near_hi} near upper bound")
    status = "PASS" if not flags else "WARN"
    detail = "No fits at optimizer bounds." if not flags else "; ".join(flags)
    return {"name": "Fitted time constants are physically determined (not bound artifacts)",
            "status": status, "detail": detail}


def check_gain_trend_plausible(gain_table, operating_points):
    """Physical expectation for this process: opening the choke should
    increase Q monotonically (or at least not decrease materially), and
    should not increase WHP as the choke opens further (more open =>
    less restriction => lower upstream pressure, generally). This is a
    plausibility check on the IDENTIFIED curve, not an assumption baked
    into the model code -- model.py fits whatever shape the data shows."""
    us = np.asarray(operating_points, dtype=float)
    order = np.argsort(us)
    Q = np.asarray(gain_table["Q"])[order]
    WHP = np.asarray(gain_table["WHP"])[order]
    q_decreases = np.sum(np.diff(Q) < -1e-6)
    whp_increases = np.sum(np.diff(WHP) > 1e-6)
    status = "PASS" if (q_decreases == 0 and whp_increases == 0) else "WARN"
    detail = (f"Q decreases at {q_decreases}/{len(Q)-1} consecutive tested points; "
              f"WHP increases at {whp_increases}/{len(WHP)-1} consecutive tested points "
              f"(both expected to be 0 for a well-behaved choke response).")
    return {"name": "Identified gain trend matches physical expectation", "status": status, "detail": detail}


def check_simulator_interface(simulator):
    """Contract check: simulator.step(u) must return exactly the 4
    Honeywell-specified outputs in order (Q, WHP, FLP, BHP), so
    swapping in the real Honeywell simulator is a drop-in change."""
    simulator.reset(30.0)
    out = simulator.step(30.0)
    ok = isinstance(out, tuple) and len(out) == 4 and all(isinstance(v, (int, float, np.floating)) for v in out)
    status = "PASS" if ok else "FAIL"
    detail = f"simulator.step(u) returned: {out!r}" if ok else f"Unexpected return shape: {out!r}"
    return {"name": "Simulator interface contract (Q, WHP, FLP, BHP)", "status": status, "detail": detail}


def run_all_checks(holds, us, gain_table, tau_table, simulator=None):
    checks = [
        check_settling_achieved(holds),
        check_fopdt_fit_quality(holds),
        check_no_dead_time(holds),
        check_operating_range_coverage(us),
        check_time_constants_physical(tau_table),
        check_gain_trend_plausible(gain_table, us),
    ]
    if simulator is not None:
        checks.append(check_simulator_interface(simulator))
    return checks


def format_report(checks):
    lines = ["=== VERIFICATION REPORT (assumptions, pre-validation) ===\n"]
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    n_warn = sum(1 for c in checks if c["status"] == "WARN")
    for c in checks:
        lines.append(f"[{c['status']:4s}] {c['name']}")
        lines.append(f"        {c['detail']}")
    lines.append("")
    lines.append(f"Summary: {len(checks) - n_fail - n_warn} PASS, {n_warn} WARN, {n_fail} FAIL")
    if n_fail:
        lines.append("-> FAIL present: do not trust downstream validation until resolved.")
    elif n_warn:
        lines.append("-> No failures. WARNs are known, bounded limitations (see Failure Analysis / "
                      "Engineering Decisions docs) -- validation may proceed with those caveats.")
    else:
        lines.append("-> All assumptions verified. Proceed to validation.")
    return "\n".join(lines)
