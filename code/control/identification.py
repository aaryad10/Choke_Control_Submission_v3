"""
identification.py
==================
PART OF THE SUBMITTED SOLUTION.

Generic open-loop step testing + first-order-plus-dead-time (FOPDT)
identification. This module makes NO assumptions about the plant's
internal parameters -- it only calls `simulator.step(choke_pct)` and
`simulator.reset(choke0)`, exactly Honeywell's stated interface:

    Q, WHP, FLP, BHP = simulator.step(choke_position)

so it will run unmodified against Honeywell's real simulator, our own
mock plant, or any other compatible object.

What it does:
  1. Runs open-loop step tests at several choke levels spanning the
     allowed range. Each hold is length-adaptive: it keeps running
     until the measured signals stop changing appreciably (a moving-
     window slope check), instead of a fixed guessed duration -- this
     matters because the reference dataset shows holds of 20-30 hours
     are often NOT enough to fully settle.
  2. Fits a first-order model (gain K, time constant tau) to each
     hold's transient via least-squares (scipy.optimize.curve_fit).
  3. Builds a gain-scheduled table: K(u) and tau(u) at each tested
     operating point, later interpolated by control/model.py so the
     controller can re-linearize locally at whatever choke position
     it's currently near (successive linearization), rather than
     assuming one linear model is valid across the whole 0-100% range.
"""

import numpy as np
from scipy.optimize import curve_fit

OUTPUTS = ["Q", "WHP", "FLP", "BHP"]


def _fopdt(t, y0, yss, tau):
    """First-order step response (no dead time -- see note in report:
    the reference data shows response beginning within the first
    sample after a step, i.e. no resolvable dead time at a 1 hr
    control interval)."""
    tau = max(tau, 1e-3)
    return yss + (y0 - yss) * np.exp(-t / tau)


def fit_fopdt(t, y):
    """Least-squares fit of a first-order step response.
    Returns (y0, yss, tau). Bounded so the optimizer can't run away to
    unphysical values on short, noisy, or near-flat holds -- yss is
    constrained to a sensible band around the observed data range, and
    tau to a plausible 0.2-300 hr band for this process."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    y0_guess = y[0]
    yss_guess = y[-1]
    span = max(y.max() - y.min(), 1e-3)
    tau_guess = max((t[-1] - t[0]) / 4.0, 1.0)

    lo = [y.min() - 2 * span, y.min() - 2 * span, 0.2]
    hi = [y.max() + 2 * span, y.max() + 2 * span, 300.0]

    try:
        popt, _ = curve_fit(
            _fopdt, t, y,
            p0=[y0_guess, yss_guess, tau_guess],
            bounds=(lo, hi),
            maxfev=20000,
        )
        y0f, yssf, tauf = popt
    except (RuntimeError, ValueError):
        y0f, yssf, tauf = y0_guess, yss_guess, tau_guess

    # sanity fallback: if the fit's steady-state estimate is wildly off
    # from the actual observed endpoint, trust the data over the fit
    if abs(yssf - y[-1]) > 3 * span + 1e-6:
        yssf = y[-1]
    return y0f, yssf, tauf


def run_step_test(simulator, choke_levels, dt_hr=1.0,
                   settle_slope_frac=0.0015, min_hold_hr=15,
                   max_hold_hr=90, check_window=6):
    """Drive `simulator` through a sequence of choke holds and record
    the time-series response. Each hold runs until the signals have
    stopped moving appreciably (relative slope below
    `settle_slope_frac` of the signal's own scale, sustained over
    `check_window` samples) or `max_hold_hr` is reached, whichever
    is first -- but never less than `min_hold_hr`.

    Returns a list of dicts, one per hold:
      {"u": choke_pct, "t": array, "Q":..., "WHP":..., "FLP":..., "BHP":...}
    """
    holds = []
    for u in choke_levels:
        t_list = []
        series = {k: [] for k in OUTPUTS}
        t = 0.0
        while True:
            Q, WHP, FLP, BHP = simulator.step(u)
            t_list.append(t)
            series["Q"].append(Q)
            series["WHP"].append(WHP)
            series["FLP"].append(FLP)
            series["BHP"].append(BHP)
            t += dt_hr

            enough_samples = len(t_list) >= check_window + 1
            past_min = t >= min_hold_hr
            past_max = t >= max_hold_hr
            if enough_samples and past_min:
                settled = True
                for k in OUTPUTS:
                    window = np.array(series[k][-check_window:])
                    scale = max(abs(np.mean(window)), 1.0)
                    slope = abs(window[-1] - window[0]) / check_window
                    if slope / scale > settle_slope_frac:
                        settled = False
                        break
                if settled or past_max:
                    break
            elif past_max:
                break

        hold = {"u": u, "t": np.array(t_list)}
        for k in OUTPUTS:
            hold[k] = np.array(series[k])
        holds.append(hold)
    return holds


def identify_from_holds(holds):
    """Fit FOPDT parameters to each hold, for each of the four outputs.

    Returns:
      operating_points: sorted list of choke levels tested
      gain_table: dict output -> array of steady-state values per point
      tau_table:  dict output -> array of time constants per point
    """
    holds_sorted = sorted(holds, key=lambda h: h["u"])
    us = np.array([h["u"] for h in holds_sorted])
    gain_table = {k: [] for k in OUTPUTS}
    tau_table = {k: [] for k in OUTPUTS}

    for h in holds_sorted:
        t = h["t"]
        for k in OUTPUTS:
            y0, yss, tau = fit_fopdt(t, h[k])
            gain_table[k].append(yss)
            tau_table[k].append(abs(tau))

    for k in OUTPUTS:
        gain_table[k] = np.array(gain_table[k])
        tau_table[k] = np.array(tau_table[k])

    return us, gain_table, tau_table
