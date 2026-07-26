"""
confidence.py
=============
NOT part of the control algorithm -- computes an ENGINEERING-BASED
confidence indicator (rule-based thresholds on physically meaningful
quantities), explicitly NOT a learned/ML confidence score. Every
number that feeds the label is something an engineer could compute by
hand and defend in a design review.

Two confidences are distinguished because they answer different
questions:

  MODEL CONFIDENCE   -- how much should we trust the model's
                         prediction at this operating point? Driven by
                         (a) whether we're interpolating within the
                         identified range or extrapolating, and
                         (b) the FOPDT fit quality at the nearest
                         identified points (from verification.py).

  CONTROLLER CONFIDENCE -- given the model, how much safety margin
                         does the chosen action leave? Driven by the
                         predicted distance to the nearest active
                         constraint, as a fraction of that constraint's
                         band width.

Both are combined into an overall label + a plain-English reason,
because "HIGH/MEDIUM/LOW" without the reason is exactly the kind of
unexplained black-box score this module is meant to avoid.
"""

import numpy as np


def model_confidence(u, model, fit_quality_by_output=None, known_low_snr_outputs=()):
    """
    u: choke position being evaluated
    model: control.model.GainScheduledModel (read-only; not modified)
    fit_quality_by_output: optional dict output -> worst FOPDT R^2 near
        this operating point, from verification.py's checks. If not
        supplied, only the interpolation/extrapolation test is used.
    known_low_snr_outputs: outputs verification.py already flagged as
        noise-dominated at every tested point (e.g. FLP in this
        simulator) -- an already-documented, bounded limitation, not a
        new discovery at each evaluation. These outputs can only cap
        HIGH down to MEDIUM, never force LOW by themselves; otherwise
        one permanently-noisy output would flatten every scenario's
        confidence to LOW and the indicator would stop being
        informative about what's actually changing (proximity to
        identified data, and the OTHER outputs' fit quality).
    """
    reasons = []
    if not model.in_identified_range(u):
        label = "LOW"
        reasons.append(f"u={u:.1f}% is OUTSIDE the identified range "
                        f"[{model.u_min:.0f}, {model.u_max:.0f}]% -- clamped extrapolation, not interpolation.")
        return {"label": label, "reasons": reasons}

    # distance to nearest identified point, as a fraction of the
    # average point spacing (dense interpolation neighborhood = safer)
    d = np.abs(model.u_points - u)
    nearest = float(d.min())
    avg_spacing = float(np.mean(np.diff(np.sort(model.u_points)))) if len(model.u_points) > 1 else 1.0
    rel_dist = nearest / max(avg_spacing, 1e-6)

    if rel_dist <= 0.5:
        base = "HIGH"
    elif rel_dist <= 1.0:
        base = "MEDIUM"
    else:
        base = "LOW"
    reasons.append(f"u={u:.1f}% is {nearest:.1f}% from the nearest identified test point "
                    f"({rel_dist:.2f}x the average test spacing).")

    if fit_quality_by_output:
        reliable = {k: v for k, v in fit_quality_by_output.items() if k not in known_low_snr_outputs}
        flagged = {k: v for k, v in fit_quality_by_output.items() if k in known_low_snr_outputs}

        if reliable:
            worst_reliable = min(reliable.values())
            if worst_reliable < 0.5:
                base = "LOW"
                reasons.append(f"Worst reliable-output FOPDT fit quality R^2={worst_reliable:.2f} "
                                f"({min(reliable, key=reliable.get)}) is low -- degrades confidence "
                                f"regardless of proximity.")
            elif worst_reliable < 0.85 and base == "HIGH":
                base = "MEDIUM"
                reasons.append(f"Reliable-output FOPDT fit quality R^2={worst_reliable:.2f} is below the 0.85 target.")

        if flagged and base == "HIGH":
            base = "MEDIUM"
            reasons.append(f"Output(s) {list(flagged)} are known noise-dominated (see verification "
                            f"report) -- caps confidence at MEDIUM even with good proximity.")
        elif flagged:
            reasons.append(f"Output(s) {list(flagged)} are known noise-dominated (already-documented "
                            f"limitation) -- not weighted further beyond the cap above.")

    return {"label": base, "reasons": reasons}


def controller_confidence(predicted_state, limits, margin_used=0.0):
    """
    predicted_state: dict with WHP/FLP/BHP predicted values
    limits: dict output -> (lo, hi)
    margin_used: the MPC's own safety_margin (psi), so we report
        margin BEYOND what the controller already reserves.
    """
    reasons = []
    worst_frac = 1.0
    worst_key = None
    for k in ("WHP", "FLP", "BHP"):
        lo, hi = limits[k]
        band = hi - lo
        v = predicted_state[k]
        dist_to_edge = min(v - lo, hi - v)
        frac = dist_to_edge / max(band, 1e-6)
        if frac < worst_frac:
            worst_frac = frac
            worst_key = k

    if worst_frac < 0.0:
        label = "LOW"
        reasons.append(f"Predicted {worst_key} is OUTSIDE its safe band -- barrier cost should have "
                        f"penalized this candidate; if selected anyway, no feasible candidate existed.")
    elif worst_frac < 0.05:
        label = "LOW"
        reasons.append(f"Predicted {worst_key} margin to nearest limit is {worst_frac*100:.1f}% of "
                        f"the safe band -- operating at the edge of the envelope.")
    elif worst_frac < 0.20:
        label = "MEDIUM"
        reasons.append(f"Predicted {worst_key} margin to nearest limit is {worst_frac*100:.1f}% of "
                        f"the safe band -- comfortable but not generous.")
    else:
        label = "HIGH"
        reasons.append(f"Predicted {worst_key} margin to nearest limit is {worst_frac*100:.1f}% of "
                        f"the safe band -- ample safety margin.")

    if margin_used > 0:
        reasons.append(f"(Controller's own safety_margin={margin_used:.1f} psi is already reserved "
                        f"inside the barrier cost, before this margin is measured.)")

    return {"label": label, "margin_frac": worst_frac, "reasons": reasons}


_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


def overall_confidence(model_conf, controller_conf, target_feasible=True):
    """Combine model + controller confidence into one label. The
    overall confidence is never higher than the weaker of the two
    (a confident controller acting on an untrustworthy model is not
    trustworthy, and vice versa) -- this is a deliberate engineering
    choice (min, not average), consistent with how safety margins are
    combined elsewhere in the project (worst-case, not averaged)."""
    m_rank = _RANK[model_conf["label"]]
    c_rank = _RANK[controller_conf["label"]]
    overall_rank = min(m_rank, c_rank)
    overall = [k for k, v in _RANK.items() if v == overall_rank][0]

    reasons = list(model_conf["reasons"]) + list(controller_conf["reasons"])
    if not target_feasible:
        reasons.append("Requested target is not achievable within constraints -- controller is "
                        "correctly operating at the maximum safe rate instead (see Scenario C).")

    return {
        "label": overall,
        "model_confidence": model_conf["label"],
        "controller_confidence": controller_conf["label"],
        "reasons": reasons,
    }
