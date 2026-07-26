"""
adaptive_tuning.py
===================
ADDITIVE AI LAYER -- transparent, rule-based safety-margin scaling.

The MPC's safety_margin parameter (control/mpc.py) is a fixed number
of psi subtracted/added inside the WHP/FLP/BHP limits before the
barrier cost is evaluated -- extra buffer to absorb model error and
measurement noise. In the original submission it is a single constant
chosen once. This module makes it CONTEXT-DEPENDENT: when the model is
less trustworthy (low model_confidence, i.e. operating far from
identified data or with a degraded fit) or a possible sensor/process
fault is in progress (elevated fault_likelihood from
ai/anomaly_detection.py), the controller should reserve MORE margin,
not because a learned policy says so, but because that is the same
engineering judgement a human operator would apply -- exactly in the
spirit of control/confidence.py's own "explainable rule-based
indicator" philosophy.

Deliberately simple lookup + linear scaling, not a learned controller:
this sits directly upstream of the safety-critical barrier cost, so it
must be auditable line by line.
"""

_CONFIDENCE_SCALE = {"HIGH": 1.0, "MEDIUM": 1.3, "LOW": 1.8}


def compute_adaptive_margin(base_margin, model_confidence_label,
                             fault_likelihood=0.0,
                             max_margin_mult=2.5, max_step_psi=1.0,
                             prev_margin=None):
    """
    base_margin: the project's own verified safety_margin (psi),
        never itself modified -- this function only scales it upward.
    model_confidence_label: "HIGH" / "MEDIUM" / "LOW", from
        control.confidence.model_confidence (unmodified, reused as-is).
    fault_likelihood: 0..1 from ai.anomaly_detection.AnomalyDetector.
    max_margin_mult: hard cap on how far the margin can be scaled up
        from base_margin, regardless of inputs.
    max_step_psi: rate limit on the margin -- max change per control
        step, so a single noisy anomaly score cannot jerk the
        controller's effective constraint envelope in one step.
    prev_margin: the margin used on the previous step (for rate
        limiting). None on the first call.

    Returns: (margin_psi, reasons: list[str])
    """
    conf_mult = _CONFIDENCE_SCALE.get(model_confidence_label, 1.3)
    fault_mult = 1.0 + 0.8 * fault_likelihood  # up to +80% at fault_likelihood=1.0

    raw_mult = min(conf_mult * fault_mult, max_margin_mult)
    target_margin = base_margin * raw_mult

    reasons = [f"model_confidence={model_confidence_label} -> x{conf_mult:.2f}"]
    if fault_likelihood > 0:
        reasons.append(f"fault_likelihood={fault_likelihood:.2f} -> x{fault_mult:.2f}")
    if raw_mult >= max_margin_mult - 1e-9:
        reasons.append(f"capped at max_margin_mult={max_margin_mult}x")

    if prev_margin is not None:
        delta = target_margin - prev_margin
        if abs(delta) > max_step_psi:
            target_margin = prev_margin + max_step_psi * (1 if delta > 0 else -1)
            reasons.append(f"rate-limited to +-{max_step_psi} psi/step")

    return float(target_margin), reasons
