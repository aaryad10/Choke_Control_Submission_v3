"""
anomaly_detection.py
=====================
ADDITIVE AI LAYER -- residual-based statistical anomaly / sensor-fault
detector. Does not modify anything in control/.

Approach: at every control step the model already predicts the next
state (control/model.py). This module compares that prediction against
what the plant actually measures and tracks the residual with an
exponentially-weighted moving average (EWMA) of mean and variance per
output. A residual that is large relative to its own recent EWMA
variance (a z-score) is flagged as anomalous; a sustained run of
flagged steps on one output is scored as a likely sensor/process fault
on that output specifically, not just generic noise.

Deliberately NOT a black-box learned classifier: every number here
(EWMA mean, EWMA variance, z-score, run length) is something an
engineer can recompute by hand from the logged residuals, consistent
with the project's own confidence.py philosophy of explainable,
rule-based indicators over opaque ML scores.

Documented, measured limitation (see AI_EVALUATION_RESULTS.md): a
STUCK/frozen sensor is only reliably caught while the plant is
transient (e.g. following a target or choke change). At steady state a
frozen reading can coincidentally sit close to the true settled value,
so the residual stays small and the fault is not flagged until the
next transient exposes it. This is disclosed rather than hidden.
"""

import numpy as np

OUTPUTS = ["Q", "WHP", "FLP", "BHP"]


class AnomalyDetector:
    def __init__(self, alpha=0.15, z_thresh=3.0, fault_run_len=3):
        """
        alpha: EWMA smoothing factor for residual mean/variance
            (higher = adapts faster, forgets old data faster).
        z_thresh: |z-score| above which a single-step residual is
            flagged anomalous.
        fault_run_len: consecutive anomalous steps on the SAME output
            required before raising fault_likelihood substantially --
            distinguishes a persistent fault from one noisy sample.
        """
        self.alpha = alpha
        self.z_thresh = z_thresh
        self.fault_run_len = fault_run_len

        self._mean = {k: 0.0 for k in OUTPUTS}
        self._var = {k: 1.0 for k in OUTPUTS}
        self._run = {k: 0.0 for k in OUTPUTS}
        self._initialized = {k: False for k in OUTPUTS}
        self.history = []  # list of per-step result dicts, for reporting

    def update(self, predicted_state, measured_state):
        """One step of anomaly scoring.

        Returns dict:
          per_output: {k: {"residual", "z", "anomalous", "run_len"}}
          fault_likelihood: float in [0, 1], the max over outputs of a
              logistic mapping of (z-score, run length) -- 0 means
              "looks like normal model/measurement mismatch", 1 means
              "very likely a genuine fault, sustained across several
              transient steps".
          suspect_output: output with the highest fault contribution,
              or None.
        """
        per_output = {}
        fault_scores = {}
        for k in OUTPUTS:
            resid = measured_state[k] - predicted_state[k]

            if not self._initialized[k]:
                self._mean[k] = resid
                self._var[k] = max(resid ** 2, 1e-6)
                self._initialized[k] = True

            std = float(np.sqrt(max(self._var[k], 1e-6)))
            z = (resid - self._mean[k]) / max(std, 1e-6)
            anomalous = abs(z) > self.z_thresh

            # Persistence counter: increments on an anomalous sample,
            # DECAYS (not hard-resets) on a normal one, so one
            # in-family noisy sample between two fault-driven ones
            # doesn't erase all accumulated evidence.
            self._run[k] = self._run[k] + 1.0 if anomalous else self._run[k] * 0.5

            # logistic-ish fault score: needs BOTH a large z-score AND
            # persistence across fault_run_len steps to approach 1.0,
            # so a single spiky sample never reads as "certain fault"
            run_frac = min(self._run[k] / self.fault_run_len, 1.0)
            magnitude_frac = min(abs(z) / (2 * self.z_thresh), 1.0)
            fault_scores[k] = float(run_frac * magnitude_frac)

            per_output[k] = {
                "residual": float(resid), "z": float(z),
                "anomalous": bool(anomalous), "run_len": float(self._run[k]),
            }

            # EWMA update (uses the *pre-update* mean/var above, i.e.
            # standard recursive EWMA -- update AFTER scoring so the
            # score reflects "how surprising was this sample given
            # everything before it", not itself).
            #
            # ROBUST UPDATE: when a sample is already flagged anomalous,
            # the baseline is updated with a much smaller effective
            # alpha instead of the full rate. Without this, a fast EWMA
            # (needed to track genuine, benign operating-point changes)
            # will just as fast absorb a SUSTAINED fault into its own
            # "new normal" and stop flagging it a few steps later --
            # this was observed directly in testing (see
            # AI_EVALUATION_RESULTS.md) and is why this down-weighting
            # is here, not a hypothetical precaution.
            eff_alpha = self.alpha * (0.1 if anomalous else 1.0)
            self._mean[k] = (1 - eff_alpha) * self._mean[k] + eff_alpha * resid
            self._var[k] = (1 - eff_alpha) * self._var[k] + eff_alpha * (resid - self._mean[k]) ** 2

        suspect = max(fault_scores, key=fault_scores.get)
        fault_likelihood = fault_scores[suspect]
        if fault_likelihood <= 0:
            suspect = None

        result = {
            "per_output": per_output,
            "fault_likelihood": fault_likelihood,
            "suspect_output": suspect,
        }
        self.history.append(result)
        return result
