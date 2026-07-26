"""
online_identification.py
=========================
ADDITIVE AI LAYER -- does not modify control/identification.py or
control/model.py. Both remain exactly as verified/submitted.

Problem this addresses: the gain-scheduled model (control/model.py) is
identified ONCE, offline, from a batch of step tests. A real well's
productivity index and choke behaviour drift over the field's life
(reservoir depletion, scale/wax buildup, choke wear). A static model
slowly stops matching the plant, and the MPC's predictions -- and
therefore its constraint safety -- degrade with it.

Design: a recursive least-mean-squares (LMS) style adapter that nudges
ONLY the steady-state gain table (not the time constants -- tau is
poorly identifiable from single noisy closed-loop samples, so leaving
it fixed is the conservative choice) toward what closed-loop data
actually shows, subject to two hard constraints so it can never
silently invalidate the verified offline model:

  1. BOUNDED: the cumulative multiplicative correction at any
     identified operating point is clipped to +-max_drift_frac of the
     original verified value. The adapter can track real drift, but
     cannot wander arbitrarily far from the offline-verified baseline.
  2. RATE-LIMITED: the correction can change by at most max_step_frac
     per control step, so a single noisy/outlier sample cannot cause a
     large one-shot jump in the model the MPC is about to use.

The adapter never mutates the original GainScheduledModel. It reads
its tables (read-only) and produces a NEW GainScheduledModel instance
with corrected gain_table on request. If the adapter is disabled or
errors, the MPC simply uses the original, verified model unchanged.
"""

import numpy as np

from control.model import GainScheduledModel

OUTPUTS = ["Q", "WHP", "FLP", "BHP"]


class RecursiveGainAdapter:
    def __init__(self, base_model, learning_rate=0.06,
                 max_drift_frac=0.15, max_step_frac=0.01):
        """
        base_model: control.model.GainScheduledModel, the verified
            offline-identified model. Never mutated by this class.
        learning_rate: LMS step size on the *relative* residual.
        max_drift_frac: hard cap on cumulative |correction| at any
            operating point, as a fraction of the original gain value.
        max_step_frac: hard cap on |change in correction| per update
            call, as a fraction of the original gain value.
        """
        self.base_model = base_model
        self.lr = learning_rate
        self.max_drift = max_drift_frac
        self.max_step = max_step_frac

        n = len(base_model.u_points)
        # multiplicative correction factor per output, per identified
        # operating point; starts at 0 (i.e. no correction -> exactly
        # reproduces the verified offline model until data says otherwise)
        self._correction = {k: np.zeros(n) for k in OUTPUTS}
        self.n_updates = 0

    def _weights(self, u):
        """Triangular interpolation weights of u onto the identified
        operating points -- same neighborhood a change at u should
        influence, and by how much, so a step test far from u is left
        untouched."""
        pts = self.base_model.u_points
        if len(pts) == 1:
            return np.array([1.0])
        spacing = np.mean(np.diff(np.sort(pts)))
        d = np.abs(pts - u)
        w = np.clip(1.0 - d / max(2 * spacing, 1e-6), 0.0, 1.0)
        if w.sum() <= 1e-9:
            # u is far outside the identified range: nudge only the
            # nearest point, lightly, rather than doing nothing
            idx = int(np.argmin(d))
            w = np.zeros_like(w)
            w[idx] = 0.25
        return w

    def update(self, u, predicted_state, measured_state):
        """One LMS update using a single closed-loop (prediction,
        measurement) pair at choke position u.

        predicted_state / measured_state: dicts with the OUTPUTS keys,
        both evaluated at (approximately) the same time step.
        """
        w = self._weights(u)
        for k in OUTPUTS:
            base_gain = self.base_model.gain_table[k]
            pred = predicted_state[k]
            meas = measured_state[k]
            scale = max(abs(np.mean(base_gain)), 1.0)
            rel_residual = (meas - pred) / scale

            step = self.lr * rel_residual * w
            step = np.clip(step, -self.max_step, self.max_step)
            new_corr = self._correction[k] + step
            new_corr = np.clip(new_corr, -self.max_drift, self.max_drift)
            self._correction[k] = new_corr
        self.n_updates += 1

    def max_drift_observed(self):
        """Largest |correction| currently applied to any output/point,
        as a fraction -- the headline "how far has the model moved"
        number for reporting."""
        return float(max(np.max(np.abs(v)) for v in self._correction.values()))

    def get_adapted_model(self):
        """Return a NEW GainScheduledModel with the current corrections
        applied to gain_table. tau_table is passed through unchanged.
        The base_model itself is never modified."""
        adapted_gain = {
            k: self.base_model.gain_table[k] * (1.0 + self._correction[k])
            for k in OUTPUTS
        }
        return GainScheduledModel(
            self.base_model.u_points, adapted_gain, self.base_model.tau_table
        )
