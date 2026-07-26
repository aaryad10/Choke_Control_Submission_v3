"""
drifting_simulator.py
======================
DEV / DEMO ONLY -- NOT part of the submitted control solution, and
kept SEPARATE from demo/mock_simulator.py (which stays exactly as
submitted/verified). This is a standalone test plant built only to
exercise and honestly evaluate the AI layer (ai/), which needs
conditions the static baseline plant doesn't produce:

  1. DriftingWellSimulator: same physical structure as WellSimulator,
     but the reservoir pressure Pr declines slowly over the run
     (reservoir depletion) so the true gain relationship drifts away
     from whatever was identified at t=0 -- this is exactly the
     situation ai/online_identification.py exists to track.

  2. Sensor fault injection: inject_fault(output, kind, start_step,
     ...) freezes ("stuck") or biases a chosen output's measurement
     from a given step onward, so ai/anomaly_detection.py can be
     tested against a KNOWN ground-truth fault rather than just
     ordinary noise.

Same .step(u) / .reset(u0) contract as mock_simulator.py, so it drops
into run_closed_loop-style loops unchanged.
"""

import numpy as np

from demo.mock_simulator import WellSimulator


class DriftingWellSimulator(WellSimulator):
    def __init__(self, dt_hr=1.0, seed=42, sensor_noise=True,
                 pr_decline_per_hr=1.2):
        """
        pr_decline_per_hr: reservoir pressure decline rate (psi/hr),
            applied every step -- a simple linear depletion trend.
            At 1.2 psi/hr this is roughly a 10% Pr decline over a
            ~300 hr run, enough to produce a measurable, honestly
            evaluable gain-table drift without being a cartoonish
            step change.
        """
        super().__init__(dt_hr=dt_hr, seed=seed, sensor_noise=sensor_noise)
        self.pr_decline_per_hr = pr_decline_per_hr
        self._fault = None  # dict describing an injected fault, or None
        self._step_count = 0
        self._frozen_value = None

    def inject_fault(self, output, kind="freeze", start_step=0, bias=0.0):
        """
        output: one of "Q","WHP","FLP","BHP"
        kind: "freeze" (sensor sticks at its last reading from
              start_step onward) or "bias" (constant additive offset
              from start_step onward).
        start_step: control step index (0-based) the fault begins.
        bias: offset in the output's own units, used only for kind="bias".
        """
        self._fault = {"output": output, "kind": kind,
                        "start_step": start_step, "bias": bias}
        self._frozen_value = None

    def step(self, choke_pct):
        # reservoir depletion: nudge Pr down a little every step,
        # BEFORE computing this step's steady state -- so the gain
        # relationship the plant actually exhibits keeps moving.
        self.Pr = max(self.Pr - self.pr_decline_per_hr * self.dt, 500.0)

        Q, WHP, FLP, BHP = super().step(choke_pct)
        out = {"Q": Q, "WHP": WHP, "FLP": FLP, "BHP": BHP}

        if self._fault is not None and self._step_count >= self._fault["start_step"]:
            k = self._fault["output"]
            if self._fault["kind"] == "freeze":
                if self._frozen_value is None:
                    self._frozen_value = out[k]
                out[k] = self._frozen_value
            elif self._fault["kind"] == "bias":
                out[k] = out[k] + self._fault["bias"]

        self._step_count += 1
        return out["Q"], out["WHP"], out["FLP"], out["BHP"]
