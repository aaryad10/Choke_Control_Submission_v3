"""
baseline_pid.py
================
NOT part of the submitted control solution -- a deliberately simple
baseline used only to QUANTIFY the value of the MPC approach.

Why include a baseline at all: "we built an MPC" is an assertion.
"Our MPC has zero constraint violations across 200 control steps while
a standard PID baseline breaches WHP 14 times" is evidence. This is a
classic PID-on-flow-rate controller -- the kind of simple loop an
operator might already have -- with the SAME hard limits (0-100%,
+-5%/step ramp) but NO knowledge of the WHP/FLP/BHP safety envelope,
because that's exactly the gap the MPC's predictive constraint
handling closes.

This file intentionally does not touch control/mpc.py, control/model.py,
or control/identification.py.
"""

import numpy as np


class PIDBaselineController:
    def __init__(self, kp=0.04, ki=0.01, max_ramp_pct=5.0, dt_hr=1.0):
        self.kp = kp
        self.ki = ki
        self.max_ramp = max_ramp_pct
        self.dt = dt_hr
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0

    def step(self, current_state, current_choke, target_Q):
        error = target_Q - current_state["Q"]
        self.integral += error * self.dt
        # simple anti-windup clamp
        self.integral = float(np.clip(self.integral, -500, 500))

        raw_du = self.kp * error + self.ki * self.integral
        du = float(np.clip(raw_du, -self.max_ramp, self.max_ramp))
        next_choke = float(np.clip(current_choke + du, 0.0, 100.0))
        return next_choke, {"du": du, "error": error}
