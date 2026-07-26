"""
mock_simulator.py
==================
DEV / DEMO ONLY -- NOT PART OF THE SUBMITTED CONTROL SOLUTION.

Honeywell's problem statement says a Python simulator representing the
single naturally-flowing well will be provided. It was not attached to
the problem statement we received (only the reference CSV + PPT template
were). To develop, test and demo the identification + MPC pipeline we
need *something* that exposes the same interface:

    Q, WHP, FLP, BHP = simulator.step(choke_pct)

so this file builds a self-consistent, physically-plausible stand-in.
It is intentionally NOT tuned to reproduce the reference CSV numbers --
the control code (control/identification.py, control/model.py,
control/mpc.py) never looks inside this file or assumes anything about
its parameters. It only ever calls .step(u) and .reset(), exactly the
contract Honeywell described. When the real simulator is substituted,
nothing in control/ needs to change.

Physics sketch (kept deliberately simple, not a rigorous nodal analysis):
  - Reservoir inflow (linear IPR):      Q_ss driven by (Pr - BHP)
  - Choke valve pressure drop:          WHP - FLP ~ f(Q, u)
  - Tubing friction + hydrostatic:      BHP - WHP grows with Q
  - First-order lag on every output, since a real well does not jump to
    steady state instantly after a choke move (the reference CSV shows
    the same slow-settling behaviour).
"""

import numpy as np


class WellSimulator:
    """Single naturally-flowing oil well, choke-controlled.

    Ground-truth parameters below are the "unknown" plant. The control
    stack never reads them directly -- it only sees noisy step() output,
    same as it would with Honeywell's real simulator.
    """

    def __init__(self, dt_hr=1.0, seed=42, sensor_noise=True):
        self.dt = dt_hr
        self.rng = np.random.default_rng(seed)
        self.sensor_noise = sensor_noise

        # --- "true" plant parameters (unknown to the control code) ---
        # Rough order-of-magnitude anchored to typical onshore well values
        # (and broadly consistent with the psi/bbl-hr ranges in Honeywell's
        # reference CSV), but NOT fitted to that CSV -- this is a separate,
        # independent plant used only for development/demo purposes.
        self.Pr = 3600.0        # reservoir pressure, psi
        self.J = 0.11           # productivity index, bbl/hr/psi
        self.Pbackpressure = 110.0   # separator / manifold pressure, psi
        self.Cv = 6.0            # choke valve coefficient
        self.friction_k = 0.004  # tubing friction coefficient
        self.hydrostatic = 2650.0  # tubing hydrostatic head, psi

        # first-order lag time constants (hours) -- different per output,
        # mirrors the slow, not-fully-settled behaviour seen in the
        # reference dataset (steps of 20-30 hr not reaching steady state)
        self.tau = {"Q": 14.0, "WHP": 17.0, "FLP": 15.0, "BHP": 20.0}

        # sensor noise std devs (small, realistic measurement noise)
        self.noise_std = {"Q": 0.35, "WHP": 0.8, "FLP": 0.8, "BHP": 1.2}

        self.reset()

    def reset(self, choke0=25.0):
        self.u = float(choke0)
        ss = self._steady_state(self.u)
        self.state = dict(ss)  # current (lagged) internal state
        self.t = 0.0
        return self._measure()

    # ---- steady-state relations (nonlinear in u) -----------------
    def _steady_state(self, u):
        u = np.clip(u, 0.0, 100.0)
        uf = u / 100.0

        # Choke "opening area" effect saturates at high opening -- mild
        # nonlinearity, deliberately not disclosed/assumed by the
        # identification code.
        cv_eff = self.Cv * (uf ** 0.65)

        # Solve coupled steady state by fixed-point iteration:
        # Q = J*(Pr - BHP); BHP = WHP + friction(Q); WHP = FLP + choke_dp(Q,u); FLP = Pback + small friction(Q)
        Q = 100.0
        for _ in range(80):
            FLP = self.Pbackpressure + 0.06 * Q
            choke_dp = (Q / max(cv_eff, 1e-3)) ** 2 * 0.09
            WHP = FLP + choke_dp
            BHP = self.hydrostatic + WHP + self.friction_k * Q ** 1.2
            Q_new = self.J * max(self.Pr - BHP, 0.0)
            Q = 0.5 * Q + 0.5 * Q_new
        return {"Q": Q, "WHP": WHP, "FLP": FLP, "BHP": BHP}

    def _measure(self):
        out = {}
        for k, v in self.state.items():
            if self.sensor_noise:
                out[k] = v + self.rng.normal(0, self.noise_std[k])
            else:
                out[k] = v
        return out["Q"], out["WHP"], out["FLP"], out["BHP"]

    def step(self, choke_pct):
        """Advance one control interval (dt hours) with choke set to choke_pct.
        Matches the interface given in the problem statement:
            Q, WHP, FLP, BHP = simulator.step(choke_position)
        """
        self.u = float(np.clip(choke_pct, 0.0, 100.0))
        ss = self._steady_state(self.u)
        for k in self.state:
            tau = self.tau[k]
            alpha = self.dt / tau
            self.state[k] = self.state[k] + alpha * (ss[k] - self.state[k])
        self.t += self.dt
        return self._measure()

    @property
    def choke(self):
        return self.u
