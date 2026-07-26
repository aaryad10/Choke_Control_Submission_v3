"""
mpc.py
======
PART OF THE SUBMITTED SOLUTION.

Constraint-aware predictive choke controller.

Design choices (and why):

1. Brute-force candidate search over choke MOVES, not choke positions.
   The problem statement explicitly allows this ("a simplified MPC
   implementation based on brute-force candidate evaluation is
   acceptable"). At each control step we only need to search moves in
   [-5%, +5%] (the ramp-rate limit) at a fine resolution -- a small,
   cheap search, no optimization library required.

2. Weighted cost function (tracking error + move penalty + soft
   constraint barrier) instead of hard if/else logic for "is this
   move allowed". This is how real MPC handles the "how close to a
   limit is too close" trade-off, and -- importantly -- it handles the
   infeasible-target scenario (Scenario C) automatically: when no
   candidate can reach the target without a barrier penalty firing,
   the optimizer naturally settles at whatever candidate gets closest
   to target while keeping the barrier at zero (i.e. the maximum safe
   rate), with no special-casing needed for "target unreachable".

3. HARD limits (choke 0-100%, ramp rate +-5%/step) are enforced by
   construction -- they simply aren't in the candidate set, so they
   can never be violated regardless of cost weights.

4. Predicted constraint violations (WHP/FLP/BHP outside safe range)
   are handled as a SOFT barrier in the cost (very large penalty, not
   infinite) rather than outright candidate rejection. Two reasons:
   pure rejection can leave zero feasible candidates near an edge case
   (leaving the controller with no legal action at all), and a soft
   barrier still lets the controller pick "least-bad" if every option
   is borderline, while a large-enough weight means it will never
   choose an unsafe move over a safe one when a safe one exists.
"""

import numpy as np

OUTPUTS = ["Q", "WHP", "FLP", "BHP"]


class MPCController:
    def __init__(self, model, limits, horizon=6, dt_hr=1.0,
                 max_ramp_pct=5.0, move_resolution=0.5,
                 w_track=1.0, w_move=0.02, w_barrier=5e4,
                 safety_margin=0.0):
        """
        model: control.model.GainScheduledModel
        limits: dict with keys 'WHP','FLP','BHP' -> (low, high) safe range
        horizon: number of future control steps considered per decision
        max_ramp_pct: max |choke move| per control step
        move_resolution: candidate move search grid resolution (%)
        w_track / w_move / w_barrier: cost function weights
        safety_margin: extra psi margin subtracted/added inside the
            constraint limits before evaluating the barrier, to absorb
            measurement noise / model error (see validation notes --
            this is what caught and fixed the Scenario C near-limit
            breach under noisy measurements).
        """
        self.model = model
        self.limits = limits
        self.horizon = horizon
        self.dt = dt_hr
        self.max_ramp = max_ramp_pct
        self.move_res = move_resolution
        self.w_track = w_track
        self.w_move = w_move
        self.w_barrier = w_barrier
        self.margin = safety_margin

    def _barrier_cost(self, predicted_state):
        cost = 0.0
        violated = False
        for k in ("WHP", "FLP", "BHP"):
            lo, hi = self.limits[k]
            lo_eff = lo + self.margin
            hi_eff = hi - self.margin
            v = predicted_state[k]
            if v < lo_eff:
                cost += (lo_eff - v) ** 2
                violated = True
            elif v > hi_eff:
                cost += (v - hi_eff) ** 2
                violated = True
        return cost, violated

    def _candidate_moves(self):
        n = int(round(2 * self.max_ramp / self.move_res)) + 1
        return np.linspace(-self.max_ramp, self.max_ramp, n)

    def step(self, current_state, current_choke, target_Q):
        """Decide the next choke position.

        current_state: dict with Q, WHP, FLP, BHP (latest measurement)
        current_choke: current choke position (%)
        target_Q: desired oil flow rate (bbl/hr)

        Returns: (next_choke_pct, info_dict)
        """
        candidates = self._candidate_moves()
        best_cost = np.inf
        best_du = 0.0
        best_info = None

        for du in candidates:
            u0 = float(np.clip(current_choke + du, 0.0, 100.0))
            # naive persistence assumption over the rest of the horizon:
            # hold the new choke position for the remaining steps. This
            # keeps the search space small (one decision variable) while
            # still evaluating the full predicted trajectory for safety.
            u_seq = [u0] * self.horizon
            traj = self.model.predict_horizon(current_state, u_seq, dt_hr=self.dt)

            track_cost = 0.0
            barrier_cost = 0.0
            any_violation = False
            for i, s in enumerate(traj):
                weight = (i + 1) / self.horizon  # weight later steps more
                track_cost += weight * (s["Q"] - target_Q) ** 2
                bc, viol = self._barrier_cost(s)
                barrier_cost += bc
                any_violation = any_violation or viol

            move_cost = du ** 2

            total = (self.w_track * track_cost
                     + self.w_move * move_cost
                     + self.w_barrier * barrier_cost)

            if total < best_cost:
                best_cost = total
                best_du = du
                best_info = {
                    "predicted_final_state": traj[-1],
                    "any_violation": any_violation,
                    "track_cost": track_cost,
                    "barrier_cost": barrier_cost,
                }

        next_choke = float(np.clip(current_choke + best_du, 0.0, 100.0))
        best_info["du"] = best_du
        best_info["next_choke"] = next_choke
        return next_choke, best_info
