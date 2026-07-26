"""
forecasting.py
===============
ADDITIVE AI LAYER -- short-horizon advisory forecaster. Purely
informational: nothing in control/mpc.py reads this module's output,
so it can NEVER change a control decision. It exists to give an
operator a look-ahead trend line (e.g. "Q is trending down, expect to
miss target in ~6 hours if nothing changes") on top of the MPC's own
closed-loop control.

Method: Holt's linear trend (double exponential smoothing) on the
measured process variable. Simple, well-understood, no training data
or hyperparameter search required, degrades gracefully with sparse
data by design -- appropriate for an advisory signal on top of a
safety-critical controller, where a black-box forecaster would be an
unjustified complexity/risk trade for a purely informational output.
"""

import numpy as np


class HoltForecaster:
    def __init__(self, alpha=0.4, beta=0.15):
        """
        alpha: smoothing factor for the level.
        beta: smoothing factor for the trend.
        """
        self.alpha = alpha
        self.beta = beta
        self.level = None
        self.trend = 0.0
        self.n = 0

    def update(self, value):
        if self.level is None:
            self.level = value
            self.trend = 0.0
        else:
            prev_level = self.level
            self.level = self.alpha * value + (1 - self.alpha) * (self.level + self.trend)
            self.trend = self.beta * (self.level - prev_level) + (1 - self.beta) * self.trend
        self.n += 1

    def forecast(self, steps_ahead):
        """Return an array of `steps_ahead` forecast values beyond the
        most recent update. Returns None if not enough data yet."""
        if self.level is None:
            return None
        h = np.arange(1, steps_ahead + 1)
        return self.level + h * self.trend

    def one_step_ahead(self):
        if self.level is None:
            return None
        return self.level + self.trend
