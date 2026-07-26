"""
ai_pipeline.py
===============
ADDITIVE AI LAYER -- orchestration wrapper. Combines
online_identification, anomaly_detection, forecasting and
adaptive_tuning AROUND the unmodified control.mpc.MPCController.

Hard requirement this file exists to satisfy: nothing in this AI layer
may be allowed to make the controller LESS safe than the verified
baseline, and nothing in it may be allowed to crash the control loop.
That is enforced structurally:

  - The verified MPCController and GainScheduledModel
    (control/mpc.py, control/model.py) are NEVER modified. This
    wrapper only ever constructs additional, disposable
    MPCController instances around an ADAPTED COPY of the model.
  - Every AI computation for a given step is wrapped in try/except.
    If ANY of it raises, this wrapper falls back to a plain
    MPCController.step() call on the ORIGINAL, unmodified,
    already-verified model and the ORIGINAL base safety margin for
    that single step, and records the fallback. The control loop
    itself never sees an AI-layer exception.
  - The adaptive margin can only ever scale the base safety margin
    UP (see adaptive_tuning.py), never down, so AI involvement cannot
    reduce the barrier cost's protection relative to the submitted
    baseline.
"""

from control.mpc import MPCController
from control import confidence as conf_mod

from ai.online_identification import RecursiveGainAdapter
from ai.anomaly_detection import AnomalyDetector
from ai.forecasting import HoltForecaster
from ai.adaptive_tuning import compute_adaptive_margin

OUTPUTS = ["Q", "WHP", "FLP", "BHP"]


class AIEnhancedMPC:
    def __init__(self, base_model, limits, base_safety_margin=3.0,
                 mpc_kwargs=None, fit_quality=None, low_snr_outputs=(),
                 enable_identification=True, enable_anomaly=True,
                 enable_forecast=True, enable_adaptive_margin=True):
        """
        base_model: control.model.GainScheduledModel, the verified
            offline-identified model. NEVER mutated.
        limits: same WHP/FLP/BHP limits dict used everywhere else.
        base_safety_margin: the project's own verified safety_margin
            (psi) -- the floor the adaptive margin scales up from.
        mpc_kwargs: extra kwargs forwarded to MPCController (horizon,
            dt_hr, max_ramp_pct, move_resolution, w_track, w_move,
            w_barrier). safety_margin is set separately, per step.
        fit_quality / low_snr_outputs: passed straight through to
            control.confidence.model_confidence, unmodified.
        """
        self.base_model = base_model
        self.limits = limits
        self.base_margin = base_safety_margin
        self.mpc_kwargs = dict(mpc_kwargs or {})
        self.fit_quality = fit_quality
        self.low_snr_outputs = low_snr_outputs

        self.enable_identification = enable_identification
        self.enable_anomaly = enable_anomaly
        self.enable_forecast = enable_forecast
        self.enable_adaptive_margin = enable_adaptive_margin

        self.adapter = RecursiveGainAdapter(base_model)
        self.anomaly = AnomalyDetector()
        self.forecasters = {k: HoltForecaster() for k in OUTPUTS}

        self._fallback_mpc = MPCController(
            base_model, limits, safety_margin=base_safety_margin, **self.mpc_kwargs
        )
        self._prev_state = None
        self._prev_choke = None
        self._prev_margin = None

        self.n_steps = 0
        self.n_fallbacks = 0
        self.diagnostics_log = []

    def _ai_step(self, current_state, current_choke, target_Q):
        """The AI-enhanced decision path. Any exception here is caught
        by step() and triggers the fail-safe fallback."""
        diag = {}

        # 1) Online identification update, using the PREVIOUS step's
        #    prediction vs. what actually got measured this step.
        if self.enable_identification and self._prev_state is not None:
            predicted = self.base_model.predict_step(self._prev_state, self._prev_choke)
            self.adapter.update(self._prev_choke, predicted, current_state)
        model = self.adapter.get_adapted_model() if self.enable_identification else self.base_model
        diag["max_gain_drift_frac"] = self.adapter.max_drift_observed() if self.enable_identification else 0.0

        # 2) Anomaly / fault detection on the same predicted-vs-measured pair.
        fault_likelihood = 0.0
        suspect = None
        if self.enable_anomaly and self._prev_state is not None:
            predicted = self.base_model.predict_step(self._prev_state, self._prev_choke)
            result = self.anomaly.update(predicted, current_state)
            fault_likelihood = result["fault_likelihood"]
            suspect = result["suspect_output"]
        diag["fault_likelihood"] = fault_likelihood
        diag["suspect_output"] = suspect

        # 3) Advisory forecast (does not feed back into control).
        if self.enable_forecast:
            self.forecasters["Q"].update(current_state["Q"])
            diag["Q_forecast_6step"] = self.forecasters["Q"].forecast(6)

        # 4) Model confidence (reusing control/confidence.py unmodified)
        #    + adaptive safety margin.
        m_conf = conf_mod.model_confidence(
            current_choke, model, self.fit_quality, known_low_snr_outputs=self.low_snr_outputs
        )
        if self.enable_adaptive_margin:
            margin, reasons = compute_adaptive_margin(
                self.base_margin, m_conf["label"], fault_likelihood,
                prev_margin=self._prev_margin,
            )
        else:
            margin, reasons = self.base_margin, ["adaptive margin disabled"]
        diag["model_confidence"] = m_conf["label"]
        diag["safety_margin_used"] = margin
        diag["margin_reasons"] = reasons

        # 5) Decide, using the ADAPTED model and the (possibly widened)
        #    margin, via the UNMODIFIED MPCController class.
        ctrl = MPCController(model, self.limits, safety_margin=margin, **self.mpc_kwargs)
        next_choke, info = ctrl.step(current_state, current_choke, target_Q)

        self._prev_margin = margin
        diag["used_fallback"] = False
        return next_choke, info, diag

    def step(self, current_state, current_choke, target_Q):
        """Fail-safe entry point. Tries the full AI-enhanced path;
        on ANY exception, falls back to the plain, verified
        MPCController on the original unmodified model for this step."""
        try:
            next_choke, info, diag = self._ai_step(current_state, current_choke, target_Q)
        except Exception as exc:  # noqa: BLE001 - intentional, this is the fail-safe boundary
            next_choke, info = self._fallback_mpc.step(current_state, current_choke, target_Q)
            diag = {"used_fallback": True, "fallback_reason": repr(exc),
                    "safety_margin_used": self.base_margin}
            self.n_fallbacks += 1

        self._prev_state = dict(current_state)
        self._prev_choke = current_choke
        self.n_steps += 1
        self.diagnostics_log.append(diag)
        return next_choke, info, diag
