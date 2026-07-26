# AI/ML Enhancement Layer — Project Report

**Autonomous Production Choke Controller, Round 3**

This report covers the new `code/ai/` package only. It assumes the
reader is already familiar with (or will separately read) the core
MPC solution and its verification, which are documented in
`ENGINEERING_REVIEW.md` §§1–8 and are **unchanged** by this round.

All numbers in this report are measured, from actually running
`code/run_ai_evaluation.py` in this submission — reproducible by
re-running that script. Nothing here is projected or estimated.

---

## 1. Motivation

The submitted controller (§§1–8) uses a gain-scheduled model identified
once, offline, from step-test data. That is the right design for a
*safety-critical, auditable* control path — but a static model cannot
track a plant that changes after commissioning: reservoir depletion,
choke wear, sensor drift or failure. This layer answers "what happens
months into operation, when the identified model no longer matches the
well," without touching the verified controller itself.

## 2. Architecture

![AI Architecture](plots/ai_architecture.png)

Four independent, individually-disableable components, combined by one
orchestrator (`ai/ai_pipeline.py: AIEnhancedMPC`) that wraps — never
modifies — the original `MPCController` and `GainScheduledModel`:

| Component | File | Role |
|---|---|---|
| Online identification | `ai/online_identification.py` | Recursive, bounded (±15%), rate-limited adaptation of the steady-state gain table from closed-loop data |
| Anomaly detection | `ai/anomaly_detection.py` | EWMA residual + z-score fault-likelihood scoring, rule-based |
| Forecasting | `ai/forecasting.py` | Advisory-only Holt's-linear-trend look-ahead; not read by the controller |
| Adaptive tuning | `ai/adaptive_tuning.py` | Scales `safety_margin` up (never down) under lower model confidence or suspected faults |

**Fail-safe by construction:** `AIEnhancedMPC.step()` wraps the entire
AI-enhanced decision path in a `try/except`. Any exception in any
component falls back to a plain call to the unmodified `MPCController`
on the original, verified model for that step. This was exercised
manually by forced-exception testing during development (§6).

## 3. Test methodology

A dedicated, test-only plant, `demo/drifting_simulator.py`, kept
separate from the submitted `demo/mock_simulator.py`:

- **Reservoir depletion:** linear decline in reservoir pressure
  (`Pr`) over the run, so the true gain relationship drifts away from
  what was identified at t=0.
- **Injectable sensor faults:** `inject_fault(output, kind="freeze"
  | "bias", start_step, ...)` — a chosen output's *measurement* is
  frozen or biased from a given step onward, independent of the
  simulator's true internal state.

## 4. Results

### 4.1 Drift tracking

250-step closed-loop run, reservoir pressure declining ~1.2 psi/hr,
target step 78 → 92 bbl/hr at step 40. Static MPC (original model,
never updated) vs. `AIEnhancedMPC`, same plant seed:

| Controller | Constraint violations (WHP/FLP/BHP, 250 steps) |
|---|---|
| Static MPC | 8 |
| AI-enhanced MPC | 0 |

![Drift comparison](plots/ai_drift_comparison.png)

The recursive adapter tracked gain-table drift up to **15.0%**, which
is exactly its configured cap (`max_drift_frac=0.15`) — see the
limitation noted in §5.

AI-layer computational overhead: **4.28 ms/step mean, 7.23 ms/step
max**, against a 1-hour control interval (negligible). Fallbacks
triggered during this run: **0 / 250** — the AI path completed
normally throughout.

### 4.2 Forecast accuracy (advisory only)

Same 250-step run, Holt forecaster 1-step-ahead prediction of Q vs.
realized Q (n=249 comparable points):

- RMSE: **0.478 bbl/hr**
- MAPE: **0.535%**

This number is informational only — the forecaster's output is never
read by the controller and cannot affect a control decision.

### 4.3 Anomaly detection

WHP sensor frozen at step 50, two independent 100-step runs:

| Scenario | Result |
|---|---|
| Fault injected shortly after a target change (transient) | Detected **3 steps** after injection |
| Same fault injected with no further target change (steady state) | **Not detected** within the 100-step window |

![Anomaly detection](plots/ai_anomaly_detection.png)

## 5. Disclosed limitations

These are measured findings, not hypothetical caveats:

1. **The gain-drift cap is a real ceiling.** In the drift run the
   adapter's tracked correction reached its configured 15% cap and
   stayed there — actual plant drift over that run may exceed what the
   adapter is permitted to track. This is a deliberate bound (against
   runaway adaptation), not an oversight; longer-drift deployments
   would need either a larger, re-verified cap or periodic
   re-identification, not removal of the bound.

2. **Anomaly detection needs a transient to reliably expose a frozen
   sensor.** A stuck reading that happens to sit near the plant's
   settled value produces a small residual at steady state, so the
   residual-based detector can miss it until the next disturbance. A
   production deployment would want a complementary check (e.g. "this
   reading's raw variance has been ~zero for N hours") alongside this
   detector, not instead of it.

3. **The EWMA baseline had to be explicitly protected from adapting to
   a sustained fault.** An earlier version updated its mean/variance
   at full rate on every sample, including anomalous ones — a
   *sustained* fault got absorbed into the detector's own "new normal"
   within a few steps and stopped being flagged, even during a
   transient. The fix (down-weighting the baseline update on
   flagged-anomalous samples) is reflected in the §4.3 transient
   result; it's disclosed here because it was a real failure mode
   found and fixed during evaluation, not a hypothetical one.

4. **Adaptive margin and fault scores are rule-based by design**
   (matching `control/confidence.py`'s own philosophy) — auditable,
   but not a substitute for a fuller learned condition-monitoring
   system if one is ever required.

## 6. Fail-safe verification

Forcing an exception in each of the four AI components in turn (manual
test, not part of the automated evaluation run) confirms
`AIEnhancedMPC.step()` falls back to a plain `MPCController.step()`
call on the original model, and increments `n_fallbacks` accordingly,
in every case.

## 7. How to reproduce

```
cd code
python run_ai_evaluation.py        # regenerates all numbers/plots above
python make_architecture_diagram.py  # regenerates plots/ai_architecture.png
```

Each AI component can be isolated via
`AIEnhancedMPC(..., enable_identification=, enable_anomaly=,
enable_forecast=, enable_adaptive_margin=)`.

## 8. References

See `ENGINEERING_REVIEW.md` §"References" for the specific sources
(Åström & Wittenmark on adaptive control, Rugh & Shamma on gain
scheduling, Montgomery on SPC/EWMA methods, Holt on linear-trend
smoothing, Camacho & Bordons on MPC) the methods in this layer are
drawn from.
