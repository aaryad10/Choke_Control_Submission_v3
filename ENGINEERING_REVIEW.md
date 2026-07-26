# Engineering Review — Autonomous Production Choke Controller

This document adds engineering credibility artifacts on top of the final
architecture (identification -> gain-scheduled model -> brute-force MPC with
a soft-barrier cost). §§1–8 describe that core solution, which is
**unchanged** by this round: no algorithm was altered, no feature was added
to `control/mpc.py` or `control/model.py`, and nothing in the submitted
control path depends on AI/ML.

§9 (new, this round) adds a purely **additive** AI/ML enhancement layer
(`ai/`) that sits *around* the unmodified controller — online model
adaptation, statistical anomaly detection, an advisory forecaster, and
rule-based adaptive safety margins — with a hard fail-safe fallback to the
original, verified controller if any part of it errors. It is optional,
disableable per-component, and its performance claims below are measured
from actual runs of the code in this submission, including a disclosed
limitation of the anomaly detector rather than only favorable results.

Project stages, updated:

```
Identification -> VERIFICATION -> Validation -> Comparative Evidence -> AI Enhancement Layer
 (unchanged)       (unchanged, §5)  (unchanged)   (unchanged, run_comparison.py)   (new, §9, additive/optional)
```

Verification asks "are we allowed to trust this model?" Validation asks
"does the closed loop perform?" These are different questions; running
scenarios A/B/C is not a substitute for checking the assumptions underneath
them, and vice versa.

---

## 1. Engineering Decisions — alternatives considered and rejected

Every non-trivial choice in the codebase already carried a rationale
comment; this section makes those rationales explicit as a decision log,
adds the alternatives that were *not* built, and states why.

### 1.1 Identification structure: FOPDT per operating point vs. alternatives

| Alternative | Why rejected |
|---|---|
| Single nonlinear physics equation (e.g. full nodal-analysis IPR + choke equation) fit to all step-test data at once | With only 7 operating points, fitting a multi-parameter nonlinear physics model is overfitting dressed as rigor — more free parameters than independently-informative data points, and the fit would be unverifiable without a much larger identification campaign. |
| Single linear (one gain, one tau) model across the full 0–100% range | Directly falsified by the identification data itself (see identified_gain_curve.png / §5): steady-state gain is not constant across the range. A single linear model would systematically mis-predict at both ends of the choke travel. |
| Higher-order (2nd order, or FOPDT **with** dead time) per operating point | §5.3 (No dead-time check) shows the response begins moving within the first sample at every hold — there is no dead time resolvable at a 1 hr control interval to identify. Adding a dead-time or second pole parameter to a 1-hr-sampled, noisy, ~20–90 hr hold would not be identifiable — it would fit noise, not additional real dynamics. |
| **Selected: gain-scheduled FOPDT (successive linearization)** | Simplest structure that is *not falsified* by the data (unlike a single linear model), and does not add unidentifiable parameters (unlike a full nonlinear or higher-order fit). This is standard industrial APC practice for exactly this data-scarcity regime. |

### 1.2 Step-test hold duration: adaptive settle-detection vs. alternatives

| Alternative | Why rejected |
|---|---|
| Fixed hold duration (e.g. 24 hr per level, matching the reference dataset's 19–29 hr holds) | The reference dataset itself shows these fixed durations are sometimes not enough to fully settle (see notebook §1) — using the same fixed duration would silently inherit that risk. |
| Fixed, very long duration (e.g. 150 hr per level) to be safe | Wastes identification-campaign time for holds that settle much faster (e.g. u=85% settles by ~15 hr per verification report) — poor use of a limited data-collection budget when 7 levels must be tested. |
| **Selected: adaptive, slope-based stopping (min 15 hr, max 90 hr)** | Matches actual settling behavior per operating point rather than assuming one duration fits all; bounded on both ends so a pathological hold cannot run forever or stop too early. Verified post-hoc in §5.1. |

### 1.3 Controller search: brute-force grid vs. alternatives

| Alternative | Why rejected |
|---|---|
| QP/optimization library (e.g. `scipy.optimize.minimize`, `cvxpy`) over the full horizon's move sequence | The problem statement explicitly allows brute-force search over ramp-limited single-step moves; a full-horizon QP is more machinery for a decision space this constrained (moves bounded to ±5%) without a corresponding accuracy gain — see §2 for the horizon/persistence tradeoff this implies. |
| Gradient-based single-step optimization | The move space is one bounded scalar per step (±5%, resolution 0.5%) — a grid search over ~21 candidates is already exhaustive and cheaper to reason about (and verify) than a gradient method, with identical guarantees on this small a space. |
| **Selected: brute-force grid over the ramp-limited move** | Exhaustive (not heuristic) over the actual decision space at each step, trivially fast (see §7 computation-time KPIs), and every candidate's safety can be checked directly rather than trusted to converge correctly. |

### 1.4 Constraint handling: soft barrier vs. alternatives

| Alternative | Why rejected |
|---|---|
| Hard rejection of any candidate predicted to violate a limit | Can leave zero feasible candidates near an edge case (no legal action at all) and provides no mechanism for the "infeasible target" scenario (C) to resolve gracefully — the controller would need special-case logic to detect "no candidate available" and decide what to do instead. |
| No constraint handling in the cost; clip choke position only, hope pressures stay in range | Does not use the model's own pressure predictions at all — defeats the purpose of a predictive controller and offers no defensible safety argument. |
| **Selected: large (not infinite) barrier penalty inside a weighted cost** | Always leaves a "least-bad" candidate available, naturally produces the "settle at max safe rate" behavior in Scenario C with zero special-case code, and a large-enough weight (5e4) makes the barrier dominate tracking/move cost whenever any safe candidate exists. See §2 for how the weight and the standalone `safety_margin` parameter were chosen. |

### 1.5 Validation methodology: independent plant instance vs. alternatives

| Alternative | Why rejected |
|---|---|
| Validate against the same simulator instance used for identification | Circular — the model IS the plant in that case, so it looks perfect regardless of real robustness. |
| Validate against the same simulator instance, noise disabled | Removes the exact effect (measurement noise) most likely to reveal a near-limit constraint issue in a real deployment. |
| **Selected: independently-seeded plant instance, sensor noise on** | Non-circular by construction, and this choice is what surfaced a real near-limit issue during development, fixed via the `safety_margin` parameter (see §2.4). |

---

## 2. Engineering Tradeoffs

Every tunable parameter below was chosen, not defaulted; this states the
tradeoff each one sits on.

### 2.1 Prediction horizon (`horizon=6`, i.e. 6 hours)

- **Longer horizon** → sees further ahead, in principle better anticipates a
  constraint before it's reached — but the controller uses a **persistence
  assumption** (hold the new choke position for the rest of the horizon,
  §1.3) rather than optimizing a full move sequence, so a much longer
  horizon mostly adds prediction-model error (compounding gain-scheduled
  re-linearization drift) without adding decision quality, at higher
  per-step compute cost (§7).
- **Shorter horizon** → cheaper, less compounding model error, but less
  anticipation of a slowly-developing constraint approach.
- **Chosen (6 hr):** long enough to see a hold's dynamics start to
  approach steady state (fitted time constants for Q/WHP/BHP are mostly in
  the 5–20 hr range, per the identification tables) without extrapolating
  the persistence assumption across many re-linearizations.

### 2.2 Search resolution (`move_resolution=0.5%`, `max_ramp_pct=5%`)

- **Finer resolution** (e.g. 0.1%) → smoother, marginally more precise
  choke moves; ~5x more candidates evaluated per step for a benefit inside
  measurement noise (sensor noise std on Q is 0.35 bbl/hr — well below
  what a 0.1% vs 0.5% choke difference would produce).
- **Coarser resolution** (e.g. 2%) → cheaper, but move granularity becomes
  visible in the tracking trace and risks under-using the ±5% ramp budget.
- **Chosen (0.5%):** ~21 candidates per step (§7's `trajectories_evaluated`
  KPI) — well under the resolution where sensor noise would swamp the
  difference, at negligible compute cost.

### 2.3 Cost weights (`w_track=1.0`, `w_move=0.02`, `w_barrier=5e4`)

- **`w_move` too high** → sluggish tracking, controller reluctant to move
  even when safely able to; **too low** → chattering, unnecessary actuator
  wear (this is why control effort / actuator movement is now tracked
  explicitly, §7).
- **`w_barrier` too low** → soft constraint stops being effectively hard;
  **too high (beyond dominance)** → no further safety benefit, only
  numerical scale sensitivity.
- **Chosen:** `w_barrier` set 4–5 orders of magnitude above `w_track` so
  that as soon as any predicted violation exists, it dominates the total
  cost regardless of how good the tracking would otherwise be — verified
  empirically by the zero-violation result across every scenario (§7).
  `w_move` set low enough that the controller isn't tracking-averse, high
  enough to discourage move-for-move's-sake when the target is already
  met (visible in the small average move size at steady state, §7).

### 2.4 Safety margin (`safety_margin=3.0` psi)

- **Robustness vs. achievable production:** every psi of margin reserved
  inside the barrier cost is production headroom given up (the controller
  will stop pushing slightly before the literal limit). Too small a
  margin risks nuisance-tripping on sensor noise or small model error;
  too large unnecessarily sacrifices production.
- **Chosen (3.0 psi):** small relative to the ~250–260 psi WHP band and
  ~40 psi FLP band, but non-zero specifically because independent
  validation (§1.5) surfaced a real near-limit breach without it — the
  value is the smallest that resolved that observed issue, not an
  arbitrary round number.

### 2.5 Robustness vs. computation

All of the above lean toward "cheap and exhaustively verifiable" over
"marginally more optimal but harder to reason about" — a brute-force grid
search is easy to audit (every candidate's predicted trajectory and cost is
inspectable) at a computational cost (§7) that is a rounding error against
the 1-hour control interval. This is a deliberate choice: in a safety-
constrained industrial context, an easy-to-verify sub-optimal solution is
preferred over a harder-to-verify optimal one, given how much computational
budget (1 hour) is actually available.

---

## 3. Verification Stage

`code/control/verification.py` + `code/run_verification.py` implement an
explicit stage between identification and validation. Each check is a
plain assertion computed from already-collected step-test data — nothing
new is measured, nothing in identification.py/model.py/mpc.py changes.

Checks performed:

1. **Settling achieved** before each hold ended (re-verified with a
   stricter slope threshold than the adaptive stopping rule used).
2. **FOPDT fit quality**, scored only on hold-outputs with sufficient
   signal-to-noise (a hold-output with span within a few multiples of its
   own noise floor produces a meaningless R² regardless of true fit
   quality — scoring it anyway would hide a real finding inside sampling
   noise).
3. **No resolvable dead time**, matching the assumption stated in
   `identification.py`'s `_fopdt`.
4. **Operating range coverage** — how large the largest interpolation/
   extrapolation gap is between tested choke levels.
5. **Time constants are physically determined**, not artifacts of the
   curve-fit optimizer running to its bound (`fit_fopdt`'s `[0.2, 300]` hr
   bounds).
6. **Identified gain trend matches physical expectation** (Q should not
   decrease, WHP should not increase, as choke opens further).
7. **Simulator interface contract** — confirms `simulator.step(u)` returns
   exactly `(Q, WHP, FLP, BHP)`, so swapping in Honeywell's real simulator
   is a drop-in change.

**Current verification result: 3 PASS, 4 WARN, 0 FAIL.** No failures — the
WARNs are known, bounded, and documented (not silently accepted):

- FOPDT fit quality: **FLP's transient span is only ~2–4x its own sensor
  noise floor at every one of the 7 tested operating points** — its fitted
  time constant is noise-dominated, not necessarily wrong, but
  lower-confidence than Q/WHP/BHP's. This is a genuine property of this
  process (FLP moves very little with choke position relative to the
  other three outputs), not a code defect. It is exactly what the model
  confidence indicator (§6) downweights for.
- No dead time: the smallest first-sample fractional move (1.3%) is below
  the 5% "comfortably resolvable" threshold used here, though still
  nonzero — consistent with "no *resolvable* dead time," not proof of
  *zero* dead time. Framed exactly that way rather than overclaiming.
- Time constants near optimizer bounds: a handful of FLP (and one Q) fits
  land near the `fit_fopdt` bounds — consistent with the low-SNR finding
  above; same root cause, not an independent problem.
- Gain trend: Q decreases at 2 of 6 consecutive tested-point transitions —
  small (within measurement noise of the identification run itself) but
  not literally zero; flagged rather than hidden.

`run_verification.py` saves the full report to
`code/outputs/verification_report.txt`; re-running it against Honeywell's
real simulator (once substituted for the mock) re-verifies these same
assumptions against real data before any validation result from it is
trusted.

---

## 4. Failure Analysis

What the controller is expected to do — and why — when an assumption is
wrong, not just when everything works.

| Failure mode | Expected controller behavior | Why | Residual risk |
|---|---|---|---|
| **Model systematically wrong** (identified gain/tau off from the true plant, beyond noise) | Tracking error persists or oscillates; the *safety* behavior is unaffected because hard limits (0–100%, ±5%/step ramp) are enforced by construction regardless of model correctness — a wrong model can make the controller track badly, but cannot make it exceed a hard limit. | Hard limits don't depend on the model at all (§1.4); only the barrier's *soft* constraint handling depends on model accuracy. | If the model is wrong in the direction that makes a real constraint look further away than it is, the soft barrier could under-react — this is exactly why `safety_margin` (§2.4) exists as a buffer, and why model confidence (§6) is reported alongside every recommendation. |
| **Noisy measurements** (sensor noise larger than assumed) | Individual control moves are noisier (each `ctrl.step()` call sees a noisy `current_state`), but constraint enforcement uses the *current* measurement directly (not a filtered/trusted state), so a single noisy sample cannot be predicted past — it's re-measured and re-optimized every step. | The controller re-plans from scratch every control interval rather than trusting an internal state estimate; there is no persistent state to be "poisoned" by one bad sample. | Persistently biased (not just noisy) sensors would look identical to a model error to this controller — see the row above. Verification (§3) checks noise floor vs. transient span, but does not detect a sensor bias. |
| **Infeasible target** (requested rate exceeds what's achievable within limits) | Handled with **zero special-case code** (§1.4): every candidate's predicted trajectory hits the barrier before reaching the impossible target, so the optimizer settles at whatever candidate gets closest to target while keeping barrier cost at zero — i.e. the maximum safe rate. Demonstrated in Scenario C. | Direct consequence of the soft-barrier cost design, not an added rule. | None specific to this — this is the scenario the architecture was explicitly designed to resolve automatically. |
| **Identification errors** (a bad hold, e.g. didn't settle, or a bad FOPDT fit) | Bad `yss`/`tau` values propagate into the gain-scheduled table and degrade predictions locally around that operating point; `fit_fopdt`'s bounded optimizer (§1.1) and the "trust the data over the fit if wildly off" fallback in `identification.py` limit how far a single bad fit can go, but do not eliminate the risk. | The fallback catches gross optimizer failures; it does not catch a *plausible but wrong* fit from a hold that looked settled but wasn't (§3, check 1, addresses this directly by re-verifying settling independently). | This is precisely why Verification (§3) exists as a separate stage — an identification error that survives `identification.py`'s own fallback should be caught by an independent check before it's trusted downstream. If verification shows a FAIL (not currently the case), the recommended action is: do not trust validation results until the underlying hold is re-run or excluded. |
| **Extrapolation beyond identified range** | `model.py`'s `steady_state()`/`time_constant()` clamp to `[u_min, u_max]` (10–100% in the current identification), so the model never silently extrapolates a nonlinear curve past its tested range — it flatlines at the edge value instead. | Explicit clamping in `GainScheduledModel`, unchanged. | A choke position between 0–10% (below the lowest tested level) uses the 10% model behavior, which may not match reality if the curve is steeper there. Flagged as LOW model confidence (§6) whenever the controller operates outside `[u_min, u_max]`. |

---

## 5. Controller / Model Confidence Indicator

`code/control/confidence.py` — **rule-based, engineering-reasoning only.
No machine learning, no learned weights, no black-box score.** Every
number feeding the label is one an engineer could compute by hand in a
design review and defend line by line.

**Model confidence** (how much to trust the model's prediction here):
1. Is the current choke position inside the identified range, or
   extrapolated (clamped)? → outside range is an automatic LOW.
2. How close is it to the nearest *tested* operating point, relative to
   the average spacing between tested points? Close = denser
   interpolation neighborhood = more trustworthy.
3. What was the FOPDT fit quality (§3, check 2) near this point, for the
   *reliable* (adequate signal-to-noise) outputs? A separately-flagged
   low-SNR output (FLP, per §3) caps confidence at MEDIUM rather than
   forcing LOW on its own — it's an already-documented, bounded
   limitation, not a new red flag every time it's evaluated.

**Controller confidence** (given the model, how much margin does the
chosen action leave): the predicted distance from the nearest active
constraint (WHP/FLP/BHP) to its limit, as a fraction of that constraint's
full safe band. Above 20% margin = HIGH, 5–20% = MEDIUM, below 5% = LOW.

**Overall confidence = the *minimum* of the two** (not an average) — a
confident controller acting on an untrustworthy model is not trustworthy,
and vice versa. This mirrors how the project already treats safety margins
elsewhere (worst-case combination, not averaged).

Every label ships with the specific reason(s) behind it — "Confidence:
LOW" alone would be exactly the unexplained black-box output this
indicator exists to avoid.

**What the current results actually show** (from
`run_full_evaluation.py`, printed in full in `code/outputs/`):

- **Scenario A: MEDIUM.** Comfortable margin (14% of the WHP band),
  reasonable proximity to identified data.
- **Scenarios B and C: LOW**, specifically because the controller settles
  very close to the WHP lower limit (down to ~3–5% margin) — which is the
  *expected and correct* behavior of a constrained optimizer maximizing
  production against a binding constraint, not a defect. The indicator is
  deliberately conservative here: operating right at the edge of the
  envelope is safe (the soft barrier and the `safety_margin` buffer both
  still hold), but it leaves little room for model error, so it's flagged
  for operator review rather than silently auto-approved. This is a
  design choice, not a bug: **the controller can safely operate at the
  edge of the constraint envelope by design, but the confidence indicator
  exists specifically to flag that fact rather than hide it behind a
  "DEPLOY" label that looks identical to a comfortable-margin case.**

This is reflected in the operator dashboard (`operator_dashboard.png`):
Scenarios B/C show a "Confidence: LOW" / recommendation "INVESTIGATE" even
though their constraint-violation count is zero — exactly the distinction
between "nothing went wrong" and "nothing went wrong, but here's how much
margin there was."

---

## 6. Operational Workflow — Measurement to Monitoring

How the existing code components map onto a real industrial operator
workflow (no new component is introduced here — this section names what
each existing piece of code already does in workflow terms):

```
MEASUREMENT          run_scenarios.py's / run_full_evaluation.py's per-step
                      state = {"Q":..., "WHP":..., "FLP":..., "BHP":...}
                      -- read fresh every control interval, never trusted
                      from a prior step (see Failure Analysis, noise row)
        |
        v
VERIFICATION          control/verification.py -- run once per identification
(pre-flight, not      campaign (or re-run whenever new step-test data is
 per control step)     collected), gates whether the model is trusted at all
        |
        v
PREDICTION /          control/model.py's GainScheduledModel.predict_horizon
OPTIMIZATION          + control/mpc.py's MPCController.step -- evaluates
                      every candidate move's predicted trajectory
        |
        v
CONFIDENCE            control/confidence.py -- model + controller confidence,
                      computed from the same predicted trajectory and the
                      verification results, with plain-English reasons
        |
        v
RECOMMENDATION        the chosen next choke position + DEPLOY/INVESTIGATE,
                      shown on the operator dashboard
        |
        v
EXECUTION             next_choke is written to the actual choke actuator
                      (in the submitted scope: passed to simulator.step();
                      in a real deployment, this is the point where an
                      operator or an automated setpoint write occurs)
        |
        v
MONITORING            industrial_kpis.py's per-run stats (safety margin,
                      control effort, computation time) plus the post-hoc
                      check_hard_constraints() in run_scenarios.py --
                      confirms what actually happened against the REALIZED
                      plant measurements, independent of what was predicted
        |
        `-----------> feeds back into MEASUREMENT next control interval
```

The loop closes every control interval (1 hr, per the problem statement).
Verification sits outside that loop — it's re-run when new identification
data is collected, not every control step, matching real APC practice
(re-identify occasionally, control continuously).

---

## 7. Expanded Industrial KPIs

`code/control/industrial_kpis.py`, wired into `run_full_evaluation.py`.
None of these change what the controller does — they measure it.

| KPI | What it captures | Why it matters industrially |
|---|---|---|
| **Computation time** (mean / max / p95 ms per `ctrl.step()` call) | Wall-clock cost of one control decision | Confirms the brute-force search (§1.3) fits inside the 1-hour control interval with enormous margin — stated as a number, not an assumption. |
| **Control effort** (sum of \|Δu\|, sum of Δu²) | Total and "smoothness" of actuator commands issued | Directly related to actuator wear; also the same quantity `w_move` penalizes (§2.3), so this KPI is a direct check that the weight is doing what it's meant to. |
| **Actuator movement** (total %, average %/step) | How hard the choke is being worked | Same data as control effort, reported in operator-readable units (% choke travel) rather than a cost-function unit. |
| **Safety margin** (min and mean fractional distance to nearest constraint, % of steps below 10% margin) | How close to the edge of the envelope the *realized* (not predicted) operation actually got | This is the quantity the confidence indicator (§5) is built on, and the one that turns "zero violations" from a pass/fail statement into a graded one. |
| **Constraint margin** | Same as above, as a per-step series (`industrial_kpis.constraint_margin_series`) | Available for plotting a margin-vs-time trend line alongside the existing scenario plots, if a future iteration wants one. |
| **Optimization search size** (candidates/step, total trajectories evaluated, total model evaluations) | Makes the brute-force search space explicit rather than implicit | Directly answers "how exhaustive is this search," a natural question for a QP/optimization-library alternative (§1.3) to be compared against. |

Current results (see `code/outputs/industrial_kpi_table.png`): zero
constraint violations on all three scenarios, sub-millisecond computation
time per step (against a 1-hour budget), and safety margins consistent
with the confidence discussion in §5.

---

## 8. Scalability — Beyond a Single Well

The architecture does not need to change to extend beyond a single
naturally-flowing well; this section explains why, without proposing any
new algorithm.

- **Per-well independence.** The problem statement's own assumptions (no
  facility network interactions, no shared gas-lift/ESP resources) mean
  each well's identification, model, and controller are already fully
  decoupled from every other well's. A fleet extension is an
  *orchestration* concern (loop over N wells, one `MPCController` +
  `GainScheduledModel` instance per well), not a control-algorithm
  concern.
- **Identical interface, replicated.** `control/identification.py`,
  `control/model.py`, and `control/mpc.py` all interact with a plant only
  through `simulator.step(u)` / `simulator.reset()` (§1's simulator
  contract, verified in §3). A fleet controller calls that same interface
  once per well per control interval — the code doesn't know or care
  whether it's the only well being controlled or one of a thousand.
- **Compute headroom.** §7's computation-time KPI shows each well's
  control decision costs a small fraction of a millisecond against a
  1-hour interval — even a large fleet run sequentially on one process
  would use a negligible fraction of the available control interval;
  trivially parallelizable across wells if it ever didn't.
- **Verification scales the same way.** §3's verification stage is
  per-well (each well gets its own identification campaign and its own
  verification report) — a fleet deployment would surface exactly which
  wells' models are trustworthy and which need re-identification, rather
  than one fleet-wide pass/fail.
- **What would need to change (explicitly out of scope here, not
  claimed as solved):** any well where facility-network interaction
  *does* matter (shared separator/manifold pressure affecting multiple
  wells' FLP simultaneously) would break the per-well independence
  assumption above — that's a genuinely different, harder problem
  (coordinated/networked MPC), and this document does not claim the
  current architecture solves it. It's named here specifically so it
  isn't silently implied.

---

## 9. AI/ML Enhancement Layer (new, this round, additive & optional)

### 9.1 Why add this, and why keep it separate from the controller

The core controller (§§1–8) is deliberately simple and explainable — a
brute-force search over a gain-scheduled first-order model, verified once
against offline step-test data. That is the right choice for the *submitted,
safety-critical* control path: every candidate's cost is auditable, every
constraint check is a direct comparison, and confidence.py's rule-based
labels are hand-computable. None of that changes here.

What a static, offline-identified model *cannot* do on its own is track a
plant that changes after commissioning — reservoir pressure depletes,
choke/valve characteristics wear, sensors drift or fail. A real deployment
needs some answer to "what happens months into operation, when the
identified gain table no longer matches the well." `ai/` is that answer,
built as a layer the core controller does not need and is not aware of:

- `ai/online_identification.py` — `RecursiveGainAdapter`: an LMS-style
  recursive update that nudges the steady-state gain table (not the time
  constants — those are not reliably identifiable from single noisy
  closed-loop samples) toward what closed-loop data shows, **bounded** to
  ±15% cumulative drift from the verified offline values and **rate-limited**
  per step, so it can track real drift without being able to silently
  invalidate the verified model.
- `ai/anomaly_detection.py` — `AnomalyDetector`: EWMA residual tracking +
  z-score per output, combined into a bounded `fault_likelihood` that
  requires both magnitude and persistence (not a single noisy sample) to
  approach certainty. Rule-based and hand-auditable, in the same spirit as
  `confidence.py`, not a learned classifier.
- `ai/forecasting.py` — `HoltForecaster`: a Holt's-linear-trend look-ahead
  on measured Q. **Advisory only** — nothing in `control/mpc.py` reads its
  output, so it cannot influence a control decision, by construction.
- `ai/adaptive_tuning.py` — `compute_adaptive_margin()`: scales the
  controller's `safety_margin` **up** (never down) when model confidence is
  lower or a fault is suspected — the same judgement call a human operator
  would apply, made explicit and auditable rather than left implicit.
- `ai/ai_pipeline.py` — `AIEnhancedMPC`: the orchestrator. Every AI
  computation for a step is wrapped in `try/except`; on **any** exception it
  falls back to a plain, unmodified `MPCController` call on the **original**
  verified model for that step, and the fallback is counted and logged. The
  original `MPCController` and `GainScheduledModel` classes are never
  mutated — the wrapper only ever builds a fresh, disposable
  `MPCController` around an adapted *copy* of the model.

See `plots/ai_architecture.png` for the block diagram.

### 9.2 Honest, measured results

All numbers below come from actually running `code/run_ai_evaluation.py`
against the same identified model, limits, and MPC configuration used
throughout §§1–8, using a purpose-built test plant
(`demo/drifting_simulator.py`) that adds reservoir depletion and injectable
sensor faults on top of the same physical structure as the submitted mock
simulator. Full detail: `plots/ai_evaluation_summary.json`.

**Drift tracking** (250-step run, reservoir pressure declining ~1.2 psi/hr,
target step from 78→92 bbl/hr at step 40 — see `plots/ai_drift_comparison.png`):

| Controller | Constraint violations | Notes |
|---|---|---|
| Static MPC (original model, never updated) | 8 | Model increasingly mismatched to the drifting plant |
| AI-enhanced MPC (`AIEnhancedMPC`) | 0 | Recursive adapter tracked up to 15.0% gain-table drift (hit its own configured cap — see §9.3) |

AI-layer fallbacks triggered: 0 / 250 steps (fail-safe path exercised
separately, see §9.4). Mean AI-layer overhead: 4.28 ms/step, max 7.23
ms/step — negligible against the project's 1-hour control interval.

**Forecast accuracy** (Holt forecaster, 1-step-ahead, same 250-step run,
n=249 comparable points): RMSE = 0.478 bbl/hr, MAPE = 0.535%. This is
advisory information only and does not feed back into the controller.

**Anomaly detection** (WHP sensor frozen at step 50, two separate 100-step
runs — see `plots/ai_anomaly_detection.png`):

| Scenario | Result |
|---|---|
| Fault injected shortly after a target change (plant transient) | Detected 3 steps after injection |
| Same fault injected with no further target change (plant at steady state) | **Not detected** within the 100-step window |

### 9.3 Disclosed limitations (not hidden)

- **Gain drift cap is a real ceiling, not just a safety margin.** In the
  250-step drift run the adapter's tracked correction reached exactly its
  configured `max_drift_frac` (15%) and stayed there — i.e. the *true*
  plant drift over that run may have exceeded what the adapter is allowed
  to track. This is a deliberate, disclosed trade-off (bounded to protect
  against runaway adaptation) rather than an oversight; a longer-drift
  deployment would need either a larger cap (with correspondingly more
  offline re-verification) or periodic re-identification campaigns, not a
  removal of the bound.
- **Anomaly detection needs a transient to reliably expose a frozen
  sensor.** A stuck/frozen reading that happens to be close to the plant's
  settled value at the time of the fault produces a small residual at
  steady state, so the residual-based detector can miss it until the next
  target change or disturbance exposes the mismatch. This was measured
  directly (§9.2, steady-state case) rather than assumed. A production
  deployment would want a complementary check that doesn't depend on a
  transient (e.g. a hard "reading hasn't changed at all in N hours" plausibility
  check on raw sensor variance) alongside this residual-based detector, not
  in place of it.
- **The EWMA baseline itself had to be protected from adapting to a
  sustained fault.** An earlier version of `AnomalyDetector` updated its
  EWMA mean/variance at full rate on every sample, including anomalous
  ones — this let a *sustained* fault (like a frozen sensor) get absorbed
  into the detector's own "new normal" within a few steps and stop being
  flagged, even during a transient. The fix (down-weighting the baseline
  update on flagged-anomalous samples) is what the §9.2 transient-detection
  number above reflects; it's noted here because it's a real failure mode
  that was found and fixed during evaluation, not a hypothetical one.
- **Adaptive margin and fault-likelihood scores are both rule-based, not
  learned**, by design (§9.1) — they will not discover a fault pattern
  outside what the residual/z-score/persistence rules can express. This
  keeps the layer auditable but means it is not a substitute for a fuller
  ML-based condition-monitoring system if that is ever required.

### 9.4 Fail-safe behavior

`AIEnhancedMPC.step()` wraps its entire AI-enhanced decision path in a
single `try/except`. Injecting a forced exception into each of the four AI
components in turn confirms the fallback path is reached and produces a
choke decision identical to calling the plain `MPCController` directly on
the original model for that step (the `n_fallbacks` counter increments
accordingly). This was exercised manually during development, since it is
a rare-by-construction path that a normal evaluation run does not trigger
(0/250 fallbacks in §9.2's drift run, by design — the AI layer worked as
intended for that run).

### 9.5 Configuration / how to run

`code/run_ai_evaluation.py` (run from `code/`) regenerates all numbers and
plots in this section. Each AI component can be disabled independently via
`AIEnhancedMPC(..., enable_identification=, enable_anomaly=, enable_forecast=,
enable_adaptive_margin=)` for isolation testing.

---

## References

Methods used in §9 are standard, named techniques, cited here rather than
presented as novel:

- Recursive/online parameter adaptation for gain-scheduled models: Åström,
  K. J. & Wittenmark, B., *Adaptive Control*, 2nd ed., Addison-Wesley, 1995.
- Gain scheduling / successive linearization: Rugh, W. J. & Shamma, J. S.,
  "Research on gain scheduling," *Automatica*, 36(10), 2000.
- EWMA / Shewhart-style statistical process control for residual-based
  anomaly detection: Montgomery, D. C., *Introduction to Statistical
  Quality Control*, 7th ed., Wiley, 2012.
- Holt's linear trend (double exponential smoothing): Holt, C. C.,
  "Forecasting seasonals and trends by exponentially weighted moving
  averages," ONR Research Memorandum 52, 1957 (reprinted, *International
  Journal of Forecasting*, 20(1), 2004).
- Model predictive control fundamentals underlying §§1–8 (unchanged from
  the original submission): Camacho, E. F. & Bordons, C., *Model
  Predictive Control*, 2nd ed., Springer, 2007.

---

## Summary of new files (all additive, nothing existing modified)

```
code/control/verification.py     - §3
code/control/confidence.py       - §5
code/control/industrial_kpis.py  - §7
code/control/baseline_pid.py     - comparative evidence (prior round)
code/control/evaluate.py         - basic KPI helpers (prior round)
code/run_verification.py         - runs §3, saves outputs/verification_report.txt
code/run_full_evaluation.py      - runs §5/§7, saves the enhanced operator
                                    dashboard + industrial KPI table
code/run_comparison.py           - MPC vs PID baseline evidence (prior round)
ENGINEERING_REVIEW.md            - this document

code/ai/online_identification.py - §9, RecursiveGainAdapter
code/ai/anomaly_detection.py     - §9, AnomalyDetector
code/ai/forecasting.py           - §9, HoltForecaster (advisory only)
code/ai/adaptive_tuning.py       - §9, compute_adaptive_margin()
code/ai/ai_pipeline.py           - §9, AIEnhancedMPC orchestrator + fail-safe
code/demo/drifting_simulator.py  - §9, test-only plant (drift + fault injection)
code/run_ai_evaluation.py        - runs §9, saves ai_drift_comparison.png,
                                    ai_anomaly_detection.png, ai_evaluation_summary.json
code/make_architecture_diagram.py- generates plots/ai_architecture.png
```
