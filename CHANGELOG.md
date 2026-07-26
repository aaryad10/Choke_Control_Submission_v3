# Changes made for Round 2 refinement

Core engineering (identification.py, model.py, mpc.py, run_scenarios.py,
mock_simulator.py) is UNCHANGED — it was already sound: gain-scheduled
successive linearization, brute-force MPC with a soft-barrier cost, and
non-circular validation against an independently-seeded plant instance.

Additions (all new files, nothing existing was rewritten):

1. code/control/baseline_pid.py
   A simple PID controller on flow rate, same hard limits as the MPC,
   but no knowledge of the WHP/FLP/BHP safety envelope. Used only to
   quantify the value of the predictive/constraint-aware architecture.

2. code/control/evaluate.py
   KPI computation (settling time, overshoot %, constraint violation
   count, ramp compliance) from a scenario log.

3. code/run_comparison.py
   Runs MPC vs PID baseline on Scenarios A and B (same plant, same
   seeds, same targets), produces:
     - plots/comparison_A.png, comparison_B.png (MPC vs PID overlay,
       with the safe WHP band shaded)
     - plots/kpi_table.png (settling time / overshoot / violations for
       all 3 scenarios)
     - plots/operator_dashboard.png (Target met? / Safe? / Deploy or
       Investigate — one card per scenario)

   Result: MPC = 0 constraint violations on both A and B; PID baseline
   = 5 and 69 respectively, under identical conditions.

4. Choke_Control_Deck.pptx
   6-slide submission deck built from the actual results above:
     1. Title
     2. Problem & approach (Operator -> Recommendation -> Confidence ->
        Deploy -> Monitor framing, contrasted with a plain
        Plant -> Model -> Controller -> Result pipeline)
     3. Engineering approach (identification + control design choices,
        with rationale)
     4. Results (operator dashboard + KPI table, all 3 required
        scenarios)
     5. Quantified comparison vs the PID baseline
     6. Deployability / robustness / close

No template was attached to the problem statement we received (only the
reference CSV), so this deck is original design, not a filled-in
Honeywell template — check whether Round 2 provides one and swap the
layout in if so.

---

## Round 2: engineering credibility & industrial maturity pass

Architecture, controller, and identification approach are UNCHANGED per
explicit instruction. Every addition below is documentation, verification,
or measurement — no new algorithm, no added controller feature, no ML.

New files:

- `code/control/verification.py` + `code/run_verification.py` — explicit
  Verification stage (Identification → **Verification** → Validation).
  7 checks against the actual step-test data (settling, FOPDT fit
  quality, no dead time, range coverage, physical time constants, gain
  trend, simulator contract). Current result: 3 PASS, 4 WARN, 0 FAIL.
  Found a real, reportable limitation: FLP's transient span is only
  ~2-4x its own sensor noise floor at every tested point, so its fitted
  time constant is noise-dominated — flagged, not hidden.

- `code/control/confidence.py` — engineering-based (rule-based, NOT ML)
  Model Confidence and Controller Confidence indicators. Model confidence
  from proximity to identified data + FOPDT fit quality; controller
  confidence from predicted safety margin to the nearest constraint.
  Combined as the *minimum* of the two, each with plain-English reasons.

- `code/control/industrial_kpis.py` — computation time, control effort,
  actuator movement, safety margin (min/mean/% steps below 10%),
  optimization search size (candidates/trajectories/model evaluations).

- `code/run_full_evaluation.py` — ties the above together: runs all 3
  scenarios with per-step timing, computes confidence, produces the
  enhanced `operator_dashboard.png` (now shows Confidence + safety margin
  + control effort + compute time per scenario) and
  `industrial_kpi_table.png`.

- `ENGINEERING_REVIEW.md` — the consolidated document: Engineering
  Decisions (alternatives considered/rejected for every major choice),
  Engineering Tradeoffs (horizon, resolution, weights, safety margin),
  Failure Analysis (5 failure modes with expected behavior and residual
  risk), Verification stage writeup, Confidence indicator writeup,
  Operational Workflow (measurement → verification → prediction →
  confidence → recommendation → execution → monitoring, mapped to actual
  code), expanded KPI table, and Scalability (fleet extension without
  changing the core architecture, including what's explicitly NOT solved
  — networked/shared-facility wells).

Updated: `Choke_Control_Deck.pptx` slide 3 now states the verification
result inline; slide 4 now shows the enhanced dashboard (with Confidence)
and the industrial KPI table instead of the simpler original versions.
Still 6 slides; nothing else changed.

Notable honest finding surfaced by this pass: Scenarios B and C report
LOW confidence / INVESTIGATE despite zero constraint violations, because
the controller settles close to the WHP lower limit (~3-5% margin) — this
is the *correct* behavior of a constrained optimizer maximizing
production, not a defect, and is stated as such rather than smoothed over.

