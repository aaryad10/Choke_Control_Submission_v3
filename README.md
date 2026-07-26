# Autonomous Production Choke Controller — Single Naturally Flowing Oil Well

Honeywell Campus Connect — Round 2 — Aarya Deshpande (12311661)

## Start here

- **[Honeywell_AaryaDeshpande_12311661.pdf](./Honeywell_AaryaDeshpande_12311661.pdf)** — the presentation (6 slides): problem, approach, verification & validation results, comparison against a PID baseline, and deployability.
- **[ENGINEERING_REVIEW.md](./ENGINEERING_REVIEW.md)** — full technical decision log: every non-trivial design choice, the alternatives considered, and why each was rejected.
- **[Choke_Control_Technical_Report.pdf](./Choke_Control_Technical_Report.pdf)** — written report matching the required section structure (Process Understanding & Model, Control Strategy, Results).
- **[Choke_Control_Solution.ipynb](./Choke_Control_Solution.ipynb)** — full executed notebook: step-test analysis, identification, model, controller, and all three validation scenarios end-to-end.

## A note on scope

The **core control solution** — system identification, gain-scheduled dynamic model, and the MPC-style controller (`code/control/`) — is classical Advanced Process Control. It has **no dependency on AI/ML**; it works purely from step-test identification and constraint-aware optimization, exactly as described in the problem statement.

`code/ai/` is a separate, **optional, additive layer** (online model adaptation, anomaly detection, an advisory forecaster) that sits around the verified controller with a hard fail-safe back to it if any part errors. It is disabled by default and does not change how the core controller behaves. See `ENGINEERING_REVIEW.md` §9 and `AI_EVALUATION_RESULTS.md` for what it does and its measured limitations, including a disclosed weakness in the anomaly detector rather than only favorable results.

## Repository structure

```
code/
  control/       identification, gain-scheduled model, MPC controller (the core submission)
  demo/          development-only plant simulators (not part of the submitted control logic)
  ai/            optional additive AI enhancement layer (see note above)
  data/          Honeywell's reference dataset
Choke_Control_Deck.pdf / .pptx      presentation
Choke_Control_Technical_Report.pdf  written report
Choke_Control_Solution.ipynb        executed notebook
ENGINEERING_REVIEW.md               full engineering decision log
verification_report.txt             automated pre-validation assumption checks
```
