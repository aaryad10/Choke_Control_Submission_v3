"""
run_verification.py
====================
Runs the VERIFICATION stage: Identification -> Verification -> Validation.

This is deliberately a separate script/stage from run_scenarios.py
(validation) and run_comparison.py (comparative evidence) -- it only
asks "are the assumptions this model rests on actually true of the
identification data," not "does the closed loop perform."

Run from the code/ directory: python run_verification.py
"""

from demo.mock_simulator import WellSimulator
from control.identification import run_step_test, identify_from_holds
from control import verification

OUT_DIR = "outputs"


def main():
    sim_id = WellSimulator(seed=7)
    sim_id.reset(20)
    levels = [10, 25, 40, 55, 70, 85, 100]
    holds = run_step_test(sim_id, levels)
    us, gain_table, tau_table = identify_from_holds(holds)

    # separate simulator instance, purely to check the interface contract
    sim_contract = WellSimulator(seed=999)

    checks = verification.run_all_checks(holds, us, gain_table, tau_table, simulator=sim_contract)
    report = verification.format_report(checks)
    print(report)

    import os
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/verification_report.txt", "w") as f:
        f.write(report)
    print(f"\nSaved: {OUT_DIR}/verification_report.txt")
    return checks


if __name__ == "__main__":
    main()
