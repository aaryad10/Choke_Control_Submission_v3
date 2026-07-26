"""
analyze_reference_dataset.py
=============================
Open-loop step-test analysis of Honeywell's provided reference dataset
(Autonomous_Choke_Control_Simulated_Dataset.csv).

This is separate from our own generated step tests (control/identification.py
run against demo/mock_simulator.py) -- it's the specific "study the process
behaviour by applying choke step changes" deliverable applied directly to
the sample data Honeywell gave us, so we understand the real gain/tau
behaviour it shows before assuming anything.

All numbers here are computed directly from the CSV with our own FOPDT
fit (control/identification.fit_fopdt) -- nothing here is hardcoded or
copied from anywhere else.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from control.identification import fit_fopdt, OUTPUTS

CSV_PATH = "data/Autonomous_Choke_Control_Simulated_Dataset.csv"
OUT_DIR = "outputs"


def load_and_segment():
    df = pd.read_csv(CSV_PATH)
    df.columns = [c.strip() for c in df.columns]
    # detect choke step boundaries
    change_idx = df.index[df["Choke_pct"].diff().fillna(0) != 0].tolist()
    bounds = [0] + change_idx + [len(df)]
    bounds = sorted(set(bounds))
    segments = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        seg = df.iloc[s:e].reset_index(drop=True)
        if len(seg) < 3:
            continue
        segments.append(seg)
    return df, segments


COL_MAP = {"Q": "OilRate_bbl_hr", "WHP": "WHP_psi", "FLP": "FLP_psi", "BHP": "BHP_psi"}


def analyze():
    df, segments = load_and_segment()
    print(f"Loaded {len(df)} rows, {len(segments)} step segments.")

    results = []
    for seg in segments:
        u = seg["Choke_pct"].iloc[0]
        t = (seg["Time_hr"] - seg["Time_hr"].iloc[0]).values.astype(float)
        row = {"choke_pct": u, "duration_hr": t[-1]}
        for k, col in COL_MAP.items():
            y = seg[col].values.astype(float)
            y0, yss, tau = fit_fopdt(t, y)
            row[f"{k}_y0"] = y0
            row[f"{k}_yss_fit"] = yss
            row[f"{k}_yss_endpoint"] = y[-1]
            row[f"{k}_tau_hr"] = tau
            # was the hold actually long enough to have settled?
            row[f"{k}_settled"] = t[-1] > 3 * abs(tau)
        results.append(row)

    res_df = pd.DataFrame(results)

    # apparent steady-state gain between consecutive holds (both by fitted
    # yss and by raw endpoint, so the two can be compared)
    gains = []
    for i in range(1, len(res_df)):
        du = res_df["choke_pct"].iloc[i] - res_df["choke_pct"].iloc[i - 1]
        row = {"from_u": res_df["choke_pct"].iloc[i - 1], "to_u": res_df["choke_pct"].iloc[i], "du": du}
        for k in OUTPUTS:
            dy_fit = res_df[f"{k}_yss_fit"].iloc[i] - res_df[f"{k}_yss_fit"].iloc[i - 1]
            dy_end = res_df[f"{k}_yss_endpoint"].iloc[i] - res_df[f"{k}_yss_endpoint"].iloc[i - 1]
            row[f"{k}_gain_fit"] = dy_fit / du
            row[f"{k}_gain_endpoint"] = dy_end / du
        gains.append(row)
    gain_df = pd.DataFrame(gains)

    print("\n--- Per-hold FOPDT fit summary ---")
    print(res_df[["choke_pct", "duration_hr", "Q_yss_fit", "Q_tau_hr", "Q_settled"]]
          .to_string(index=False))

    print("\n--- Apparent Q gain between consecutive holds (bbl/hr per % choke) ---")
    print(gain_df[["from_u", "to_u", "du", "Q_gain_fit", "Q_gain_endpoint"]]
          .to_string(index=False))

    # plot
    fig, axes = plt.subplots(5, 1, figsize=(9, 12), sharex=True)
    axes[0].plot(df["Time_hr"], df["Choke_pct"], color="tab:green")
    axes[0].set_ylabel("Choke (%)")
    axes[0].set_title("Reference Dataset - Open-Loop Step Test")

    for ax, (k, col) in zip(axes[1:], COL_MAP.items()):
        ax.plot(df["Time_hr"], df[col], color="tab:blue")
        ax.set_ylabel(col)
    axes[-1].set_xlabel("Time (hr)")
    for seg in segments:
        for ax in axes:
            ax.axvline(seg["Time_hr"].iloc[0], color="gray", ls=":", lw=0.7)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/reference_dataset_step_test.png", dpi=130)
    plt.close(fig)

    res_df.to_csv(f"{OUT_DIR}/reference_dataset_fit_summary.csv", index=False)
    gain_df.to_csv(f"{OUT_DIR}/reference_dataset_gain_summary.csv", index=False)

    return res_df, gain_df


if __name__ == "__main__":
    analyze()
