"""
make_architecture_diagram.py
=============================
One-off script (not part of the control solution or the AI layer
itself) that renders plots/ai_architecture.png -- a block diagram of
how the AI layer wraps the unmodified MPC/model, for the engineering
review and technical report. Uses matplotlib only, no external
diagramming library, consistent with the rest of the project's plots.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(figsize=(11, 7.5))
ax.set_xlim(0, 11)
ax.set_ylim(0, 8)
ax.axis("off")


def box(x, y, w, h, text, fc, ec="#333", fontsize=9.5, fontweight="normal", ls="-"):
    r = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                                 linewidth=1.4, edgecolor=ec, facecolor=fc, linestyle=ls)
    ax.add_patch(r)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, wrap=True)


def arrow(x1, y1, x2, y2, color="#333", style="-|>", lw=1.4, ls="solid"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls))


# --- verified baseline (unmodified) ---------------------------------
box(0.4, 5.6, 3.0, 1.1, "control/model.py\nGainScheduledModel\n(verified, UNMODIFIED)",
    "#dbe7f7", fontweight="bold")
box(0.4, 3.9, 3.0, 1.1, "control/mpc.py\nMPCController\n(verified, UNMODIFIED)",
    "#dbe7f7", fontweight="bold")
box(0.4, 2.2, 3.0, 1.1, "control/confidence.py\n(verified, UNMODIFIED,\nreused as-is)", "#dbe7f7")

ax.text(1.9, 6.95, "SUBMITTED / VERIFIED SOLUTION", ha="center", fontsize=10.5,
        fontweight="bold", color="#1f3864")

# --- AI layer (additive) --------------------------------------------
box(4.2, 6.2, 3.0, 0.9, "ai/online_identification.py\nRecursiveGainAdapter\n(bounded, rate-limited)", "#e6f4ea")
box(4.2, 5.0, 3.0, 0.9, "ai/anomaly_detection.py\nAnomalyDetector\n(EWMA residual + z-score)", "#e6f4ea")
box(4.2, 3.8, 3.0, 0.9, "ai/forecasting.py\nHoltForecaster\n(advisory only, no feedback)", "#e6f4ea")
box(4.2, 2.6, 3.0, 0.9, "ai/adaptive_tuning.py\ncompute_adaptive_margin()\n(rule-based, capped, rate-limited)", "#e6f4ea")

ax.text(5.7, 7.35, "ADDITIVE AI LAYER (ai/)", ha="center", fontsize=10.5,
        fontweight="bold", color="#1a7a3c")

# --- orchestrator -----------------------------------------------------
box(7.9, 4.4, 2.7, 2.1, "ai/ai_pipeline.py\nAIEnhancedMPC\n\ntry: AI-enhanced step\nexcept: fail-safe fallback\nto unmodified MPCController\non the ORIGINAL model",
    "#fdeeda", ec="#b8860b", fontweight="bold")

box(7.9, 2.6, 2.7, 1.2, "Fail-safe fallback path\n(always available, always\nuses the verified,\nunmodified controller)",
    "#fbe4e4", ec="#a33")

box(4.4, 0.6, 6.2, 1.1,
    "demo/drifting_simulator.py  (test-only plant: reservoir\ndepletion + injectable sensor faults, for HONEST evaluation)",
    "#f0f0f0", ec="#666", fontsize=9)

# --- arrows ------------------------------------------------------------
arrow(3.4, 6.15, 4.2, 6.6)     # model -> adapter (reads, read-only)
arrow(3.4, 4.45, 4.2, 5.4)     # mpc -> anomaly (uses model prediction)
arrow(3.4, 2.75, 4.2, 3.0)     # confidence -> adaptive tuning

arrow(7.2, 6.65, 7.9, 5.9)
arrow(7.2, 5.45, 7.9, 5.6)
arrow(7.2, 4.25, 7.9, 5.2)
arrow(7.2, 3.05, 7.9, 4.9)

arrow(9.25, 4.4, 9.25, 3.8)   # pipeline -> fallback (on exception)
ax.text(9.6, 4.1, "on\nexception", fontsize=7.5, color="#a33", ha="left")

arrow(9.25, 2.6, 3.9, 4.4, color="#1f3864", ls="dashed")
ax.text(6.4, 3.55, "constructs a fresh MPCController\naround an ADAPTED COPY of the model\n(original model/controller untouched)",
        fontsize=7.3, color="#1f3864", ha="center")

ax.text(5.5, 7.85, "Hybrid AI + MPC Architecture", ha="center", fontsize=14, fontweight="bold")

fig.tight_layout()
fig.savefig("plots/ai_architecture.png", dpi=150, bbox_inches="tight")
print("Saved plots/ai_architecture.png")
