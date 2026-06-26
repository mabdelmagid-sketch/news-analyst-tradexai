"""Plot AOPC deletion and insertion curves for all 5 XAI methods."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

ROOT    = Path(__file__).parent
CSV     = ROOT / "Reports" / "XAI_AOPC.csv"
OUT     = ROOT / "Reports" / "XAI_AOPC_Curves.png"

METHODS = ["attention", "grad_input", "integ_grad", "gradcam", "rollout"]
LABELS  = {"attention": "Attention", "grad_input": "Grad×Input",
           "integ_grad": "Integ Grads", "gradcam": "GradCAM", "rollout": "Rollout"}
COLORS  = {"attention": "#4C72B0", "grad_input": "#DD8452",
           "integ_grad": "#55A868", "gradcam": "#C44E52", "rollout": "#8172B3"}
MARKERS = {"attention": "o", "grad_input": "s", "integ_grad": "^",
           "gradcam": "D", "rollout": "P"}

df = pd.read_csv(CSV)
k_vals = [1, 2, 3, 4, 5]

# ── compute per-method mean curves ──────────────────────────────────────────
del_curves, ins_curves, aopc_del, aopc_ins = {}, {}, {}, {}
for m in METHODS:
    del_curves[m] = [df[f"{m}_del_k{k}"].mean() for k in k_vals]
    ins_curves[m] = [df[f"{m}_ins_k{k}"].mean() for k in k_vals]
    aopc_del[m]   = df[f"{m}_aopc_del"].mean()
    aopc_ins[m]   = df[f"{m}_aopc_ins"].mean()

# ── figure ───────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("AOPC — Area Over the Perturbation Curve\n(93 test articles, FinBERT fine-tuned)",
             fontsize=13, fontweight="bold", y=1.01)

# ── subplot 1: deletion curve ────────────────────────────────────────────────
ax = axes[0]
for m in METHODS:
    ax.plot(k_vals, del_curves[m], color=COLORS[m], marker=MARKERS[m],
            linewidth=2, markersize=7, label=f"{LABELS[m]} (AOPC={aopc_del[m]:.4f})")
ax.set_title("Deletion Curve\n(Higher = more necessary)", fontweight="bold")
ax.set_xlabel("Rank k (sentences removed)")
ax.set_ylabel("Avg confidence drop (P_full − P_removed)")
ax.set_xticks(k_vals)
ax.set_ylim(0.055, 0.105)
ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
ax.legend(fontsize=8, loc="upper right")
ax.grid(True, alpha=0.3)

# ── subplot 2: insertion curve ───────────────────────────────────────────────
ax = axes[1]
for m in METHODS:
    ax.plot(k_vals, ins_curves[m], color=COLORS[m], marker=MARKERS[m],
            linewidth=2, markersize=7, label=f"{LABELS[m]} (AOPC={aopc_ins[m]:.4f})")
ax.set_title("Insertion Curve\n(Lower = more sufficient)", fontweight="bold")
ax.set_xlabel("Rank k (sentences included)")
ax.set_ylabel("Avg sufficiency gap |P_full − P_only|")
ax.set_xticks(k_vals)
ax.set_ylim(0.055, 0.105)
ax.legend(fontsize=8, loc="upper left")
ax.grid(True, alpha=0.3)

# ── subplot 3: AOPC summary bar chart ────────────────────────────────────────
ax = axes[2]
x      = np.arange(len(METHODS))
width  = 0.35
bars1  = ax.bar(x - width/2, [aopc_del[m] for m in METHODS], width,
                color=[COLORS[m] for m in METHODS], alpha=0.85, label="AOPC Deletion ↑")
bars2  = ax.bar(x + width/2, [aopc_ins[m] for m in METHODS], width,
                color=[COLORS[m] for m in METHODS], alpha=0.45, hatch="//", label="AOPC Insertion ↓")

# annotate bars
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0003,
            f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=7)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0003,
            f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=7)

ax.set_title("AOPC Summary\n(Deletion ↑  |  Insertion ↓)", fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([LABELS[m] for m in METHODS], rotation=15, ha="right", fontsize=9)
ax.set_ylabel("AOPC Score")
ax.set_ylim(0.065, 0.100)
ax.legend(fontsize=9)
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"Saved -> {OUT}")
