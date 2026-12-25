#!/usr/bin/env python3
"""Fig. 1 - lead-time concept schematic (data-independent).
Usage: python src/figs.py <OUT_DIR> <FIG_DIR>   e.g.  python src/figs.py out out/figs
"""
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

FIG = sys.argv[2] if len(sys.argv) > 2 else "out/figs"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "figure.dpi": 300, "savefig.dpi": 300,
})

fig, ax = plt.subplots(figsize=(3.4, 1.65))
ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
ax.annotate("", xy=(10, 0.5), xytext=(0, 0.5), arrowprops=dict(arrowstyle="->", lw=0.8))
ax.text(9.9, 0.15, "time", ha="right", fontsize=7)
ax.add_patch(Rectangle((6.5, 0.5), 2.3, 0.9, color="#D55E00", alpha=0.18))
ax.text(7.65, 1.0, "labelled\nfault region", ha="center", va="center", fontsize=6.5, color="#D55E00")
ax.plot([6.5, 6.5], [0.35, 2.0], color="#D55E00", lw=0.8)
ax.text(6.5, 2.2, "onset $t_0$", ha="center", fontsize=6.5, color="#D55E00")
ax.plot([3.8, 3.8], [0.35, 2.3], color="#0072B2", lw=0.8, ls="--")
ax.plot(3.8, 2.3, marker="v", color="#0072B2", ms=5)
ax.text(3.6, 2.55, "first alarm, time $a$", ha="center", fontsize=6.5, color="#0072B2")
ax.add_patch(FancyArrowPatch((3.8, 0.95), (6.5, 0.95), arrowstyle="<->", mutation_scale=7, lw=0.8, color="k"))
ax.text(5.15, 1.12, "lead time $\\ell=t_0-a$", ha="center", fontsize=6.5)
ax.plot([2.3, 6.5], [0.5, 0.5], color="#0072B2", lw=2.2, solid_capstyle="butt")
ax.text(2.1, 0.0, "$t_0-W$", ha="center", fontsize=6)
ax.text(4.4, 0.62, "early-warning window $W$", ha="center", fontsize=6, color="#0072B2")
fig.tight_layout(pad=0.2)
fig.savefig(f"{FIG}/fig_concept.pdf", bbox_inches="tight")
plt.close(fig)
print("wrote", f"{FIG}/fig_concept.pdf")
