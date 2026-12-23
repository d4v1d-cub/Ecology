"""Figure: deformation of the integration line of Eq. (4) of the notes in the complex plane of
kappa = sigma^2 phi_hat. Real axis -> line kappa = tau - i z, closed by vertical segments at tau = +-T.
Usage: python RMT_star_contour.py [fig_path]
"""
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

FIG = sys.argv[1] if len(sys.argv) > 1 else \
    "/run/media/david/Data/Research/Ecology/Notes/RMT asymptotics RRG/Figures/star_contour.pdf"

mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                     "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True})
T, z = 2.4, 0.45
fig, ax = plt.subplots(figsize=(6.2, 4.6))
ax.axhspan(-1, 1, color="0.92", lw=0, label=r"strip of analyticity, $|{\rm Im}\,\kappa|<1$")
ax.axhline(0, color="0.6", lw=0.6)
ax.axvline(0, color="0.6", lw=0.6)
# branch cuts
ax.plot([0, 0], [1, 1.75], color="k", lw=2.2, ls=(0, (1, 1)), label="branch cuts")
ax.plot([0, 0], [-1, -1.75], color="k", lw=2.2, ls=(0, (1, 1)))
ax.plot([0], [1], "x", color="C3", ms=9, mew=2, label=r"singularities, $\kappa=\pm i$")
ax.plot([0], [-1], "x", color="C3", ms=9, mew=2)
# contour
def arrow(x0, y0, x1, y1, col):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, mutation_scale=16))
ax.plot([-T, T], [0, 0], color="C0", lw=2.2, label=r"real axis, $\kappa=\tau$")
ax.plot([T, -T], [-z, -z], color="C2", lw=2.2, label=r"shifted line, $\kappa=\tau-iz$")
ax.plot([T, T], [0, -z], color="C1", lw=2.2, label=r"vertical segments, ${\rm Re}\,\kappa=\pm T$")
ax.plot([-T, -T], [-z, 0], color="C1", lw=2.2)
arrow(-0.9, 0, -0.5, 0, "C0"); arrow(1.0, 0, 1.4, 0, "C0")
arrow(1.0, -z, 0.6, -z, "C2"); arrow(-0.9, -z, -1.3, -z, "C2")
arrow(T, -0.1, T, -0.3, "C1"); arrow(-T, -0.35, -T, -0.15, "C1")
ax.plot([0], [-z], "o", color="k", ms=6, label=r"saddle point, $z=z^*$")
ax.text(T + 0.08, 0.06, r"$T$", fontsize=11)
ax.text(-1.75, 0.08, r"$C_1$", fontsize=12, color="C0")
ax.text(T + 0.08, -z / 2 - 0.05, r"$C_2$", fontsize=12, color="C1")
ax.text(-1.75, -z - 0.22, r"$C_3$", fontsize=12, color="C2")
ax.text(-T - 0.38, -z / 2 - 0.05, r"$C_4$", fontsize=12, color="C1")
ax.text(-T - 0.32, 0.06, r"$-T$", fontsize=11)
ax.text(0.08, -z + 0.07, r"$-iz$", fontsize=11)
ax.text(0.1, 1.05, r"$i$", fontsize=11)
ax.text(0.1, -1.18, r"$-i$", fontsize=11)
ax.set_xlim(-3.2, 3.2)
ax.set_ylim(-1.8, 2.6)
ax.set_xlabel(r"${\rm Re}\,\kappa$")
ax.set_ylabel(r"${\rm Im}\,\kappa$")
ax.legend(loc="upper center", fontsize=9, frameon=True, framealpha=1, ncol=2, borderaxespad=0.3)
fig.tight_layout()
fig.savefig(FIG)
print("saved", FIG)
