"""Threshold of a star with c leaves and symmetric couplings, as a function of c and N.

lambda^2 = sum_j a_j^2 with a_j Gaussian of zero mean and standard deviation sigma/sqrt(2) is a Gamma
variable of shape c/2 and scale sigma^2, so that P(lambda > 1) = Q(c/2, 1/sigma^2) (regularized upper
incomplete gamma function). The threshold solves N Q(c/2, 1/sigma_c^2) = 1. In the variable
g = 2 log N / c, Cramer's theorem gives (c/2)(r - 1 - log r) = log N with r = 2/(c sigma_c^2), so that
sigma_c sqrt(log N) = sqrt(g / r(g)).
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.special import gammaincc
from scipy.optimize import brentq

OUT = "/run/media/david/Data/Research/Ecology/Notes/RMT asymptotics RRG/Figures/star_c_crossover"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2 = "#1a1a1a", "#6b6b6b"


def sigma_c(N, c):
    f = lambda ls: np.log(N) + np.log(gammaincc(c / 2, np.exp(-ls)) + 1e-300)
    return np.exp(0.5 * brentq(f, -80, 10))


def cramer(g):
    r = brentq(lambda r: r - 1 - np.log(r) - g, 1 + 1e-14, 1e8)
    return np.sqrt(g / r)


def main():
    mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    fig, ax = plt.subplots(figsize=(6.0, 4.3))

    for col, c in zip(COLORS, (3, 10, 30, 100, 300)):
        N = np.logspace(np.log10(max(1e2, 2 * c)), 15, 40)
        g = 2 * np.log(N) / c
        y = [sigma_c(n, c) * np.sqrt(np.log(n)) for n in N]
        ax.plot(g, y, "o-", color=col, ms=3, lw=1.2, label=rf"$c={c}$, $10^{{2}}\leq N\leq10^{{15}}$"
                if c < 100 else rf"$c={c}$, ${2*c}\leq N\leq10^{{15}}$")
    N = np.logspace(2, 8, 25)
    g = 2 * np.log(N) / (N - 1)
    y = [sigma_c(n, n - 1) * np.sqrt(np.log(n)) for n in N]
    ax.plot(g, y, "s-", color=INK, ms=3.5, mfc="white", lw=1.2, label=r"$c=N-1$, $10^2\leq N\leq10^8$")

    gg = np.logspace(-7, 2.3, 300)
    ax.plot(gg, [cramer(x) for x in gg], color=INK2, lw=1, ls="--")
    ax.plot(gg, np.sqrt(gg), color=INK2, lw=0.8, ls=":")
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    ax.text(3e-6, 0.0055, r"$\sqrt{g}$", color=INK2, fontsize=9)
    ax.text(3e-3, 1.12, r"$\sigma_c\sqrt{\log N}=1$", color=INK2, fontsize=9)
    ax.text(12, 0.62, "Cramér", color=INK2, fontsize=9)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-7, 2e2)
    ax.set_ylim(2e-3, 1.6)
    ax.set_xlabel(r"$g=2\log N/c$")
    ax.set_ylabel(r"$\sigma_c\sqrt{\log N}$")
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT + ".pdf")
    fig.savefig("/tmp/claude-1000/s/954527091423/scratchpad/star_c_crossover.png", dpi=150)


if __name__ == "__main__":
    main()
