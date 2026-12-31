"""Extrapolation of the IBMF thresholds (thresholds_vs_N_fit) to larger N, with the finite-size form of
Eq. (sigmacT) of the notes:
    I / sigma_c^2 = log N + beta log log N + C,
with I fixed at its asymptotic value [(1 + mu)^2 for unbounded growth, I_node(-mu) for multiple fixed
points] and (beta, C) fitted by weighted least squares to the points with N >= N_min. The prediction
is the fit with N_min = 2^13; the band is the envelope of the fits with N_min = 2^11, 2^13, 2^15, 2^17
plus one standard deviation of the parameters of each fit.
Figure: same layout as thresholds_vs_N_figure, measured points (filled) and predicted points at
N = 2^25, 2^27, 2^29, 2^31 (open).
Usage: python thresholds_extrapolation.py [fig_path]
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "IBMF"))
import thresholds_vs_N_fit as F  # noqa: E402
import thresholds_vs_N_figure as G  # noqa: E402

OUTDIR = "/run/media/david/Data/Research/Ecology/Notes/RMT asymptotics RRG/Figures_extrapolation"
FIG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUTDIR, "thresholds_extrapolation.pdf")
NEW = 2.0 ** np.array([25, 27, 29, 31])
NMINS = (2 ** 11, 2 ** 13, 2 ** 15, 2 ** 17)
NMIN_MAIN = 2 ** 13


def fit(N, sc, err, I, nmin):
    m = N >= nmin
    L, LL = np.log(N[m]), np.log(np.log(N[m]))
    y = I / sc[m] ** 2 - L
    ey = 2 * I * err[m] / sc[m] ** 3
    ey = np.sqrt(ey ** 2 + (0.002 * I / sc[m] ** 2) ** 2)    # floor: 0.1 percent of sigma_c
    A = np.vstack([LL, np.ones_like(LL)]).T
    W = 1 / ey
    p, *_ = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)
    cov = np.linalg.inv((A * W[:, None]).T @ (A * W[:, None]))
    chi2 = np.sum(((A @ p - y) / ey) ** 2) / max(m.sum() - 2, 1)
    return p, cov * max(chi2, 1.0)


def predict(p, cov, N, I, nsamp=0, rng=None):
    L, LL = np.log(N), np.log(np.log(N))
    den = L + p[0] * LL + p[1]
    s = np.sqrt(I / den)
    if nsamp:
        P = rng.multivariate_normal(p, cov, nsamp)
        S = np.sqrt(I / (L[None, :] + P[:, :1] * LL[None, :] + P[:, 1:]))
        return s, S.std(axis=0)
    return s


def analyse(kind, mu, d):
    r = F.thresholds(mu, kind, d=d)
    N, sc, err = r[:, 0], r[:, 1], r[:, 2]
    I = (G.I_UG if kind == "UG" else G.I_NODE)[mu]
    rng = np.random.default_rng(1)
    Ngrid = np.exp(np.linspace(np.log(100), np.log(2.0 ** 31), 200))
    preds, lo, hi = {}, np.full(len(Ngrid), np.inf), np.full(len(Ngrid), -np.inf)
    plo, phi = np.full(len(NEW), np.inf), np.full(len(NEW), -np.inf)
    for nmin in NMINS:
        p, cov = fit(N, sc, err, I, nmin)
        s, ds = predict(p, cov, Ngrid, I, 400, rng)
        lo, hi = np.minimum(lo, s - ds), np.maximum(hi, s + ds)
        sn, dsn = predict(p, cov, NEW, I, 400, rng)
        plo, phi = np.minimum(plo, sn - dsn), np.maximum(phi, sn + dsn)
        preds[nmin] = (p, cov)
    p, cov = preds[NMIN_MAIN]
    return dict(N=N, sc=sc, err=err, I=I, p=p, Ngrid=Ngrid, curve=predict(p, cov, Ngrid, I), lo=lo, hi=hi,
                new=predict(p, cov, NEW, I), new_lo=plo, new_hi=phi)


def N_for_excess(p, I, frac):
    """N at which sigma_c sqrt(log N) = (1 + frac) sqrt(I) on the fitted curve (log10 N)."""
    from scipy.optimize import brentq
    f = lambda x: np.sqrt(I / (x + p[0] * np.log(x) + p[1])) * np.sqrt(x) - (1 + frac) * np.sqrt(I)
    try:
        return brentq(f, np.log(1e3), 1e6) / np.log(10)
    except ValueError:
        return np.nan


def main():
    G.style()
    d = F.load()
    os.makedirs(OUTDIR, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.6))
    for col, kind in enumerate(("UG", "MFP")):
        ax, axN = axes[0, col], axes[1, col]
        print(f"\n{kind}: mu, beta, C, sigma_c sqrt(log N) measured at 2^23 and predicted at 2^25 ... 2^31 "
              f"[band], excess over sqrt(I) (percent), log10 N for 10% and 5% excess")
        for mu in G.MUS:
            c = G.COL[mu]
            a = analyse(kind, mu, d)
            X, L = 1 / np.sqrt(np.log(a["N"])), np.sqrt(np.log(a["N"]))
            Xg, Lg = 1 / np.sqrt(np.log(a["Ngrid"])), np.sqrt(np.log(a["Ngrid"]))
            Xn, Ln = 1 / np.sqrt(np.log(NEW)), np.sqrt(np.log(NEW))
            sI = np.sqrt(a["I"])
            ax.plot([0, 0.5], [0, 0.5 * sI], "--", color=c, lw=1)
            axN.axhline(sI, ls="--", color=c, lw=1)
            ax.errorbar(X, a["sc"], yerr=a["err"], fmt="o", ms=4, color=c, label=rf"$\mu={mu:g}$")
            axN.errorbar(a["N"], a["sc"] * L, yerr=a["err"] * L, fmt="o", ms=4, color=c)
            ax.plot(Xg, a["curve"], "-", color=c, lw=0.8, alpha=0.7)
            axN.plot(a["Ngrid"], a["curve"] * Lg, "-", color=c, lw=0.8, alpha=0.7)
            axN.fill_between(a["Ngrid"], a["lo"] * Lg, a["hi"] * Lg, color=c, alpha=0.15, lw=0)
            ax.errorbar(Xn, a["new"], yerr=[a["new"] - a["new_lo"], a["new_hi"] - a["new"]], fmt="o", ms=5,
                        mfc="white", mec=c, ecolor=c, mew=1.2)
            axN.errorbar(NEW, a["new"] * Ln, yerr=[(a["new"] - a["new_lo"]) * Ln, (a["new_hi"] - a["new"]) * Ln],
                         fmt="o", ms=5, mfc="white", mec=c, ecolor=c, mew=1.2)
            h23 = a["sc"][a["N"] == 2 ** 23]
            ex = 100 * (a["new"] * Ln / sI - 1)
            n10, n5 = N_for_excess(a["p"], a["I"], 0.10), N_for_excess(a["p"], a["I"], 0.05)
            print(f"  mu={mu:4.2f} beta={a['p'][0]:+.2f} C={a['p'][1]:+.2f}  2^23: "
                  f"{(h23[0] * np.sqrt(np.log(2 ** 23)) if len(h23) else np.nan):.3f} ("
                  f"{(100 * (h23[0] * np.sqrt(np.log(2 ** 23)) / sI - 1) if len(h23) else np.nan):.1f}%)  pred: "
                  + "  ".join(f"{v * l:.3f}[{lo_ * l:.3f},{hi_ * l:.3f}] ({e:.1f}%)" for v, lo_, hi_, l, e in
                              zip(a["new"], a["new_lo"], a["new_hi"], Ln, ex))
                  + f"   log10N(10%)={n10:.1f} log10N(5%)={n5:.1f}")
        ttl = "unbounded growth" if kind == "UG" else "multiple fixed points"
        ax.set_title(("(a) " if kind == "UG" else "(b) ") + ttl, fontsize=11)
        axN.set_title(("(c) " if kind == "UG" else "(d) ") + ttl, fontsize=11)
        ax.set_xlim(0, 0.5)
        ax.set_ylim(0, 0.68)
        ax.set_xlabel(r"$1/\sqrt{\log N}$")
        ax.set_ylabel(r"$\sigma_c$")
        G.top_axis(ax)
        top = ax.secondary_xaxis("top", functions=(lambda u: u, lambda u: u))
        top.set_xticks([])
        axN.set_xscale("log")
        axN.set_xlim(80, 5e9)
        axN.set_ylim((0.95, 1.6) if kind == "UG" else (0.38, 1.3))
        axN.set_xlabel(r"$N$")
        axN.set_ylabel(r"$\sigma_c\sqrt{\log N}$")
        for x in NEW:
            axN.axvline(x, color="0.85", lw=0.6, zorder=0)
        ax.legend(loc="lower right" if kind == "UG" else "upper left", fontsize=9, frameon=False)
        axN.legend(*ax.get_legend_handles_labels(), loc="upper right", fontsize=9, frameon=False, ncol=2)
    fig.text(0.5, 0.005, "Filled: measured. Open: predicted at $N=2^{25},2^{27},2^{29},2^{31}$ (vertical lines). "
             "Solid line and band: fit of $I/\\sigma_c^2=\\log N+\\beta\\log\\log N+C$ with $I$ fixed. "
             "Dashed: asymptotic value.", ha="center", fontsize=8, color="0.25")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(FIG)
    fig.savefig("/tmp/claude-1000/s/954527091423/scratchpad/thresholds_extrapolation.png", dpi=130)
    print("saved", FIG)


if __name__ == "__main__":
    main()
