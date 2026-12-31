"""Unbounded-growth threshold of Lotka-Volterra on RRGs from the exact tail of the star eigenvalue.

Two versions of the star eigenvalue, with u_j = J_{0j}, v_j = J_{j0} ~ N(-mu, sigma^2):
  unrestricted:  lambda^2 = sum_j u_j v_j
  restricted:    lambda^2 = sum_j u_j v_j 1[u_j > 0, v_j > 0]   (eigenvector with nonnegative components)
The tail P(lambda > 1) is computed exactly (distribution of one leaf term from its CDF on a grid,
then c-fold discrete convolution). The threshold solves N P(lambda > 1) = A, with one constant A
fitted to the measured thresholds with N >= 4096 and mu >= -0.2, residuals weighted by (log2 N)^2.
Also: pair and double star (structures centred on an edge, see RMT_local_clusters.py), with N c/2 edges.

Usage: python RMT_restricted_star.py [data_dir] [fig_path]
"""
import sys
import os
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar
import matplotlib as mpl
import matplotlib.pyplot as plt
OUT_DIR = "/run/media/david/Data/Research/Ecology/Results/RMT_asymptotics_RRG"   # data written/read by this script

c = 3
DX, L = 2e-3, 4.0
XG = np.arange(-L, L + DX / 2, DX)                 # cell edges of the grid for one leaf term
UQ, WQ = np.polynomial.legendre.leggauss(400)

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "/run/media/david/Data/Research/Ecology/Langevin/Results"
FIG = sys.argv[2] if len(sys.argv) > 2 else \
    "/run/media/david/Data/Research/Ecology/Notes/RMT asymptotics RRG/Figures/RMT_restricted_star_sigma_vs_mu.pdf"
FIG_DOUBLE = FIG.replace("RMT_restricted_star_sigma_vs_mu", "RMT_double_star_sigma_vs_mu")
CACHE = os.path.join(OUT_DIR, "RMT_restricted_star_tails.npz")
N_LIST = [512, 1024, 2048, 4096, 8192, 16384, 32768]


def leaf_cdf(x, mu, s, restricted):
    """CDF of one leaf term X = u v (unrestricted) or X = u v 1[u>0, v>0] (restricted)."""
    a = 0.0 if restricted else -mu - 9 * s
    b = max(-mu + 9 * s, 9 * s)
    u = 0.5 * (b - a) * UQ + 0.5 * (b + a)
    w = 0.5 * (b - a) * WQ * norm.pdf(u, -mu, s)
    X, U = x[:, None], u[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = X / U
        if restricted:
            # u <= 0 or v <= 0 gives X = 0; for u > 0, X <= x  <=>  v <= x/u  (x >= 0)
            F = (np.where(X >= 0, norm.cdf(t, -mu, s), 0.0) * w).sum(1) + norm.cdf(0.0, -mu, s)
            return np.where(x >= 0, F, 0.0)
        pv = np.where(U > 0, norm.cdf(t, -mu, s), norm.sf(t, -mu, s))
    return (pv * w).sum(1)


def tail(mu, s, restricted):
    """P(lambda > 1) = P(sum of c leaf terms > 1)."""
    F = leaf_cdf(XG, mu, s, restricted)
    m = np.clip(np.diff(F), 0.0, None)
    m[0] += F[0]
    m /= m.sum()
    p = m.copy()
    for _ in range(c - 1):
        p = np.convolve(p, m)
    xs = np.arange(len(p)) * DX + c * (XG[0] + DX / 2)
    return p[xs > 1].sum()


MODELS = ("unres", "res", "pair", "double")     # unrestricted star, restricted star, pair, double star


def tables():
    """log P(lambda > 1) on a (mu, sigma) grid for each model."""
    from RMT_local_clusters import tails
    d = dict(np.load(CACHE)) if os.path.exists(CACHE) else {}
    if not d:
        d["mus"] = np.round(np.arange(-0.33, 0.3751, 0.015), 3)
        d["sigmas"] = np.exp(np.linspace(np.log(0.04), np.log(0.9), 50))
    mus, sigmas = d["mus"], d["sigmas"]
    with np.errstate(divide="ignore"):
        if "logP_unres" not in d:
            d["logP_unres"] = np.log([[tail(mu, s, False) for s in sigmas] for mu in mus])
        if "logP_double" not in d:
            P = np.array([[tails(mu, s, c) for s in sigmas] for mu in mus])
            d["logP_pair"], d["logP_res"], d["logP_double"] = (np.log(P[:, :, k]) for k in range(3))
    np.savez(CACHE, **d)
    return mus, sigmas, {m: d["logP_" + m] for m in MODELS}


def sigma_c(logP_row, sigmas, logA, N, per_edge=False):
    """Solve n P(lambda > 1) = A, with n = N (stars) or N c/2 (structures centred on an edge)."""
    n = N * c / 2 if per_edge else N
    ok = np.isfinite(logP_row)
    return np.exp(np.interp(logA - np.log(n), logP_row[ok], np.log(sigmas[ok])))


def read_data():
    data = {}
    for N in N_LIST:
        f = f"{DATA_DIR}/Lotka-Volterra_transition_div_fit_sigmoid_epsilon_0.0_Partially_AsymGauss_lambda_1e-06_tol_1e-08_N_{N}_c_3.00_T_0.0.txt"
        d = np.loadtxt(f, usecols=(0, 1, 2))
        d = d[d[:, 0] <= 0.37]
        data[N] = np.column_stack([d[:, 0], 0.5 * (d[:, 1] + d[:, 2]), 0.5 * (d[:, 2] - d[:, 1])])
    return data


def sigma_c_curve(mus, sigmas, logP, logA, N, mu_eval, per_edge=False):
    """sigma_c at arbitrary mu, interpolated linearly between the tabulated mu."""
    sc = np.array([sigma_c(logP[i], sigmas, logA, N, per_edge) for i in range(len(mus))])
    return np.interp(mu_eval, mus, sc)


def select(d, mumin, mumax):
    return d[(d[:, 0] >= mumin - 1e-9) & (d[:, 0] <= mumax + 1e-9)]


def weight(N):
    return np.log2(N) ** 2


def fit_logA(mus, sigmas, logP, data, per_edge=False, Nmin=4096, mumin=-0.2, mumax=0.37):
    """Least squares on the residuals multiplied by (log2 N)^2."""
    def cost(logA):
        r = [weight(N) * (sigma_c_curve(mus, sigmas, logP, logA, N, sel[:, 0], per_edge) - sel[:, 1])
             for N, d in data.items() if N >= Nmin for sel in [select(d, mumin, mumax)]]
        return np.sum(np.square(np.concatenate(r)))
    return minimize_scalar(cost, bounds=(-15, 10), method="bounded").x


def residuals(mus, sigmas, logP, logA, d, N, mumin, mumax, per_edge=False):
    sel = select(d, mumin, mumax)
    return sigma_c_curve(mus, sigmas, logP, logA, N, sel[:, 0], per_edge) - sel[:, 1]


TITLES = {"unres": "(a) unrestricted star", "pair": "(b) pair", "res": "(c) star",
          "tree": "(d) infinite tree", "double": "double star"}
PER_EDGE = {"res": False, "unres": False, "pair": True, "double": True}
TREE_TABLE = os.path.join(OUT_DIR, "RMT_infinite_tree_table.npz")


class TreeModel:
    """sigma_c from N f(1) = A, with f the fraction of eigenvalues above 1 on the infinite tree.
    For each tabulated mu, log f is fitted by a quadratic in log sigma (weights from the errors);
    sigma_c is then interpolated in mu with a cubic spline."""

    def __init__(self, path=TREE_TABLE):
        from scipy.interpolate import CubicSpline
        self.CubicSpline = CubicSpline
        d = np.load(path)
        self.mus = np.unique(d["mu"])
        self.fits = []
        for mu in self.mus:
            sel = (d["mu"] == mu) & (d["f"] > 0)
            x, y = np.log(d["sigma"][sel]), np.log(d["f"][sel])
            w = d["f"][sel] / np.maximum(d["df"][sel], 1e-300)       # 1 / relative error
            self.fits.append((np.polyfit(x, y, 2, w=w), x.min(), x.max()))

    def sigma_c_mu(self, logA, N):
        out = []
        for coef, xmin, xmax in self.fits:
            xs = np.linspace(xmin - 0.1, xmax + 0.1, 2000)
            ys = np.polyval(coef, xs)
            out.append(np.exp(np.interp(logA - np.log(N), ys, xs)))
        return np.array(out)

    def __call__(self, logA, N, mu_eval):
        return self.CubicSpline(self.mus, self.sigma_c_mu(logA, N))(mu_eval)


def make_models(mus, sigmas, lP):
    models = {m: (lambda logA, N, x, m=m: sigma_c_curve(mus, sigmas, lP[m], logA, N, x, PER_EDGE[m]))
              for m in PER_EDGE}
    if os.path.exists(TREE_TABLE):
        models["tree"] = TreeModel()
    return models


def fit_model(model, data, Nmin=4096, mumin=-0.2, mumax=0.37):
    """Least squares on the residuals multiplied by (log2 N)^2."""
    def cost(logA):
        r = [weight(N) * (model(logA, N, sel[:, 0]) - sel[:, 1])
             for N, d in data.items() if N >= Nmin for sel in [select(d, mumin, mumax)]]
        return np.sum(np.square(np.concatenate(r)))
    return minimize_scalar(cost, bounds=(-15, 10), method="bounded").x


def main():
    mus, sigmas, lP = tables()
    data = read_data()
    models = make_models(mus, sigmas, lP)
    logA = {}
    for m, model in models.items():
        # the unrestricted star has the wrong trend for mu > 0: fit it at mu = 0 only
        rng = dict(mumin=0.0, mumax=0.0) if m == "unres" else {}
        logA[m] = fit_model(model, data, **rng)
        print(f"{TITLES[m]}: A = {np.exp(logA[m]):.3g}")
        for N in N_LIST:
            out = []
            for a, b in ((-0.2, -0.01), (0.0, 0.0), (0.01, 0.37), (-0.2, 0.37), (0.0, 0.37)):
                sel = select(data[N], a, b)
                r = model(logA[m], N, sel[:, 0]) - sel[:, 1]
                out.append(f"[{r.min():+.3f},{r.max():+.3f}]")
            print(f"  N={N:6d}  resid -0.2<=mu<0 {out[0]}  mu=0 {out[1]}  mu>0 {out[2]}  all {out[3]}  mu>=0 {out[4]}")
        for mu in (-0.3, -0.2, 0.0, 0.2, 0.36):
            r = []
            for N in (512, 32768):
                mu_d = data[N][np.argmin(abs(data[N][:, 0] - mu))]
                r.append((mu_d[0], model(logA[m], N, [mu_d[0]])[0] - mu_d[1]))
            print(f"    mu={mu:+.2f}: N=512 ({r[0][0]:+.3f}) {r[0][1]:+.3f}  N=32768 ({r[1][0]:+.3f}) {r[1][1]:+.3f}")

    mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    colors = plt.cm.viridis(np.linspace(0.0, 0.9, len(N_LIST)))
    mu_plot = np.linspace(-0.33, 0.36, 139)

    def panel(ax, m):
        for col, N in zip(colors, N_LIST):
            d = data[N]
            ax.errorbar(d[:, 0], d[:, 1], yerr=d[:, 2], fmt="o", ms=3.5, color=col, label=f"$N={N}$")
            x = mu_plot if m != "tree" else mu_plot[(mu_plot >= models["tree"].mus.min()) &
                                                    (mu_plot <= models["tree"].mus.max())]
            ax.plot(x, models[m](logA[m], N, x), "-", color=col, lw=1.2)
        ax.set_title(TITLES[m])
        if m == "tree":
            lab = r"lines: $N\,f(1)=A$"
        else:
            n = r"(Nc/2)" if PER_EDGE[m] else "N"
            lab = rf"lines: ${n}\,P(\lambda>1)=A$"
        ax.text(0.04, 0.96, lab + rf", $A={np.exp(logA[m]):.3g}$", transform=ax.transAxes, va="top", fontsize=10)
        ax.set_xlim(-0.34, 0.38)
        ax.set_ylim(0, 0.75)
        ax.set_xlabel(r"$\mu$")
        ax.set_ylabel(r"$\sigma_c$")
        ax.xaxis.set_tick_params(labelbottom=True)

    order = [m for m in ("unres", "pair", "res", "tree") if m in models]
    nrow = (len(order) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(10, 4.2 * nrow), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, m in zip(axes, order):
        panel(ax, m)
    for ax in axes[1::2]:
        ax.set_ylabel("")
    axes[0].legend(loc="lower right", fontsize=9, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG)
    print("saved", FIG)

    fig, ax = plt.subplots(figsize=(5, 4.2))
    panel(ax, "double")
    ax.set_title("")
    ax.legend(loc="lower right", fontsize=9, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DOUBLE)
    print("saved", FIG_DOUBLE)


if __name__ == "__main__":
    main()
