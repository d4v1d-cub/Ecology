"""Small-sigma limit of the cavity calculation on the infinite c-regular tree.

f(1) ~ exp(-I(mu)/sigma^2), with I(mu) the minimum cost
    sum_e (1/2)[(u_e+mu)^2 + (v_e+mu)^2]
of couplings that give the mutualistic matrix W (entries sqrt(u_e v_e)) an eigenvalue 1.
  mu >= 0: I = (1+mu)^2 (single link with u = v = 1).
  mu <  0: radial optimisation with u_e = v_e = s_e, cost sum_e (s_e - |mu|)^2, around a central node or
           a central link, with the weights of the shells beyond R fixed at |mu|.
The leading-order threshold is sigma_c ~ sqrt(I(mu)/log N).
For mu > 0 the single-link Laplace expansion gives
    f(1) ~ (c/2) sigma exp(-(1+mu)^2/sigma^2) / [2 sqrt(pi) (1+mu) sqrt(2+mu)].
"""
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh_tridiagonal

c = 3
R = 30


def radial(s, centre):
    """Off-diagonal of the radial (symmetric-sector) tridiagonal matrix and number of links per shell."""
    r = np.arange(len(s))
    if centre == "node":                  # shell r has c (c-1)^(r-1) nodes (r >= 1)
        off = s * np.where(r == 0, np.sqrt(c), np.sqrt(c - 1))
        links = c * (c - 1.0) ** r
        diag0 = 0.0
    else:                                 # central link (s[0]); shell r has 2 (c-1)^r nodes
        off = s[1:] * np.sqrt(c - 1)
        links = np.r_[1.0, 2 * (c - 1.0) ** np.arange(1, len(s))]
        diag0 = s[0]                      # symmetric combination of the two central nodes
    return off, links, diag0


def lam_max(s, centre):
    off, _, d0 = radial(s, centre)
    n = len(off) + 1
    d = np.zeros(n)
    d[0] = d0
    w, v = eigh_tridiagonal(d, off, select="i", select_range=(n - 1, n - 1))
    return w[0], v[:, 0]


def cost_I(mu, centre):
    m = abs(mu)
    _, links, _ = radial(np.zeros(R), centre)

    def cost(x):
        return np.sum(links * (x - m) ** 2)

    def jac(x):
        return 2 * links * (x - m)

    def con(x):
        return lam_max(x, centre)[0] - 1.0

    def con_jac(x):
        lam, v = lam_max(x, centre)
        g = np.zeros_like(x)
        if centre == "node":
            fac = np.where(np.arange(R) == 0, np.sqrt(c), np.sqrt(c - 1))
            g = 2 * fac * v[:-1] * v[1:]
        else:
            g[0] = v[0] ** 2
            g[1:] = 2 * np.sqrt(c - 1) * v[:-1] * v[1:]
        return g

    x0 = np.full(R, m)
    if centre == "node":
        x0[0] = max(1 / np.sqrt(c), m)
    else:
        x0[0] = 1.0
    res = minimize(cost, x0, jac=jac, method="SLSQP",
                   constraints=[{"type": "ineq", "fun": con, "jac": con_jac}],
                   bounds=[(0, None)] * R, options={"maxiter": 2000, "ftol": 1e-14})
    return res.fun, res.x, res.success


def I_of_mu(mu):
    if mu >= 0:
        return (1 + mu) ** 2
    return min(cost_I(mu, "node")[0], cost_I(mu, "link")[0])


def f_single_link(mu, s):
    """Leading small-sigma form of f(1) for mu > 0."""
    return 0.5 * c * s * np.exp(-(1 + mu) ** 2 / s ** 2) / (2 * np.sqrt(np.pi) * (1 + mu) * np.sqrt(2 + mu))


def sigma_single_link(mu, N, A):
    """Solve N f_single_link(mu, sigma) = A for sigma (mu > 0)."""
    from scipy.optimize import brentq
    return brentq(lambda s: np.log(N * f_single_link(mu, s) / A), 0.02, 3.0)


def figure(fig_path):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import RMT_restricted_star as RS
    mus_t, sig_t, lP = RS.tables()
    data = RS.read_data()
    tree = RS.TreeModel()
    logA = RS.fit_model(tree, data)
    A = np.exp(logA)
    mu_I = np.r_[np.linspace(-0.35, -0.001, 70), np.linspace(0, 0.36, 37)]
    sqrtI = np.sqrt([I_of_mu(m) for m in mu_I])
    mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    colors = plt.cm.viridis(np.linspace(0.0, 0.9, len(RS.N_LIST)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    mu_tree = np.linspace(tree.mus.min(), tree.mus.max(), 100)
    mu_pos = np.linspace(0.02, 0.36, 40)
    for col, N in zip(colors, RS.N_LIST):
        d = data[N]
        L = np.sqrt(np.log(N))
        for ax in axes:
            ax.errorbar(d[:, 0], d[:, 1] * L, yerr=d[:, 2] * L, fmt="o", ms=3, color=col, label=f"$N={N}$")
        axes[0].plot(mu_tree, tree(logA, N, mu_tree) * L, "-", color=col, lw=1.1)
        axes[1].plot(mu_pos, [sigma_single_link(m, N, A) * L for m in mu_pos], "--", color=col, lw=1.1)
    for ax in axes:
        ax.plot(mu_I, sqrtI, "-", color="k", lw=1.8)
        ax.set_xlabel(r"$\mu$")
        ax.set_xlim(-0.36, 0.38)
    axes[0].set_ylabel(r"$\sigma_c\sqrt{\log N}$")
    axes[0].set_ylim(0, 1.7)
    axes[0].set_title(r"(a) cavity on the infinite tree")
    axes[1].set_title(r"(b) single-link expansion ($\mu>0$)")
    axes[0].text(0.03, 0.97, "thin lines: $Nf(1)=A$, cavity\nthick black: $\\sqrt{I(\\mu)}$",
                 transform=axes[0].transAxes, va="top", fontsize=10)
    axes[1].text(0.03, 0.97, "dashed: single-link expansion\nthick black: $\\sqrt{I(\\mu)}$",
                 transform=axes[1].transAxes, va="top", fontsize=10)
    axes[1].legend(loc="lower right", fontsize=9, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_path)
    print("saved", fig_path, "A =", A)
    # numbers for the text
    for N in (512, 32768):
        L = np.sqrt(np.log(N))
        for mu in (0.0, 0.1, 0.2, 0.36):
            dd = data[N][np.argmin(abs(data[N][:, 0] - mu))]
            sl = sigma_single_link(mu, N, A) if mu > 0 else np.nan
            print(f"N={N} mu={dd[0]:+.3f}: data {dd[1]*L:.3f}  tree {tree(logA, N, [dd[0]])[0]*L:.3f}"
                  f"  single-link {sl*L:.3f}  sqrtI {np.sqrt(I_of_mu(dd[0])):.3f}")
    for mu in (-0.3, -0.2, -0.1):
        print(f"mu={mu}: sqrtI {np.sqrt(I_of_mu(mu)):.3f}, star {1+mu*np.sqrt(c):.3f};",
              " ".join(f"N={N}: {data[N][np.argmin(abs(data[N][:,0]-mu)),1]*np.sqrt(np.log(N)):.3f}"
                       for N in (512, 32768)))


if __name__ == "__main__":
    import sys
    figure(sys.argv[1] if len(sys.argv) > 1 else
           "/run/media/david/Data/Research/Ecology/Notes/RMT asymptotics RRG/Figures/RMT_small_sigma_limit.pdf")
