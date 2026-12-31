"""Minimum cost of an eigenvalue 1 of W on a ball of the c-regular tree, without symmetry constraints.

Variables: the two couplings u_e, v_e >= 0 of every link of a ball of depth D around a node
(W_ij = u_e, W_ji = v_e). Cost sum_e (1/2)[(u_e-|mu|)^2 + (v_e-|mu|)^2], constraint
lambda_max(W) >= 1. SLSQP from random initial conditions, analytic gradients
(d lambda / d W_ij = y_i x_j / y.x with x, y the right and left Perron vectors).
Compared with the radial minima centred on a node and on a link (RMT_small_sigma.cost_I).
"""
import sys
import time
import numpy as np
from scipy.optimize import minimize
import RMT_small_sigma as S
import os
DATA_DIR = "/run/media/david/Data/Research/Ecology/Results/RMT_asymptotics_RRG"   # data written/read by this script

c = 3


def ball(D):
    edges, frontier, nid = [], [0], 1
    for d in range(D):
        nf = []
        for i in frontier:
            for _ in range(c if i == 0 else c - 1):
                edges.append((i, nid)); nf.append(nid); nid += 1
        frontier = nf
    return nid, np.array(edges)


def make(D):
    n, ed = ball(D)
    E = len(ed)
    I, J = ed[:, 0], ed[:, 1]

    def W(x):
        M = np.zeros((n, n))
        M[I, J] = x[:E]
        M[J, I] = x[E:]
        return M

    def lam(x):
        w, vr = np.linalg.eig(W(x))
        k = np.argmax(w.real)
        return w[k].real, k, w, vr

    def con(x):
        return lam(x)[0] - 1.0

    def con_jac(x):
        M = W(x)
        w, vr = np.linalg.eig(M)
        k = np.argmax(w.real)
        xr = vr[:, k].real
        wl, vl = np.linalg.eig(M.T)
        yl = vl[:, np.argmax(wl.real)].real
        norm = yl @ xr
        return np.r_[yl[I] * xr[J], yl[J] * xr[I]] / norm

    return n, E, ed, W, con, con_jac


def run(mu, D, nstart, amp, seed):
    n, E, ed, W, con, con_jac = make(D)
    m = abs(mu)
    rng = np.random.default_rng(seed)
    out = []
    for t in range(nstart):
        x0 = m + amp * rng.random(2 * E) ** 3      # a few large couplings, most near the mean
        r = minimize(lambda x: 0.5 * np.sum((x - m) ** 2), x0, jac=lambda x: x - m, method="SLSQP",
                     constraints=[{"type": "ineq", "fun": con, "jac": con_jac}],
                     bounds=[(0, None)] * (2 * E), options={"maxiter": 1000, "ftol": 1e-12})
        x = r.x
        # where is the minimum centred: link with the largest raise, and asymmetry u-v
        raise_e = 0.5 * (x[:E] + x[E:]) - m
        e_max = np.argmax(raise_e)
        dist = 0 if ed[e_max, 0] == 0 else None
        out.append((r.fun, con(x), r.success, np.max(np.abs(x[:E] - x[E:])), e_max))
    return out


if __name__ == "__main__":
    D = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    t0 = time.time()
    res = run(-0.2, D, 2, 1.5, 0)
    print(res, time.time() - t0)


def classify(x, E, ed, W):
    """Centre of a minimum: node with the largest Perron component, its depth, and whether the
    largest neighbouring component is equal to it (centre on a link)."""
    M = W(x)
    w, vr = np.linalg.eig(M)
    p = np.abs(vr[:, np.argmax(w.real)].real)
    i = int(np.argmax(p))
    nb = np.r_[ed[ed[:, 0] == i, 1], ed[ed[:, 1] == i, 0]]
    j = nb[np.argmax(p[nb])]
    depth = {0: 0}
    for a, b in ed:
        depth[b] = depth[a] + 1
    return depth[i], p[j] / p[i]


def batch(mus, D, nstart, amp, seed, path, inner=None):
    """inner=None: random initial couplings m + amp*U^3 on every link (U uniform in [0,1]).
    inner=k: m + amp*U^3 on the links between distances r and r+1 <= k from the centre, and
    m + 0.02*U on the others."""
    n, E, ed, W, con, con_jac = make(D)
    dep = {0: 0}
    for a, b in ed:
        dep[b] = dep[a] + 1
    ldep = np.array([dep[b] for a, b in ed])
    scale = np.full(E, amp) if inner is None else np.where(ldep <= inner, amp, 0.02)
    scale = np.r_[scale, scale]
    rows = []
    for mu in mus:
        m = abs(mu)
        rng = np.random.default_rng(seed)
        for t in range(nstart):
            U = rng.random(2 * E)
            x0 = m + scale * (U ** 3 if inner is None else np.where(scale > 0.05, U ** 3, U))
            r = minimize(lambda x: 0.5 * np.sum((x - m) ** 2), x0, jac=lambda x: x - m, method="SLSQP",
                         constraints=[{"type": "ineq", "fun": con, "jac": con_jac}],
                         bounds=[(0, None)] * (2 * E), options={"maxiter": 2000, "ftol": 1e-12})
            dep, ratio = classify(r.x, E, ed, W)
            rows.append((mu, t, r.fun, con(r.x), r.success, np.max(np.abs(r.x[:E] - r.x[E:])), dep, ratio))
            print(f"mu={mu:+.3f} t={t:2d} I={r.fun:.6f} con={con(r.x):+.1e} ok={r.success} "
                  f"max|u-v|={rows[-1][5]:.1e} depth={dep} ratio={ratio:.4f}", flush=True)
    rad = []
    for mu in mus:
        S.R = D
        a, b = S.cost_I(mu, "node")[0], S.cost_I(mu, "link")[0]
        S.R = 30
        rad.append((mu, a, b, S.cost_I(mu, "node")[0], S.cost_I(mu, "link")[0]))
    np.savez(path, rows=np.array(rows, dtype=float), radial=np.array(rad), D=D, n=n, E=E,
             nstart=nstart, amp=amp, seed=seed, inner=-1 if inner is None else inner)


def figure(fig_path, files=(os.path.join(DATA_DIR, "RMT_tree_ball_minimum.npz"),
                            os.path.join(DATA_DIR, "RMT_tree_ball_minimum_inner.npz"))):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    glob, inner = (np.load(f) for f in files)
    rad = glob["radial"]                     # mu, node(D), link(D), node(30), link(30)
    rad = rad[np.argsort(rad[:, 0])]
    S.R = 30
    mu_l = np.linspace(-0.35, -0.005, 70)
    In = np.array([S.cost_I(m, "node")[0] for m in mu_l])
    Il = np.array([S.cost_I(m, "link")[0] for m in mu_l])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    ax = axes[0]
    ax.plot(mu_l, In, "-", color="k", lw=1.5)
    ax.plot(mu_l, Il, "--", color="0.45", lw=1.5)
    ax.plot(mu_l, (1 + mu_l * np.sqrt(c)) ** 2, ":", color="k", lw=1.3)
    for d, col, mk, lab, dx in ((glob, "C0", "o", "random on the whole ball", 0.0),
                                (inner, "C3", "s", "random within distance 2", 0.0)):
        r = d["rows"]
        mus = np.unique(r[:, 0])
        ax.plot(mus + dx, [r[r[:, 0] == m, 2].min() for m in mus], mk, color=col, ms=(10 if mk == "o" else 6), mfc="none",
                mew=1.4, label=lab)
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"minimum cost")
    ax.set_xlim(-0.36, 0.0)
    ax.set_ylim(0, 1.0)
    ax.set_title(r"(a) lowest minimum and radial minima")
    ax.legend(loc="lower right", fontsize=9, frameon=False, title="initial couplings", title_fontsize=9)
    ax.text(0.03, 0.97, "solid: $I_{\\rm node}(\\mu)$\ndashed: $I_{\\rm link}(\\mu)$\n"
            "dotted: star $(1+\\mu\\sqrt{c})^2$", transform=ax.transAxes, va="top", fontsize=10)
    ax = axes[1]
    for d, col, mk, lab, dx in ((glob, "C0", "o", "random on the whole ball", 0.0),
                                (inner, "C3", "s", "random within distance 2", 0.0)):
        r = d["rows"]
        ref = np.interp(r[:, 0], rad[:, 0], rad[:, 1])
        ax.plot(r[:, 0] + dx, 100 * (r[:, 2] / ref - 1), mk, color=col, ms=(8 if mk == "o" else 5), mfc="none", mew=1.0,
                alpha=0.8, label=lab)
    ax.plot(rad[:, 0], 100 * (rad[:, 2] / rad[:, 1] - 1), "--", color="0.45", lw=1.5)
    ax.axhline(0, color="k", lw=1.2)
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"$100\,(I/I_{\rm node}-1)$")
    ax.set_xlim(-0.33, -0.02)
    ax.set_ylim(-0.1, 3.0)
    ax.set_title(r"(b) all minima, relative to $I_{\rm node}$ (ball)")
    ax.legend(loc="upper right", fontsize=9, frameon=False, title="initial couplings", title_fontsize=9)
    ax.text(0.03, 0.97, "dashed: $I_{\\rm link}$ (ball)", transform=ax.transAxes, va="top", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_path)
    print("saved", fig_path)
