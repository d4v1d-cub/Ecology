__author__ = 'david'

"""
Convergence times at mu=0.27 (RRG c=3, T=0, eps=0), Langevin simulations and IBMF.

Langevin: for each graph (one line of a *_Phase_Diagram.txt file, 13-column format, N=16384 and
32768, diverged graphs excluded) the last recorded trajectory either passed the equilibrium test
at time t_end <= t_max=4000 or did not pass it. S(t) is the fraction of graphs whose last
trajectory has not passed the test at time t. The test is made at times that grow by a factor
about 1.1, so S(t) is a step function.

IBMF: same quantity with t replaced by the number of iterations of the last try (maxiter=10^4),
for sigma=0.178 and N=2^15...2^22; median number of iterations of converged graphs against N.

Also writes the table of IBMF outcomes at mu=0.27 for N=2^15...2^23 (LaTeX rows).
"""

import os
import re
import collections
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PATH_L = "/run/media/david/Data/Research/Ecology/Langevin/Results/AllData/T0"
PATH_I = "/run/media/david/Data/Research/Ecology/Results/IBMF"
TAG = "epsilon_0.0_Partially_AsymGauss_lambda_1e-06_tol_1e-08"
T_MAX = 4000.0
MAXITER = 10000


def langevin_times(Ns=(16384, 32768), mu="0.270"):
    pat = re.compile(rf"Lotka-Volterra_{re.escape(TAG)}_N_(\d+)_c_3\.00_mu_{mu}_sigma_([\d.]+)_T_0\.0_Phase_Diagrama?\.txt$")
    D = collections.defaultdict(list)
    for fn in os.listdir(PATH_L):
        m = pat.match(fn)
        if not m or int(m.group(1)) not in Ns:
            continue
        with open(os.path.join(PATH_L, fn)) as f:
            for line in f:
                s = line.split()
                if line.startswith("#") or len(s) != 13 or s[9] == "1":
                    continue
                t = float(s[3]) if s[6] == "1" else np.inf
                D[(int(m.group(1)), round(float(m.group(2)), 3))].append(t)
    return {k: np.array(v) for k, v in D.items()}


def ibmf_raw(N, sigma, mu="0.270"):
    fn = (f"{PATH_I}/AllData/PhaseDiagram/T0/IBMF_seq_RRG_T_0.000_lambda_0.000_PD_Lotka_Volterra_final_av0_0.5_dn_0.5_"
          f"ninitconds_10_tol_1e-6_maxiter_10000_eps_0.000_mu_{mu}_sigma_{sigma:.3f}_N_{N}_c_3_damping_0.2_nseq_1.txt")
    if not os.path.exists(fn):
        return None
    it, out, same = [], [], []
    with open(fn) as f:
        for line in f:
            s = line.split()
            if len(s) != 11 or s[1] not in ("1", "0", "diverges"):
                continue
            it.append(int(s[0]))
            out.append(s[1])
            same.append(s[9] == "1")
    return np.array(it), np.array(out), np.array(same)


def survival(t, grid):
    t = np.sort(t)
    return 1 - np.searchsorted(t, grid, side="right") / len(t)


def ibmf_sigmas(N):
    pat = re.compile(rf"final_av0_0\.5_dn_0\.5_ninitconds_10_tol_1e-6_maxiter_10000_eps_0\.000_mu_0\.270_sigma_([\d.]+)_N_{N}_c_3_damping_0\.2_nseq_1\.txt$")
    return sorted(float(m.group(1)) for fn in os.listdir(f"{PATH_I}/AllData/PhaseDiagram/T0") if (m := pat.search(fn)))


def table(Ns, fout):
    sfp = {}
    with open(f"{PATH_I}/IBMF_T0_RRG_sigma_SFP_mu_0.270_vs_N.txt") as f:
        for line in f:
            if not line.startswith("#"):
                x = line.split()
                sfp[int(x[0])] = float(x[1])
    rows = []
    for N in Ns:
        sig = [s for s in ibmf_sigmas(N) if s > sfp[N]]
        r = ibmf_raw(N, sig[0])
        pnc_above = np.mean(r[1] == "0")
        n_above = len(r[1])
        r178 = ibmf_raw(N, 0.178)
        if r178 is not None:
            conv = r178[1] == "1"
            c178 = (f"{np.mean(r178[1] == '0'):.3f}", f"{int(np.median(r178[0][conv]))}", f"{len(conv)}")
        else:
            c178 = ("--", "--", "--")
        rows.append((N, sfp[N], sig[0], pnc_above, n_above) + c178)
    with open(fout, "w") as f:
        for N, s, s1, p1, n1, p2, it2, n2 in rows:
            line = (f"$2^{{{int(np.log2(N))}}}$ & {s:.3f} & {s1:.3f} & {p1:.3f} & {n1} & {p2} & {it2} & {n2} \\\\")
            f.write(line + "\n")
            print(line)
    print(f"Wrote {fout}")


def figure(fname):
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
        "font.size": 10, "axes.labelsize": 11, "legend.fontsize": 8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))
    L = langevin_times()
    grid = np.linspace(0, T_MAX, 2001)

    # (a) Langevin, N=32768, several sigma
    ax = axes[0, 0]
    sigs = [0.08, 0.12, 0.16, 0.20, 0.24, 0.28]
    cm = plt.get_cmap("plasma")
    for i, s in enumerate(sigs):
        t = L[(32768, s)]
        ax.step(grid, survival(t, grid), where="post", color=cm(0.85 * i / (len(sigs) - 1)), lw=1.2,
                label=rf"$\sigma={s:.2f}$")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 1.2)
    ax.set_xlim(0, 4300)
    ax.axvline(T_MAX, color="0.5", ls=":", lw=0.8)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$S(t)$")
    ax.set_title(r"(a) Langevin, $N=2^{15}$", fontsize=10)
    ax.legend(loc="lower left", frameon=False, ncol=2)

    # (b) Langevin, N=16384 vs 32768
    ax = axes[0, 1]
    cN = {16384: "#5ab4ac", 32768: "#01665e"}
    for s, ls in ((0.16, "--"), (0.24, "-")):
        for N in (16384, 32768):
            t = L[(N, s)]
            ax.step(grid, survival(t, grid), where="post", color=cN[N], ls=ls, lw=1.2,
                    label=rf"$N=2^{{{int(np.log2(N))}}}$, $\sigma={s:.2f}$")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 1.2)
    ax.set_xlim(0, 4300)
    ax.axvline(T_MAX, color="0.5", ls=":", lw=0.8)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$S(t)$")
    ax.set_title(r"(b) Langevin, $\sigma=0.16$ and $0.24$", fontsize=10)
    ax.legend(loc="lower left", frameon=False)

    # (c) IBMF, sigma=0.178, several N
    ax = axes[1, 0]
    Ns = [2 ** k for k in range(15, 23)]
    cv = plt.get_cmap("viridis")
    git = np.arange(0, MAXITER + 1, 10)
    for i, N in enumerate(Ns):
        it, out, _ = ibmf_raw(N, 0.178)
        t = np.where(out == "1", it, np.inf).astype(float)
        ax.step(git, survival(t, git), where="post", color=cv(0.9 * i / (len(Ns) - 1)), lw=1.2,
                label=rf"$N=2^{{{int(np.log2(N))}}}$")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.2)
    ax.set_xlim(0, 10800)
    ax.axvline(MAXITER, color="0.5", ls=":", lw=0.8)
    ax.set_xlabel(r"$n$ (iterations)")
    ax.set_ylabel(r"$S(n)$")
    ax.set_title(r"(c) IBMF, $\sigma=0.178$", fontsize=10)
    ax.legend(loc="lower left", frameon=False, ncol=2)

    # (d) IBMF median iterations vs N
    ax = axes[1, 1]
    sig_d = [0.094, 0.118, 0.142, 0.166, 0.178]
    cm2 = plt.get_cmap("plasma")
    for i, s in enumerate(sig_d):
        xs, ys = [], []
        for N in [2 ** k for k in range(16, 24)]:
            r = ibmf_raw(N, s)
            if r is None:
                continue
            conv = r[1] == "1"
            xs.append(N)
            ys.append(np.median(r[0][conv]))
        ax.loglog(xs, ys, "o-", color=cm2(0.85 * i / (len(sig_d) - 1)), ms=3, lw=1.2, base=2,
                  label=rf"$\sigma={s:.3f}$")
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(r"median of $n$")
    ax.set_title(r"(d) IBMF, converged graphs", fontsize=10)
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.set_ylim(200, 3e4)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{fname}.{ext}", dpi=300)
        print(f"Saved {fname}.{ext}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fig", default="/run/media/david/Data/Research/Ecology/Notes/Fluctuations/Figures/convergence_times_mu027")
    p.add_argument("--table", default="/run/media/david/Data/Research/Ecology/Notes/Fluctuations/Figures/table_IBMF_mu027.tex")
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.fig), exist_ok=True)
    table([2 ** k for k in range(15, 24)], a.table)
    figure(a.fig)


if __name__ == "__main__":
    main()
