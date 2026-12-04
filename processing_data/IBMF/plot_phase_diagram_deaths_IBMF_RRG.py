__author__ = 'david'

"""
IBMF phase diagram (RRG c=3, T=0, eps=0, damping 0.2, 10 initial conditions per graph) with the
lines sigma_SFP(mu) and sigma_deaths(mu) for several N.

  sigma_SFP   : last sigma where more than half of the graphs reach the same fixed point from all
                initial conditions ("transitions_mult" files, column 2)
  sigma_deaths: last sigma where less than half of the graphs have a site with h_i <= 0 in the
                final state ("transitions_deaths" files, column 2)

Panel (b): sigma_SFP at mu=0.27 against N, up to N = 2^23. Here P_SFP is interpolated linearly
between the two sampled sigma values around 1/2. For N <= 32768 the counts come from the summary
files; for larger N they come from the raw files (only mu=0.27 was run there). The values are also
written to Results/IBMF/IBMF_T0_RRG_sigma_SFP_mu_0.270_vs_N.txt.
"""

import os
import re
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PATH_IBMF = "/run/media/david/Data/Research/Ecology/Results/IBMF"
PATH_RAW = f"{PATH_IBMF}/AllData/PhaseDiagram/T0"
PATH_FIG = "/run/media/david/Data/Research/Ecology/Results/Plots_RRG"
STEM = "IBMF_seq_RRG_T_0.000_lambda_0.000_PD_Lotka_Volterra"
TAIL = "av0_0.5_dn_0.5_ninitconds_10_tol_1e-6_maxiter_10000_eps_0.000"


def read_transition(kind, N):
    fn = f"{PATH_IBMF}/{STEM}_transitions_{kind}_{TAIL}_N_{N}_c_3_damping_0.2_nseq_1.txt"
    t = {}
    with open(fn) as f:
        for line in f:
            x = line.split()
            if x:
                t[round(float(x[0]), 3)] = float(x[1])
    mus = np.array(sorted(t))
    return mus, np.array([t[m] for m in mus])


def psfp_from_summary(N, mu=0.27):
    fn = f"{PATH_IBMF}/{STEM}_summary_{TAIL}_N_{N}_c_3_damping_0.2_nseq_1.txt"
    d = np.loadtxt(fn, comments="#", usecols=(0, 1, 5, 11))
    d = d[np.isclose(d[:, 0], mu)]
    d = d[np.argsort(d[:, 1])]
    return d[:, 1], 1 - d[:, 2] / d[:, 3], d[:, 3]


def psfp_from_raw(N, mu=0.27):
    pat = re.compile(rf"{STEM}_final_{TAIL}_mu_{mu:.3f}_sigma_([\d.]+)_N_{N}_c_3_damping_0\.2_nseq_1\.txt$")
    rows = []
    for fn in os.listdir(PATH_RAW):
        m = pat.match(fn)
        if not m:
            continue
        n = same = 0
        with open(os.path.join(PATH_RAW, fn)) as f:
            for line in f:
                s = line.split()
                if len(s) != 11 or s[1] not in ("1", "0", "diverges"):
                    continue
                n += 1
                same += s[9] == "1"
        if n > 0:
            rows.append((float(m.group(1)), same / n, n))
    rows.sort()
    r = np.array(rows)
    return r[:, 0], r[:, 1], r[:, 2]


def crossing(sig, p):
    """sigma where p falls below 1/2 for the first time (linear interpolation)."""
    for i in range(len(p) - 1):
        if p[i] > 0.5 >= p[i + 1]:
            return sig[i] + (p[i] - 0.5) * (sig[i + 1] - sig[i]) / (p[i] - p[i + 1])
    return np.nan


def sfp_vs_N(N_list):
    out = []
    for N in N_list:
        sig, p, n = psfp_from_summary(N) if N <= 32768 else psfp_from_raw(N)
        out.append((N, crossing(sig, p), int(n.min()) if len(n) else 0))
    fn = f"{PATH_IBMF}/IBMF_T0_RRG_sigma_SFP_mu_0.270_vs_N.txt"
    with open(fn, "w") as f:
        f.write("# N sigma_SFP(mu=0.27, P_SFP=1/2 by linear interpolation) min_samples_per_point\n")
        for N, s, n in out:
            f.write(f"{N} {s:.4f} {n}\n")
    print(f"Wrote {fn}")
    return out


def plot(N_lines, N_sfp, fname):
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix", "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
        "font.size": 10, "axes.labelsize": 11, "legend.fontsize": 8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    })
    cmap = plt.get_cmap("viridis")
    colors = {N: cmap(0.9 * i / max(len(N_lines) - 1, 1)) for i, N in enumerate(N_lines)}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw=dict(width_ratios=[1.6, 1]))
    for N in N_lines:
        m, s = read_transition("mult", N)
        ax.plot(m, s, "-", color=colors[N], lw=1.2, marker="o", ms=2)
        m, s = read_transition("deaths", N)
        ax.plot(m, s, "--", color=colors[N], lw=1.2, marker="v", ms=2.5)
    ax.axvline(0.27, color="0.6", lw=0.6, ls=":", zorder=0)
    ax.set_xlim(-0.35, 0.37)
    ax.set_ylim(0, 0.56)
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"$\sigma$")
    ax.set_title("(a)", fontsize=10)
    hN = [Line2D([], [], color=colors[N], lw=1.5, label=rf"$N=2^{{{int(np.log2(N))}}}$") for N in N_lines]
    hk = [Line2D([], [], color="k", lw=1.2, ls="-", marker="o", ms=2, label=r"$\sigma_{\rm SFP}$"),
          Line2D([], [], color="k", lw=1.2, ls="--", marker="v", ms=2.5, label=r"$\sigma_{\rm deaths}$")]
    ax.legend(handles=hk + hN, loc="upper left", ncol=4, frameon=False, handlelength=2.0, columnspacing=1.0)

    res = sfp_vs_N(N_sfp)
    Ns = np.array([r[0] for r in res])
    ss = np.array([r[1] for r in res])
    bx.semilogx(Ns, ss, "o-", color="#2166ac", ms=3.5, lw=1.2, base=2)
    bx.set_xlabel(r"$N$")
    bx.set_ylabel(r"$\sigma_{\rm SFP}(\mu=0.27)$")
    bx.set_title("(b)", fontsize=10)
    bx.set_ylim(0.10, 0.30)
    fig.tight_layout()
    os.makedirs(PATH_FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{PATH_FIG}/{fname}.{ext}", dpi=300)
        print(f"Saved {PATH_FIG}/{fname}.{ext}")
    for N, s, n in res:
        print(f"N={N}: sigma_SFP(0.27)={s:.4f} (min samples {n})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--N", nargs="+", type=int, default=[1024, 2048, 4096, 8192, 16384, 32768])
    parser.add_argument("--N-sfp", nargs="+", type=int, default=[2 ** k for k in range(10, 24)])
    parser.add_argument("--name", default="Phase_diagram_RRG_c3_T0_IBMF_SFP_deaths")
    args = parser.parse_args()
    plot(args.N, args.N_sfp, args.name)


if __name__ == "__main__":
    main()
