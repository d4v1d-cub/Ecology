__author__ = 'david'

"""
Outcome counts of the T=0 IBMF phase-diagram runs on random regular graphs (c=3, eps=0,
damping 0.2), read from the raw "final" files (one line per graph), also inside .tar.gz archives
without extracting them.

Two data sets:
  multi : --avn_0 0.5 --random_init 0.5 1 10, one sequence ("ninitconds_10" files). A line is
          the last of up to 10 initial conditions (the run stops at the first failure or at the
          first distinct fixed point).
  single: --avn_0 0.08, no random initial condition, 10 update sequences ("av0_0.08 nseq_10").

Line format: iter  conv(1|0|diverges)  av  std  n_nonconv_sites  n_dead  seed_graph  seed_seq
             [seed_initcond  same_fixed_point  elapsed]   (the last three only in "multi")

n_dead counts sites with local field h_i = 1 - sum_j a_ij n_j <= 0 only in runs made with the
code after commit 9d9e148 (2026-01-20). Older runs counted n_i <= 0, which never happens with the
damped T=0 update, so they always print 0. Death counts are therefore taken only from the archive
IBMF_T0_seq_diff_init_conds_damping_02_deaths_allrange_1.tar.gz and from extracted files written
after 2026-02-01; for the other points the death columns are set to -1.

Output, one table per (set, N), in PATH_OUT:
  IBMF_T0_RRG_outcomes_<set>_eps_0.000_N_<N>_c_3_damping_0.2.txt
  columns: mu sigma nsamples conv nonconv div same_fp deaths_valid graphs_with_dead mean_dead
  (same_fp = number of graphs where all tries reached the same fixed point; only "multi")
"""

import os
import re
import sys
import tarfile
import time
import argparse

PATH_IBMF = "/run/media/david/Data/Research/Ecology/Results/IBMF"
PATH_RAW = f"{PATH_IBMF}/AllData/PhaseDiagram/T0"
PATH_ARCH = f"{PATH_IBMF}/AllData"
PATH_OUT = PATH_IBMF

PAT = {
    "multi": re.compile(r"IBMF_seq_RRG_T_0\.000_lambda_0\.000_PD_Lotka_Volterra_final_av0_0\.5_dn_0\.5_ninitconds_10_tol_1e-6_maxiter_10000_eps_0\.000_mu_(-?[\d.]+)_sigma_([\d.]+)_N_(\d+)_c_3_damping_0\.2_nseq_1\.txt$"),
    "single": re.compile(r"IBMF_T0_seq_RRG_PD_Lotka_Volterra_final_av0_0\.08_tol_1e-6_maxiter_10000_eps_0\.000_mu_(-?[\d.]+)_sigma_([\d.]+)_N_(\d+)_c_3_damping_0\.2_nseq_10\.txt$"),
}
DEATHS_ARCHIVE = "IBMF_T0_seq_diff_init_conds_damping_02_deaths_allrange_1.tar.gz"
# (archive, set, deaths valid); the first source that provides a point is used for conv/div
ARCHIVES = [
    (DEATHS_ARCHIVE, "multi", True),
    ("IBMF_T0_seq_damping_0.2_dif_seq_mu_positive.tar.gz", "single", False),
    ("IBMF_T0_seq_damping_0.2_dif_seq_mu_negative.tar.gz", "single", False),
]
DEATHS_VALID_AFTER = time.mktime((2026, 2, 1, 0, 0, 0, 0, 0, -1))


def count_lines(lines):
    n = conv = nonconv = div = same = dead_graphs = bad = 0
    dead_sum = 0
    for line in lines:
        s = line.split()
        # skip malformed lines (e.g. fragments of interleaved writes)
        if len(s) not in (8, 11) or s[1] not in ("1", "0", "diverges") or not s[5].isdigit() or not s[0].isdigit():
            bad += 1
            continue
        n += 1
        if s[1] == "diverges":
            div += 1
        elif s[1] == "1":
            conv += 1
        else:
            nonconv += 1
        if len(s) >= 10 and s[9] == "1":
            same += 1
        d = int(s[5])
        dead_sum += d
        if d > 0:
            dead_graphs += 1
    return dict(n=n, conv=conv, nonconv=nonconv, div=div, same=same, dead_graphs=dead_graphs,
                dead_sum=dead_sum, bad=bad)


def key_of(name, which):
    m = PAT[which].search(name)
    if not m:
        return None
    return (int(m.group(3)), round(float(m.group(1)), 3), round(float(m.group(2)), 3))


def collect(N_list):
    data = {"multi": {}, "single": {}}
    deaths = {}
    # extracted files first
    for fn in os.listdir(PATH_RAW):
        for which in PAT:
            k = key_of(fn, which)
            if k is None or str(k[0]) not in N_list:
                continue
            path = os.path.join(PATH_RAW, fn)
            with open(path) as f:
                c = count_lines(f)
            if k not in data[which]:
                data[which][k] = c
            if which == "multi" and os.path.getmtime(path) >= DEATHS_VALID_AFTER:
                deaths.setdefault(k, c)
    print("extracted files done", flush=True)
    # archives
    compared = {}
    for arch, which, dvalid in ARCHIVES:
        with tarfile.open(os.path.join(PATH_ARCH, arch), "r|gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                k = key_of(member.name, which)
                if k is None or str(k[0]) not in N_list:
                    continue
                f = tar.extractfile(member)
                c = count_lines(l.decode() for l in f)
                if dvalid:
                    if k in data[which]:
                        old = data[which][k]
                        same = all(old[x] == c[x] for x in ("n", "conv", "nonconv", "div", "same"))
                        compared[same] = compared.get(same, 0) + 1
                    deaths[k] = c          # the archive with valid deaths has priority
                    data[which][k] = c
                elif k not in data[which]:
                    data[which][k] = c
        print(f"{arch} done", flush=True)
    print(f"points in both the deaths archive and the extracted files: identical conv/div counts {compared.get(True, 0)}, different {compared.get(False, 0)}")
    return data, deaths


def write_tables(data, deaths, N_list):
    for which in data:
        bad = [(k, c["bad"]) for k, c in data[which].items() if c["bad"] > 0]
        print(f"{which}: {len(bad)} points with malformed lines (skipped), total {sum(b for _, b in bad)} lines")
    for which in data:
        for N in N_list:
            keys = sorted(k for k in data[which] if k[0] == int(N))
            if not keys:
                continue
            fn = f"{PATH_OUT}/IBMF_T0_RRG_outcomes_{which}_eps_0.000_N_{N}_c_3_damping_0.2.txt"
            with open(fn, "w") as fout:
                fout.write("#mu sigma nsamples conv nonconv div same_fp deaths_valid graphs_with_dead mean_dead\n")
                for k in keys:
                    c = data[which][k]
                    if which == "multi" and k in deaths:
                        d = deaths[k]
                        dcols = f"1 {d['dead_graphs']} {d['dead_sum'] / d['n']:.4f}"
                    else:
                        dcols = "0 -1 -1"
                    fout.write(f"{k[1]:.3f} {k[2]:.3f} {c['n']} {c['conv']} {c['nonconv']} {c['div']} {c['same']} {dcols}\n")
            print(f"Wrote {fn}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--N", nargs="+", default=["128", "256", "512", "1024", "2048", "4096", "8192", "16384", "32768"])
    args = parser.parse_args()
    data, deaths = collect(args.N)
    write_tables(data, deaths, args.N)


if __name__ == "__main__":
    main()
