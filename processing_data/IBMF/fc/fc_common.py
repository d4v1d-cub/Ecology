"""Reading and merging the fully connected runs (run_LV_FC.sh, program LV_ODE_countFP --graph_type FC).

Layout of the results:
    <root>/eps_<eps>/sigma_<sigma>/N_<N>/seedgraph_<g>/<method>/id0_<id0>/
        *_runs.txt          one line per run (initial condition id0 ... id0 + 127)
        *_fixedpoints.bin   distinct fixed points of the block (float32), with their counts
        done                written when the block finished (blocks without it are ignored)
Columns of *_runs.txt: seed_init converged diverged t_end|sweeps steps|0 max_rate|0 n_surviving fp_index cpu wall cpu_fp,
where fp_index is the index of the fixed point in the block (-1 if the run did not converge).

merge_graph() merges the blocks of one graph into a single list of distinct fixed points (criterion
max_i |m_i - m_i'| < tol, as in the runs) and returns, for every run in the order of the initial conditions, its
convergence and divergence flags, the final rate (ODE) or the number of sweeps (IBMF), and the index of its fixed point
in the merged list.
"""
import glob
import os
import re

import numpy as np

BLOCK = 128
TOL_FP = 1e-2
RUN_COLS = dict(seed=0, conv=1, div=2, t_end=3, steps=4, rate=5, n_surv=6, fp=7, cpu=8)


def read_bin(path):
    with open(path, 'rb') as fh:
        if fh.read(8) != b'IBMFFP01':
            raise ValueError(f"{path}: not a fixed-point file")
        N, nfp, attempts = np.frombuffer(fh.read(24), '<i8')
        counts = np.frombuffer(fh.read(4 * nfp), '<i4').astype(int)
        M = np.frombuffer(fh.read(4 * nfp * N), '<f4').reshape(nfp, N)
    return M, counts, int(attempts)


def sigmas_done(root, eps, N):
    """values of sigma (as strings, e.g. '0.750') with at least one block at this eps and N"""
    out = set()
    for d in glob.glob(f"{root}/eps_{eps}/sigma_*/N_{N}"):
        out.add(re.search(r"sigma_([0-9.]+)", d).group(1))
    return sorted(out, key=float)


def graphs_done(root, eps, sigma, N, method):
    gs = set()
    for d in glob.glob(f"{root}/eps_{eps}/sigma_{sigma}/N_{N}/seedgraph_*/{method}/id0_*/done"):
        gs.add(int(re.search(r"seedgraph_(\d+)", d).group(1)))
    return sorted(gs)


def blocks_done(root, eps, sigma, N, g, method):
    """{id0: folder} of the finished blocks of one graph and method"""
    out = {}
    for d in glob.glob(f"{root}/eps_{eps}/sigma_{sigma}/N_{N}/seedgraph_{g}/{method}/id0_*"):
        if os.path.exists(f"{d}/done"):
            out[int(re.search(r"id0_(\d+)$", d).group(1))] = d
    return out


def complete_prefix(blocks):
    """number of initial conditions covered by the consecutive finished blocks starting at id0 = 1"""
    n = 0
    while (n + 1) in blocks:
        n += BLOCK
    return n


def merge_graph(root, eps, sigma, N, g, method, tol=TOL_FP, only_prefix=True):
    """merge the finished blocks of one graph. Returns None if no block is usable, else a dict with
    runs: dict of arrays per run (conv, div, rate, steps, n_surv, fpid), in the order of the initial conditions;
    M: (n_fp, N) float32 merged distinct fixed points; n_prefix: number of initial conditions in the complete prefix.
    With only_prefix (default) only the consecutive blocks from id0 = 1 are used."""
    blocks = blocks_done(root, eps, sigma, N, g, method)
    n_prefix = complete_prefix(blocks)
    ids = sorted(blocks) if not only_prefix else list(range(1, n_prefix + 1, BLOCK))
    if not ids:
        return None
    M_all = np.zeros((0, N), np.float32)
    runs = {k: [] for k in ('conv', 'div', 'rate', 'steps', 'n_surv', 'fpid')}
    for id0 in ids:
        d = blocks[id0]
        logs = glob.glob(f"{d}/*_runs.txt")
        bins = glob.glob(f"{d}/*_fixedpoints.bin")
        if not logs:
            continue
        L = np.loadtxt(logs[0], comments='#', ndmin=2)
        if L.size == 0:
            continue
        Mb = read_bin(bins[0])[0] if bins else np.zeros((0, N), np.float32)
        # map the local fixed points of the block to the merged list
        loc2glob = np.empty(len(Mb), int)
        for k, m in enumerate(Mb):
            j = -1
            if len(M_all):
                dmax = np.abs(M_all - m).max(1)
                jj = int(dmax.argmin())
                if dmax[jj] < tol:
                    j = jj
            if j < 0:
                M_all = np.vstack([M_all, m[None, :]])
                j = len(M_all) - 1
            loc2glob[k] = j
        fp = L[:, RUN_COLS['fp']].astype(int)
        runs['fpid'].append(np.where(fp >= 0, loc2glob[np.maximum(fp, 0)] if len(Mb) else -1, -1))
        runs['conv'].append(L[:, RUN_COLS['conv']].astype(bool))
        runs['div'].append(L[:, RUN_COLS['div']].astype(bool))
        runs['rate'].append(L[:, RUN_COLS['rate']])
        runs['steps'].append(L[:, RUN_COLS['steps']] if method == 'ode' else L[:, RUN_COLS['t_end']])
        runs['n_surv'].append(L[:, RUN_COLS['n_surv']])
    if not runs['conv']:
        return None
    runs = {k: np.concatenate(v) for k, v in runs.items()}
    return dict(runs=runs, M=M_all, n_prefix=n_prefix)


def run_stats(runs, n):
    """counts over the first n runs: converged, diverged, fluctuating (neither), slow (not converged, not diverged,
    final rate < 1e-3: ODE runs still drifting slowly at t_max), distinct fixed points"""
    r = {k: v[:n] for k, v in runs.items()}
    conv, div = r['conv'], r['div']
    fluct = ~conv & ~div
    ids = r['fpid'][conv & (r['fpid'] >= 0)]
    return dict(n_runs=len(conv), n_conv=int(conv.sum()), n_div=int(div.sum()), n_fluct=int(fluct.sum()),
                n_slow=int((fluct & (r['rate'] < 1e-3) & (r['rate'] > 0)).sum()), n_fixed=int(len(np.unique(ids))))
