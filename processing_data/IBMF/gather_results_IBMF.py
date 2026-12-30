"""Gather the IBMF phase-diagram outputs written in blocks of graphs into one file per parameter set,
and merge gathered files with existing data without overwriting anything.

The raw files are named
    <prefix>_RRG_T_<T>_lambda_<l>_PD_Lotka_Volterra_final_av0_<a>_dn_<d>_ninitconds_<k>_tol_<t>_maxiter_<m>
    _eps_<e>_mu_<mu>_sigma_<s>_N_<N>_c_<c>_damping_<g>_nseq_<q>_seedblock_<b>_nsampl_<n>.txt
with <prefix> = IBMF_seq (old program) or IBMF_idx (IBMF_LV_T0_fast.out). Every parameter, including the
seed block and the number of graphs per block, is read from the file name, so that any combination of
block sizes and seeds is gathered. One line per graph; the graph seed is column 7 (index 6).

Two commands:

  gather  (on the cluster, before downloading)
      python gather_results_IBMF.py gather --path_in DIR --path_out DIR [--prefix IBMF_idx]
      Groups the raw files by parameters (everything except seedblock and nsampl), keeps one line per
      graph seed, drops incomplete lines, and writes <name without _seedblock_..._nsampl_...>.txt in
      path_out. Existing files in path_out are never overwritten: the parameter set is skipped and
      reported. Writes gather_report.txt in path_out (refuses to start if it exists).

  merge   (locally, after downloading)
      python gather_results_IBMF.py merge --new DIR --old DIR [DIR ...] --out DIR
      For each gathered file in --new, collects the lines of the existing files in the --old
      directories with the same parameters (gathered or raw, prefix IBMF_seq or IBMF_idx), checks the
      graph seeds for duplicates, and writes a single curated file in --out (a new directory, or one
      in which the output files do not exist yet), with the name of the existing gathered file with
      the same parameters, or, if there is none, the name such a file would have (prefix IBMF_seq,
      or --out_prefix). The curated files can then replace the existing ones after checking
      merge_report.txt. The --old and --new directories are only read.
      Lines with 11 columns (old program) are padded with two 'nan' columns, so that every line of the
      curated file has 13 columns. When a graph seed appears in both, the line of the existing data is
      kept (or the new one with --prefer new). Writes merge_report.txt in --out, and
      redundant_files.txt, the list of the existing files (for example the raw block files) whose
      lines are all in a curated file, which can be deleted after copying the curated files.
"""
import argparse
import os
import re
import sys
from collections import OrderedDict

NAME_RE = re.compile(
    r'^(?P<prefix>IBMF_(?:seq|idx))_(?P<graph>RRG|ER)_T_(?P<T>[^_]+)_lambda_(?P<lambda>[^_]+)_PD_Lotka_Volterra_final'
    r'_av0_(?P<av0>[^_]+)_dn_(?P<dn>[^_]+)_ninitconds_(?P<ninit>\d+)_tol_(?P<tol>[^_]+)_maxiter_(?P<maxiter>\d+)'
    r'_eps_(?P<eps>[^_]+)_mu_(?P<mu>[^_]+)_sigma_(?P<sigma>[^_]+)_N_(?P<N>\d+)_c_(?P<c>\d+)'
    r'_damping_(?P<damping>[^_]+)_nseq_(?P<nseq>\d+)'
    r'(?:_seedblock_(?P<seedblock>\d+)_nsampl_(?P<nsampl>\d+))?\.txt$')

SEED_COL = 6
NCOLS_OLD, NCOLS_NEW = 11, 13


def parse_name(filename):
    m = NAME_RE.match(filename)
    return m.groupdict() if m else None


def param_key(d):
    """Parameters that define a data set (not the program, the seed block or the block size)."""
    return (d['graph'], d['T'], d['lambda'], d['av0'], d['dn'], int(d['ninit']), d['tol'], int(d['maxiter']),
            float(d['eps']), float(d['mu']), float(d['sigma']), int(d['N']), int(d['c']), d['damping'],
            int(d['nseq']))


def gathered_name(d, prefix=None):
    p = prefix if prefix is not None else d['prefix']
    return (f"{p}_{d['graph']}_T_{d['T']}_lambda_{d['lambda']}_PD_Lotka_Volterra_final_av0_{d['av0']}_dn_{d['dn']}"
            f"_ninitconds_{d['ninit']}_tol_{d['tol']}_maxiter_{d['maxiter']}_eps_{d['eps']}_mu_{d['mu']}"
            f"_sigma_{d['sigma']}_N_{d['N']}_c_{d['c']}_damping_{d['damping']}_nseq_{d['nseq']}.txt")


def valid_line(fields, ncols):
    """A complete output line: expected number of columns and numeric fields where expected."""
    if len(fields) != ncols:
        return False
    try:
        int(fields[0])
        int(fields[SEED_COL])
        float(fields[2])
        float(fields[10])
    except ValueError:
        return False
    return fields[1] in ('0', '1', 'diverges')


def read_lines(path, ncols_allowed):
    good, bad = [], 0
    with open(path) as fin:
        for line in fin:
            f = line.split()
            if not f:
                continue
            if len(f) in ncols_allowed and valid_line(f, len(f)):
                good.append(f)
            else:
                bad += 1
    return good, bad


def list_files(directory, prefixes):
    out = []
    for fn in sorted(os.listdir(directory)):
        d = parse_name(fn)
        if d is not None and d['prefix'] in prefixes:
            out.append((fn, d))
    return out


def open_new(path):
    """Open a file for writing only if it does not exist (never overwrites)."""
    return open(path, 'x')


# ----------------------------------------------------------------------------------------------- gather
def gather(path_in, path_out, prefix, ncols):
    os.makedirs(path_out, exist_ok=True)
    report_path = os.path.join(path_out, 'gather_report.txt')
    if os.path.exists(report_path):
        sys.exit(f'{report_path} exists: choose another --path_out (nothing was written)')
    groups = OrderedDict()
    for fn, d in list_files(path_in, {prefix}):
        if d['seedblock'] is None:
            continue
        groups.setdefault(param_key(d), []).append((fn, d))
    report = open_new(report_path)
    report.write('# file  ngraphs  seed_min  seed_max  nfiles  dup_identical  dup_conflicting  bad_lines\n')
    nwritten = nskipped = 0
    for key in sorted(groups, key=lambda k: (k[11], k[5], k[9], k[10])):
        files = sorted(groups[key], key=lambda x: int(x[1]['seedblock']))
        name = gathered_name(files[0][1])
        out_path = os.path.join(path_out, name)
        if os.path.exists(out_path):
            print(f'SKIPPED (exists): {name}')
            report.write(f'{name}  SKIPPED_EXISTS\n')
            nskipped += 1
            continue
        by_seed, dup_same, dup_diff, bad = OrderedDict(), 0, 0, 0
        for fn, d in files:
            lines, b = read_lines(os.path.join(path_in, fn), {ncols})
            bad += b
            for f in lines:
                s = int(f[SEED_COL])
                if s in by_seed:
                    if by_seed[s][:10] == f[:10]:     # same result (elapsed time, column 11, may differ)
                        dup_same += 1
                    else:
                        dup_diff += 1
                    continue
                by_seed[s] = f
        with open_new(out_path) as fout:
            for s in sorted(by_seed):
                fout.write('\t'.join(by_seed[s]) + '\n')
        seeds = sorted(by_seed)
        smin, smax = (seeds[0], seeds[-1]) if seeds else ('-', '-')
        report.write(f'{name}  {len(seeds)}  {smin}  {smax}  {len(files)}  {dup_same}  {dup_diff}  {bad}\n')
        print(f'N={key[11]} ninit={key[5]} mu={key[9]} sigma={key[10]}: {len(seeds)} graphs from {len(files)} files'
              + (f', {dup_same + dup_diff} duplicated seeds ({dup_diff} conflicting)' if dup_same + dup_diff else '')
              + (f', {bad} incomplete lines dropped' if bad else ''))
        nwritten += 1
    report.close()
    print(f'{nwritten} files written in {path_out}, {nskipped} skipped; report in {report_path}')


# ------------------------------------------------------------------------------------------------ merge
def merge(new_dir, old_dirs, out_dir, prefer, out_prefix):
    new_dir = os.path.abspath(new_dir)
    out_dir = os.path.abspath(out_dir)
    old_dirs = [os.path.abspath(o) for o in old_dirs]
    if out_dir == new_dir or out_dir in old_dirs:
        sys.exit('--out must differ from --new and --old')
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, 'merge_report.txt')
    if os.path.exists(report_path):
        sys.exit(f'{report_path} exists: choose another --out (nothing was written)')
    old_index = {}
    for od in old_dirs:
        for fn, d in list_files(od, {'IBMF_seq', 'IBMF_idx'}):
            old_index.setdefault(param_key(d), []).append(os.path.join(od, fn))
    redundant_path = os.path.join(out_dir, 'redundant_files.txt')
    report = open_new(report_path)
    redundant = open_new(redundant_path)
    redundant.write('# Existing files whose lines are all in a curated file of --out (same graph seed and same\n'
                    '# columns 1-10), with no incomplete lines. They can be deleted after copying the curated\n'
                    '# files over the existing ones. Files with the same name as a curated file are not listed\n'
                    '# (the copy replaces them).\n')
    problems = []
    report.write('# file  n_new  n_old  n_out  seeds_in_both  identical_cols1-10  old_files\n')
    for fn, d in list_files(new_dir, {'IBMF_seq', 'IBMF_idx'}):
        if d['seedblock'] is not None:
            continue
        old_files = old_index.get(param_key(d), [])
        # same name as the existing gathered file (so that it can replace it after checking), or the
        # name that a gathered file of the existing data would have
        old_gathered = [p for p in old_files if parse_name(os.path.basename(p))['seedblock'] is None]
        name = os.path.basename(old_gathered[0]) if old_gathered else gathered_name(d, prefix=out_prefix)
        out_path = os.path.join(out_dir, name)
        if os.path.exists(out_path):
            print(f'SKIPPED (exists): {name}')
            report.write(f'{name}  SKIPPED_EXISTS\n')
            continue
        new_lines, _ = read_lines(os.path.join(new_dir, fn), {NCOLS_OLD, NCOLS_NEW})
        old_lines, old_per_file = [], []
        for p in old_files:
            ls, nbad = read_lines(p, {NCOLS_OLD, NCOLS_NEW})
            old_lines.extend(ls)
            old_per_file.append((p, ls, nbad))
        pad = lambda f: f + ['nan'] * (NCOLS_NEW - len(f))
        old_by_seed = OrderedDict()
        for f in old_lines:                      # raw and gathered old files can repeat the same graph
            old_by_seed.setdefault(int(f[SEED_COL]), pad(f))
        new_by_seed = OrderedDict((int(f[SEED_COL]), pad(f)) for f in new_lines)
        both = [s for s in new_by_seed if s in old_by_seed]
        same = sum(old_by_seed[s][:10] == new_by_seed[s][:10] for s in both)
        merged = dict(new_by_seed)
        if prefer == 'old':
            merged.update(old_by_seed)
        else:
            merged.update({s: f for s, f in old_by_seed.items() if s not in new_by_seed})
        with open_new(out_path) as fout:
            for s in sorted(merged):
                fout.write('\t'.join(merged[s]) + '\n')
        # every existing file with these parameters: are all its lines in the curated file?
        for p, ls, nbad in old_per_file:
            missing = sum(int(f[SEED_COL]) not in merged for f in ls)
            differ = sum(int(f[SEED_COL]) in merged and merged[int(f[SEED_COL])][:10] != f[:10] for f in ls)
            replaced_by_copy = os.path.basename(p) == name
            if missing:
                problems.append(f'{p}: {missing} graph seeds NOT in the curated file')
            elif nbad:
                problems.append(f'{p}: {nbad} incomplete lines (the complete ones are in the curated file)')
            elif differ:
                problems.append(f'{p}: {differ} lines replaced by the new data (--prefer new)')
            elif not replaced_by_copy:
                redundant.write(p + '\n')
        report.write(f'{name}  {len(new_by_seed)}  {len(old_by_seed)}  {len(merged)}  {len(both)}  {same}  '
                     + (','.join(os.path.basename(p) for p in old_files) or '-') + '\n')
        print(f"N={d['N']} ninit={d['ninit']} mu={d['mu']} sigma={d['sigma']}: new {len(new_by_seed)}, "
              f"existing {len(old_by_seed)}, seeds in both {len(both)}, written {len(merged)}")
    report.write('\n# Existing files not listed in redundant_files.txt, and why:\n')
    for line in problems:
        report.write('#   ' + line + '\n')
    report.close()
    redundant.close()
    print(f'Report in {report_path}; files that can be deleted after copying in {redundant_path}')
    if problems:
        print(f'{len(problems)} existing files are NOT redundant; see the end of {report_path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd')
    g = sub.add_parser('gather')
    g.add_argument('--path_in', default='./')
    g.add_argument('--path_out', default='./ToDownload')
    g.add_argument('--prefix', default='IBMF_idx', choices=['IBMF_idx', 'IBMF_seq'])
    g.add_argument('--ncols', type=int, default=None,
                   help='columns of a complete line (default 13 for IBMF_idx, 11 for IBMF_seq)')
    m = sub.add_parser('merge')
    m.add_argument('--new', required=True)
    m.add_argument('--old', required=True, nargs='+')
    m.add_argument('--out', required=True)
    m.add_argument('--prefer', default='old', choices=['old', 'new'])
    m.add_argument('--out_prefix', default='IBMF_seq', choices=['IBMF_seq', 'IBMF_idx'],
                   help='prefix of the output name when no gathered file with these parameters exists')
    a = ap.parse_args()
    if a.cmd == 'gather':
        ncols = a.ncols or (NCOLS_NEW if a.prefix == 'IBMF_idx' else NCOLS_OLD)
        gather(a.path_in, a.path_out, a.prefix, ncols)
    elif a.cmd == 'merge':
        merge(a.new, a.old, a.out, a.prefer, a.out_prefix)
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
