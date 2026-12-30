"""Repair the IBMF phase-diagram files in the T0 folder (one file per parameter set, IBMF_seq/IBMF_idx names).

Problems found in T0 (written when several cluster jobs appended to the same file at the same time):
  - blocks of NUL bytes, often followed by a complete record on the same line;
  - records cut or glued to other records;
  - the same graph seed written twice (two jobs ran the same graph);
  - the same parameter set stored twice, under mu_-0.000 and mu_0.000.

Two commands:

  repair  python repair_T0_IBMF.py repair --t0 DIR --out DIR
      Reads every file in --t0 (never writes there). NUL bytes are treated as line breaks, and a record is
      kept only if it matches the exact output format (REC11 or REC13 below). One record per graph seed
      and parameter set: identical copies (columns 1-10) are merged; if two copies differ only in column
      1 (iterations) and one is a suffix of the other, the longer is kept (the shorter one is the tail of
      a cut record); if they differ only in column 1 otherwise, the first is kept; other conflicts are
      dropped and listed. Files with mu_-0.000 are merged into the
      file with mu_0.000. Writes in --out:
        repaired/            one file per changed parameter set, with the name of the T0 file
        repair_report.txt    what was done to each changed parameter set
        rejected_lines.txt   every fragment that was dropped, with its file
        conflicts.txt        the copies of every graph seed dropped because of a conflict
        actions.txt          the files of T0 to be replaced or removed

  apply   python repair_T0_IBMF.py apply --t0 DIR --out DIR --backup DIR
      Moves every T0 file listed in actions.txt to --backup (a new folder outside T0) and copies the
      repaired files to T0. Nothing is deleted.
"""
import argparse
import os
import re
import shutil
import sys
from collections import OrderedDict, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gather_results_IBMF as G  # noqa: E402

F6 = r'\d+\.\d{6}'
HEAD = rf'\d+\t(?:0|1|diverges)\t-?{F6}\t{F6}\t\d+\t\d+\t\d+\t\d+\t\d+\t[01]\t{F6}'
NUM = r'(?:nan|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)'
REC11 = re.compile(rf'^{HEAD}$')
REC13 = re.compile(rf'^{HEAD}\t{NUM}\t{NUM}$')
SEED = G.SEED_COL


def read_records(path):
    """Records (lists of fields) in file order, rejected fragments, and the number of records that were
    on a line containing NUL bytes (lost by a plain line-by-line reading)."""
    with open(path, 'rb') as f:
        raw = f.read()
    txt = raw.decode('latin-1')
    recs, rejected, from_nul = [], [], 0
    for line in txt.split('\n'):
        has_nul = '\x00' in line
        for piece in (line.split('\x00') if has_nul else [line]):
            piece = piece.rstrip('\r')
            if not piece.strip():
                continue
            if REC11.match(piece) or REC13.match(piece):
                recs.append(piece.split('\t'))
                from_nul += has_nul
            else:
                rejected.append(piece)
    return recs, rejected, from_nul, raw.count(b'\x00')


def target_name(files):
    """Name of the repaired file: the one with mu not written as -0.000 (the most records if several)."""
    pos = [f for f in files if '_mu_-0.000_' not in f[0]]
    pool = pos if pos else files
    return max(pool, key=lambda x: len(x[1]))[0]


def repair(t0, out):
    if os.path.exists(out):
        sys.exit(f'{out} exists: choose a new --out (nothing was written)')
    rep_dir = os.path.join(out, 'repaired')
    os.makedirs(rep_dir)
    groups = defaultdict(list)
    for fn, d in G.list_files(t0, {'IBMF_seq', 'IBMF_idx'}):
        if d['seedblock'] is not None:
            sys.exit(f'block file in T0, gather it first: {fn}')
        groups[G.param_key(d)].append(fn)

    report = G.open_new(os.path.join(out, 'repair_report.txt'))
    rejf = G.open_new(os.path.join(out, 'rejected_lines.txt'))
    conff = G.open_new(os.path.join(out, 'conflicts.txt'))
    actf = G.open_new(os.path.join(out, 'actions.txt'))
    report.write('# One block per changed parameter set. Per T0 file: records in the exact format, records\n'
                 '# recovered from lines with NUL bytes, rejected fragments, NUL bytes. Then: graph seeds\n'
                 '# with identical copies, with a cut copy (column 1 shorter), with copies that differ only in\n'
                 '# column 1 (first kept), with conflicting copies (dropped), and records in the repaired file.\n')
    actf.write('# REPLACE <T0 file> (by repaired/<same name>) or REMOVE <T0 file> (merged into another)\n')
    tot = defaultdict(int)
    nchanged = 0
    for key in sorted(groups, key=lambda k: (k[8], k[9], k[10], k[11])):
        fnames = sorted(groups[key])
        per_file = []
        for fn in fnames:
            recs, rej, from_nul, nnul = read_records(os.path.join(t0, fn))
            per_file.append((fn, recs, rej, from_nul, nnul))
        by_seed = OrderedDict()
        n_same = n_cut = n_iter = 0
        conflicts = OrderedDict()
        # files with mu_0.000 first, so that their records come first in the repaired file
        order = sorted(per_file, key=lambda x: ('_mu_-0.000_' in x[0], x[0]))
        for fn, recs, _, _, _ in order:
            for r in recs:
                s = int(r[SEED])
                if s in conflicts:
                    conflicts[s].append((fn, r))
                    continue
                if s not in by_seed:
                    by_seed[s] = (fn, r)
                    continue
                r0 = by_seed[s][1]
                if r0[1:10] == r[1:10] and r0[0] == r[0]:
                    n_same += 1
                elif r0[1:10] == r[1:10] and (r0[0].endswith(r[0]) or r[0].endswith(r0[0])):
                    n_cut += 1
                    if len(r[0]) > len(r0[0]):
                        by_seed[s] = (fn, r)
                elif r0[1:10] == r[1:10]:
                    n_iter += 1  # only the iteration count differs: keep the first copy
                else:
                    conflicts[s] = [by_seed.pop(s), (fn, r)]
        changed = (len(fnames) > 1 or n_same or n_cut or n_iter or conflicts
                   or any(rej or nnul for _, _, rej, _, nnul in per_file))
        if not changed:
            continue
        nchanged += 1
        name = target_name([(fn, recs) for fn, recs, _, _, _ in per_file])
        recs_out = [r for _, r in by_seed.values()]
        ncols = 13 if any(len(r) == 13 for r in recs_out) else 11
        with G.open_new(os.path.join(rep_dir, name)) as fout:
            for r in recs_out:
                if len(r) < ncols:
                    r = r + ['nan'] * (ncols - len(r))
                fout.write('\t'.join(r) + '\n')
        report.write(f'\n{name}\n')
        for fn, recs, rej, from_nul, nnul in per_file:
            report.write(f'    {fn}: records {len(recs)}, from NUL lines {from_nul}, rejected {len(rej)}, '
                         f'NUL bytes {nnul}\n')
            actf.write(('REPLACE ' if fn == name else 'REMOVE ') + fn + '\n')
            for p in rej:
                rejf.write(f'{fn}\t{p!r}\n')
            tot['records_in'] += len(recs)
            tot['from_nul'] += from_nul
            tot['rejected'] += len(rej)
        for s, copies in conflicts.items():
            for fn, r in copies:
                conff.write(f'{name}\tseed {s}\t{fn}\t' + '\t'.join(r) + '\n')
        report.write(f'    seeds with identical copies {n_same}, with a cut copy {n_cut}, with '
                     f'different iteration counts only (first kept) {n_iter}, conflicting '
                     f'(dropped) {len(conflicts)}; records written {len(recs_out)} ({ncols} columns)\n')
        tot['same'] += n_same
        tot['cut'] += n_cut
        tot['iter_only'] += n_iter
        tot['conflicts'] += len(conflicts)
        tot['out'] += len(recs_out)
    report.write(f'\n# TOTAL changed parameter sets {nchanged}; ' +
                 ', '.join(f'{k} {v}' for k, v in tot.items()) + '\n')
    for f in (report, rejf, conff, actf):
        f.close()
    print(f'changed parameter sets {nchanged};', dict(tot))
    print(f'report in {out}')


def apply(t0, out, backup):
    acts = [l.split(None, 1) for l in open(os.path.join(out, 'actions.txt')) if not l.startswith('#')]
    acts = [(a, f.strip()) for a, f in acts]
    if os.path.abspath(backup).startswith(os.path.abspath(t0) + os.sep):
        sys.exit('--backup must be outside T0')
    os.makedirs(backup)  # must be new
    for a, f in acts:
        if not os.path.exists(os.path.join(t0, f)):
            sys.exit(f'missing in T0: {f} (nothing was moved)')
        if a == 'REPLACE' and not os.path.exists(os.path.join(out, 'repaired', f)):
            sys.exit(f'missing repaired file: {f} (nothing was moved)')
    for a, f in acts:
        shutil.move(os.path.join(t0, f), os.path.join(backup, f))
    for a, f in acts:
        if a == 'REPLACE':
            shutil.copy2(os.path.join(out, 'repaired', f), os.path.join(t0, f))
    print(f'moved {len(acts)} files to {backup}; copied {sum(a == "REPLACE" for a, _ in acts)} repaired files')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('repair')
    p.add_argument('--t0', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('apply')
    p.add_argument('--t0', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--backup', required=True)
    a = ap.parse_args()
    if a.cmd == 'repair':
        repair(a.t0, a.out)
    else:
        apply(a.t0, a.out, a.backup)


if __name__ == '__main__':
    main()
