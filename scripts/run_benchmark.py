#!/usr/bin/env python3
"""run_benchmark.py — run lbp on the BPPLIB instances of the paper and summarise the results per class.

  python3 scripts/run_benchmark.py OUT [--set NAME ...] [--preset default] [--key KEY=VALUE ...] [--time-limit 600] [--jobs N]
                                       [--threads 1] [--instances DIR] [--lbp PATH] [--certificates] [--xcheck]

  OUT              output directory: results.csv (one row per instance, lbp's full CSV), certs/<instance>/ with --certificates,
                   xcheck.csv with --xcheck, summary.md (instances solved, mean / median / max time per class)
  --set NAME       all | classical | aiani | a class (Falkenauer T, Falkenauer U, Hard28, Random, Scholl 1, Scholl 2, Scholl 3, Schwerin 1,
                   Schwerin 2, Waescher, GI, AI, ANI) | @FILE (one instance name per line); repeatable, default all
  --preset, --key  the configuration (lbp --preset, --set KEY=VALUE)
  --time-limit     seconds per instance (the paper: 600)
  --jobs N         instances run in parallel (default 1); each lbp run gets --threads (the paper: 1, --deterministic)
  --instances DIR  the instance tree of scripts/get_instances.sh (default instances/)
Resumes: instances already in OUT/results.csv are skipped. The paper's runs: one thread, deterministic, 600 s, one job per physical core.
"""
import argparse, csv, os, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FOLDER_CLASS = {'Falkenauer_CSP/Falkenauer_U': 'Falkenauer U', 'Falkenauer_CSP/Falkenauer_T': 'Falkenauer T', 'Scholl_CSP/Scholl_1': 'Scholl 1',
                'Scholl_CSP/Scholl_2': 'Scholl 2', 'Scholl_CSP/Scholl_3': 'Scholl 3', 'Waescher_CSP': 'Waescher', 'Schwerin_CSP/Schwerin_1': 'Schwerin 1',
                'Schwerin_CSP/Schwerin_2': 'Schwerin 2', 'Hard28_CSP': 'Hard28', 'Randomly_Generated_CSP': 'Random', 'Irnich CSP': 'GI',
                'ANI_AI_CSP/ANI': 'ANI', 'ANI_AI_CSP/AI': 'AI'}


def catalogue():
    out = {}
    with open(os.path.join(ROOT, 'paper', 'known_optima.csv'), newline='') as f:
        for r in csv.DictReader(f):
            out[r['instance']] = (r['folder'], FOLDER_CLASS[r['folder']])
    return out


def select(cat, names):
    sel = []
    for s in names:
        if s.startswith('@'):
            sel += [l.strip() for l in open(s[1:]) if l.strip() and not l.startswith('#')]
        elif s == 'all':
            sel += sorted(cat)
        elif s == 'aiani':
            sel += sorted(i for i in cat if cat[i][1] in ('AI', 'ANI'))
        elif s == 'classical':
            sel += sorted(i for i in cat if cat[i][1] not in ('AI', 'ANI'))
        else:
            got = sorted(i for i in cat if cat[i][1] == s)
            if not got:
                sys.exit(f'run_benchmark.py: unknown set {s}')
            sel += got
    return list(dict.fromkeys(sel))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out')
    ap.add_argument('--set', action='append', dest='sets', default=None)
    ap.add_argument('--preset', default='default')
    ap.add_argument('--key', action='append', default=[])
    ap.add_argument('--time-limit', type=float, default=600)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--instances', default=os.path.join(ROOT, 'instances'))
    ap.add_argument('--lbp', default=os.path.join(ROOT, 'build', 'lbp'))
    ap.add_argument('--xcheck-bin', default=os.path.join(ROOT, 'build', 'xcheck'))
    ap.add_argument('--certificates', action='store_true')
    ap.add_argument('--xcheck', action='store_true')
    a = ap.parse_args()
    if a.xcheck:
        a.certificates = True
    cat = catalogue()
    inst = select(cat, a.sets or ['all'])
    os.makedirs(a.out, exist_ok=True)
    res = os.path.join(a.out, 'results.csv')
    done = set()
    if os.path.exists(res):
        with open(res, newline='') as f:
            done = {r['instance'] for r in csv.DictReader(f)}
    else:
        hdr = subprocess.run([a.lbp, '--header'], capture_output=True, text=True, check=True).stdout
        with open(res, 'w') as f:
            f.write(hdr)
    todo = [i for i in inst if i not in done]
    print(f'{len(inst)} instances, {len(done)} done before, {len(todo)} to run, {a.jobs} jobs')

    def run(i):
        folder, _ = cat[i]
        path = os.path.join(a.instances, 'BPP_Benchmarks', folder, i + '.txt')
        cmd = [a.lbp, path, '--threads', str(a.threads), '--time-limit', f'{a.time_limit:g}', '--preset', a.preset, '--label', a.preset, '--csv', '-']
        if a.threads == 1:
            cmd.append('--deterministic')
        for kv in a.key:
            cmd += ['--set', kv]
        if a.certificates:
            cmd += ['--certificate', os.path.join(a.out, 'certs', i)]
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.time_limit + 600)
        rows = [l for l in p.stdout.split('\n') if l.strip()]
        return i, p.returncode, rows, time.time() - t0, p.stderr

    n = 0
    with ThreadPoolExecutor(max_workers=a.jobs) as ex, open(res, 'a') as f:
        for i, rc, rows, t, err in ex.map(run, todo):
            n += 1
            if rows:
                f.write(rows[-1] + '\n')
                f.flush()
            if rc not in (0, 3) or not rows:
                print(f'  {i}: exit status {rc}\n{err[-500:]}', file=sys.stderr)
            if n % 50 == 0 or n == len(todo):
                print(f'  {n} / {len(todo)}')
    with open(res, newline='') as f:
        R = [r for r in csv.DictReader(f) if r['instance'] in set(inst)]
    if a.xcheck:
        with open(os.path.join(a.out, 'xcheck.csv'), 'w') as f:
            f.write('label,instance,verdict,status,lb_check,time_s,ub,lb,why\n')
            for r in R:
                folder, _ = cat[r['instance']]
                p = subprocess.run([a.xcheck_bin, os.path.join(a.out, 'certs', r['instance']),
                                    os.path.join(a.instances, 'BPP_Benchmarks', folder, r['instance'] + '.txt'), '--csv-row', a.preset],
                                   capture_output=True, text=True)
                f.write(p.stdout)
    # per-class summary
    by = {}
    for r in R:
        by.setdefault(cat[r['instance']][1], []).append(r)
    lines = [f'# run_benchmark.py: preset {a.preset}, {a.time_limit:g} s, {a.threads} thread(s)', '',
             '| class | n | solved | mismatches | mean s | median s | max s |', '|---|---|---|---|---|---|---|']
    for c in sorted(by):
        L = by[c]
        t = [min(float(r['time_s'] or a.time_limit), a.time_limit) if r['status'] == 'optimal' else a.time_limit for r in L]
        lines.append(f"| {c} | {len(L)} | {sum(r['status'] == 'optimal' for r in L)} | {sum(r['mismatch'] not in ('0', '') for r in L)} | "
                     f"{sum(t) / len(t):.2f} | {statistics.median(t):.2f} | {max(t):.2f} |")
    if a.xcheck:
        with open(os.path.join(a.out, 'xcheck.csv'), newline='') as f:
            X = list(csv.DictReader(f))
        lines += ['', f"xcheck: {sum(x['verdict'] == 'pass' for x in X)} of {len(X)} certificates pass; lower bounds: " +
                  ', '.join(f'{k} {v}' for k, v in sorted({x['lb_check']: sum(y['lb_check'] == x['lb_check'] for y in X) for x in X}.items()))]
    open(os.path.join(a.out, 'summary.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
