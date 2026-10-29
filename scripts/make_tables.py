#!/usr/bin/env python3
"""make_tables.py — regenerate Tables 2-8 and Figure 1 of the paper from the per-instance results in paper/.

  python3 scripts/make_tables.py [--paper DIR] [--out FILE] [--figure FILE] [--check]

  --paper DIR    the directory of the CSVs (default: paper/ of this repository)
  --out FILE     the tables in Markdown (default: DIR/tables.md)
  --figure FILE  Figure 1 as PDF (default: DIR/figure1.pdf; needs matplotlib, skipped without it)
  --check        compare the tables with DIR/expected_tables.md; exit status 1 on any difference

Inputs (see paper/README.md): classical.csv, aiani.csv, tools_alone.csv, ablation_root.csv, ablation_tree.csv, literature.csv.
Conventions of the paper: a run counts as solved only when its status is optimal, it has no mismatch with the known optimum and no
uncertified closure; mean times count unsolved runs at the time limit (600 s); times are printed with two decimals; "all" rows of the
literature are the class-size-weighted means (Table 2), the means of the groups rounded to 0.1 s (Table 5), or the source's own row (Table 3).
Python 3.8+, standard library only (matplotlib for the figure).
"""
import argparse, csv, difflib, math, os, statistics, sys
from collections import defaultdict

LIMIT = 600.0
HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def f2(x):
    return f'{x:.2f}'


def solved(r):
    return r['status'] == 'optimal' and r.get('mismatch', '0') in ('0', '') and r.get('uncertified_closures', '0') in ('0', '')


def capped(r):
    return min(float(r['time_s']), LIMIT) if solved(r) else LIMIT


def table(title, source, header, rows):
    out = [f'## {title}', '', f'Source: {source}', '', '| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out) + '\n'


def lit_index(L):
    idx = {}
    for r in L:
        idx[(r['table'], r['method'], r['row'])] = r
    return idx


def table2(C, LI):
    groups = [('Falkenauer T', ['Falkenauer T']), ('Falkenauer U', ['Falkenauer U']), ('Hard28', ['Hard28']), ('Random', ['Random']),
              ('Scholl', ['Scholl 1', 'Scholl 2', 'Scholl 3']), ('Schwerin', ['Schwerin 1', 'Schwerin 2']), ('Wäscher', ['Waescher'])]
    rows, tot = [], defaultdict(float)
    allR = []
    for name, cls in groups:
        R = [r for r in C if r['class'] in cls]
        allR += R
        row = [name, len(R)]
        for m in ('NF-F', 'dSS', 'BELOV'):
            l = LI[('2', m, name)]
            row += [int(l['solved']), f2(float(l['time_s']))]
            tot[m + 's'] += int(l['solved'])
            tot[m + 't'] += float(l['time_s']) * len(R)
        row += [sum(map(solved, R)), f2(sum(map(capped, R)) / len(R))]
        rows.append(row)
    n = len(allR)
    row = ['all', n]
    for m in ('NF-F', 'dSS', 'BELOV'):
        row += [int(tot[m + 's']), f2(tot[m + 't'] / n)]
    row += [sum(map(solved, allR)), f2(sum(map(capped, allR)) / n)]
    rows.append(row)
    return table('Table 2. Classical classes other than GI: instances solved and mean time in seconds',
                 'paper/classical.csv (LBP, preset default); NF-F, dSS, BELOV from paper/literature.csv',
                 ['class', 'n', 'NF-F solved', 'NF-F time', 'dSS solved', 'dSS time', 'BELOV solved', 'BELOV time', 'LBP solved', 'LBP time'], rows)


def table3(C, LI):
    G = [r for r in C if r['class'] == 'GI']
    rows = []
    for sub in ('AA', 'AB', 'BA', 'BB'):
        R = [r for r in G if r['instance'].startswith('cs' + sub)]
        row = [sub, len(R)]
        for m in ('dSS', 'BELOV'):
            l = LI[('3', m, sub)]
            row += [int(l['solved']), f2(float(l['time_s']))]
        row += [sum(map(solved, R)), f2(sum(map(capped, R)) / len(R))]
        rows.append(row)
    row = ['all', len(G)]
    for m in ('dSS', 'BELOV'):
        l = LI[('3', m, 'all')]
        row += [int(l['solved']), f2(float(l['time_s']))]
    row += [sum(map(solved, G)), f2(sum(map(capped, G)) / len(G))]
    rows.append(row)
    return table('Table 3. GI instances: instances solved and mean time in seconds',
                 'paper/classical.csv (class GI, LBP, preset default); dSS, BELOV from paper/literature.csv',
                 ['subclass', 'n', 'dSS solved', 'dSS time', 'BELOV solved', 'BELOV time', 'LBP solved', 'LBP time'], rows)


def table4(C):
    order = ['Falkenauer T', 'Falkenauer U', 'Hard28', 'Random', 'Scholl 1', 'Scholl 2', 'Scholl 3', 'Schwerin 1', 'Schwerin 2', 'Waescher', 'GI']

    def prof(name, R):
        t = [float(r['time_s']) for r in R]
        mb = max(float(r['peak_rss_mb']) for r in R)
        return [name, len(R), f2(statistics.median(t)), f2(max(t)), f2(sum(r['root_closed'] == '1' for r in R) / len(R)),
                f2(sum(float(r['nodes']) for r in R) / len(R)), int(math.floor(mb + 0.5))]
    rows = [prof('Wäscher' if c == 'Waescher' else c, [r for r in C if r['class'] == c]) for c in order]
    rows.append(prof('all', C))
    return table('Table 4. Profile of LBP on the classical classes', 'paper/classical.csv (preset default)',
                 ['class', 'n', 'median', 'max', 'root', 'nodes', 'MB'], rows)


SIZES = ['201', '402', '600', '801', '1002']


def table5(A, LI):
    rows = []
    for cls in ('ANI', 'AI'):
        lit = {m: [0, 0.0] for m in ('NF-F', 'dSS')}
        own = {c: [] for c in ('engine', 'default')}
        for s in SIZES:
            g = f'{cls}-{s}'
            row = [cls if s == '201' else '', s]
            for m in ('NF-F', 'dSS'):
                l = LI[('5', m, g)]
                row += [int(l['solved']), f2(float(l['time_s']))]
                lit[m][0] += int(l['solved'])
                lit[m][1] += float(l['time_s'])
            for c in ('engine', 'default'):
                R = [r for r in A if r['config'] == c and r['group'] == g]
                own[c] += R
                row += [sum(map(solved, R)), f2(sum(map(capped, R)) / len(R))]
            rows.append(row)
        row = ['', 'all']
        for m in ('NF-F', 'dSS'):
            row += [lit[m][0], f2(round(lit[m][1] / len(SIZES), 1))]
        for c in ('engine', 'default'):
            R = own[c]
            row += [sum(map(solved, R)), f2(sum(map(capped, R)) / len(R))]
        rows.append(row)
    return table('Table 5. AI and ANI classes: instances solved out of 50 and mean time in seconds',
                 'paper/aiani.csv (LBP engine = preset engine, LBP = preset default); NF-F, dSS from paper/literature.csv',
                 ['class', 'group', 'NF-F solved', 'NF-F time', 'dSS solved', 'dSS time', 'LBP engine solved', 'LBP engine time', 'LBP solved',
                  'LBP time'], rows)


def table6(A):
    D = [r for r in A if r['config'] == 'default']
    groups = [f'AI-{s}' for s in SIZES] + [f'ANI-{s}' for s in SIZES]

    def num(r, k):
        return float(r[k]) if r[k] not in ('', '-') else 0.0

    def prof(name, R):
        t = [float(r['time_s']) for r in R]
        cb = defaultdict(int)
        for r in R:
            cb[r['root_closed_by']] += 1
        return [name, f2(sum(t) / len(t)), f2(statistics.median(t)), f2(max(t)), cb['xred-x0'], cb['xred-xsearch'], cb['xred-backdoor'],
                cb['xred-empty'], f2(sum(num(r, 'reductions_s') for r in R) / len(R)), f2(sum(num(r, 'search_s') for r in R) / len(R)),
                f2(sum(num(r, 'backdoor_s') for r in R) / len(R))]
    rows = [prof(g, [r for r in D if r['group'] == g]) for g in groups] + [prof('all', D)]
    return table('Table 6. Profile of LBP on the AI and ANI groups', 'paper/aiani.csv (preset default)',
                 ['group', 'mean', 'median', 'max', 'dead', 'search', 'backdoor', 'empty', 'reductions s', 'search s', 'backdoor s'], rows)


def table7(A, T):
    rows = []
    for c, name in (('engine', 'branch-and-price engine'), ('tools-after-portfolio', '+ reductions and search'),
                    ('default', '+ backdoor peeling, tools first (LBP)')):
        R = [r for r in A if r['config'] == c]
        ai = sum(solved(r) for r in R if r['class'] == 'AI')
        ani = sum(solved(r) for r in R if r['class'] == 'ANI')
        rows.append([name, ai, ani, ai + ani, f2(sum(map(capped, R)) / len(R))])
    decided = set()
    for col, name in (('reductions_exact_cover', 'reductions, exact cover of the residual'),
                      ('search_fewest_completion', '+ search, fewest-completion branching'), ('blocker_branching', '+ blocker branching'),
                      ('backdoor_peeling', '+ backdoor peeling')):
        decided |= {r['instance'] for r in T if r[col] in ('optimal', '-')}   # '-': closed before the tools (no sigma = 0 root)
        ai = sum(1 for r in T if r['class'] == 'AI' and r['instance'] in decided)
        ani = sum(1 for r in T if r['class'] == 'ANI' and r['instance'] in decided)
        rows.append([name, ai, ani, ai + ani, ''])
    return table('Table 7. Contribution of the perfect-packing tools on the AI and ANI classes',
                 'paper/aiani.csv (upper part), paper/tools_alone.csv (lower part: cumulative, the tools alone at the sigma = 0 roots)',
                 ['configuration', 'AI', 'ANI', 'total', 'mean s'], rows)


ROOT = ['engine default', 'no stabilization', 'zero initial centre', 'no exchange columns', 'no harvesting of incumbents', 'diverse graph pricer',
        'entropic seed', 'entropic coarse bound', 'smoothing at every iteration', 'portfolio of FFD and BFD', 'portfolio with SS-2']
TREE = ['engine default', 'no cuts', 'cuts at the root only', 'subset-row triples only', 'convergence at every node', 'target stop',
        'no tightened tolerances', 'no dives', 'column branching first', 'window pricer', 'graph pricer', 'two threads']


def table8(RA, TA):
    rows = []
    for arm in ROOT:
        R = [r for r in RA if r['arm'] == arm]
        rows.append([arm, sum(r['status'] == 'optimal' for r in R), f2(sum(float(r['root_iters']) for r in R) / len(R)),
                     f2(sum(float(r['time_root_s']) for r in R) / len(R))])
    out = table('Table 8 (top). Ablation of the engine on the AI and ANI classes: root arms',
                'paper/ablation_root.csv (the 500 AI/ANI, node_limit = 1)', ['root arm', 'roots', 'iterations', 'seconds'], rows)
    base = {r['instance']: r for r in TA if r['arm'] == 'engine default'}

    def gm(xs):
        return math.exp(sum(math.log(x) for x in xs) / len(xs))
    rows = []
    for arm in TREE:
        R = {r['instance']: r for r in TA if r['arm'] == arm}
        ai = sum(solved(r) for r in R.values() if r['class'] == 'AI')
        ani = sum(solved(r) for r in R.values() if r['class'] == 'ANI')
        both = [i for i in R if solved(R[i]) and solved(base[i])]
        ratio = gm([float(R[i]['time_s']) + 1 for i in both]) / gm([float(base[i]['time_s']) + 1 for i in both])
        rows.append([arm, ai, ani, ai + ani, f2(ratio)])
    out += '\n' + table('Table 8 (bottom). Ablation of the engine on the AI and ANI classes: tree arms',
                        'paper/ablation_tree.csv (60 AI/ANI instances, 6 per group; ratio of the geometric means of time + 1 s over the '
                        'instances solved by both the arm and the default)', ['tree arm', 'AI', 'ANI', 'all', 'time ratio'], rows)
    return out


FIG = [('engine', 'branch-and-price engine', 'grey', ':'), ('tools-after-portfolio', '+ reductions and search, after the portfolio', '#1f77b4', '--'),
       ('default', '+ backdoor peeling, tools first (LBP)', '#d95f02', '-')]
GRID = [0.001, 0.01, 0.1, 1, 10, 100, 600]


def figure1(A, path):
    rows = []
    for c, name, _, _ in FIG:
        for cls in ('AI', 'ANI'):
            R = [r for r in A if r['config'] == c and r['class'] == cls]
            rows.append([name, cls] + [f'{sum(solved(r) and float(r["time_s"]) <= t for r in R) / len(R):.3f}' for t in GRID])
    md = table('Figure 1 (data). Fraction of the AI and ANI instances solved within t seconds',
               'paper/aiani.csv; the curves of the figure are these step functions', ['configuration', 'class'] + [f't = {t:g}' for t in GRID], rows)
    if path:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            print('make_tables.py: matplotlib not available, Figure 1 not drawn', file=sys.stderr)
            return md
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
        for ax, cls in zip(axes, ('AI', 'ANI')):
            for c, name, col, ls in FIG:
                R = [r for r in A if r['config'] == c and r['class'] == cls]
                t = sorted(max(float(r['time_s']), 1e-3) for r in R if solved(r))
                xs = [1e-3] + t + [LIMIT]
                ys = [0] + [(k + 1) / len(R) for k in range(len(t))] + [len(t) / len(R)]
                ax.step(xs, ys, where='post', color=col, linestyle=ls, linewidth=1.3, label=name)
            ax.set_xscale('log')
            ax.set_xlim(1e-3, LIMIT)
            ax.set_ylim(0, 1.02)
            ax.set_title(cls, fontsize=9)
            ax.set_xlabel('time (s), log scale', fontsize=8)
            ax.grid(axis='y', alpha=0.3)
            ax.tick_params(labelsize=7)
        axes[0].set_ylabel('fraction solved', fontsize=8)
        fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=1, fontsize=7, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.80))
        fig.savefig(path)
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--paper', default=os.path.join(os.path.dirname(HERE), 'paper'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--figure', default=None)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    P = a.paper
    C, A, T = load(f'{P}/classical.csv'), load(f'{P}/aiani.csv'), load(f'{P}/tools_alone.csv')
    RA, TA, L = load(f'{P}/ablation_root.csv'), load(f'{P}/ablation_tree.csv'), load(f'{P}/literature.csv')
    LI = lit_index(L)
    parts = ['# Tables 2-8 and Figure 1, regenerated by scripts/make_tables.py from paper/*.csv\n', table2(C, LI), table3(C, LI), table4(C),
             table5(A, LI), table6(A), table7(A, T), table8(RA, TA), figure1(A, a.figure or f'{P}/figure1.pdf')]
    text = '\n'.join(parts)
    out = a.out or f'{P}/tables.md'
    with open(out, 'w') as f:
        f.write(text)
    print('tables ->', out)
    if a.check:
        with open(f'{P}/expected_tables.md') as f:
            want = f.read()
        if want == text:
            print('check: identical to paper/expected_tables.md')
            return 0
        sys.stdout.writelines(difflib.unified_diff(want.splitlines(True), text.splitlines(True), 'expected_tables.md', 'regenerated'))
        print('check: DIFFERENCES from paper/expected_tables.md')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
