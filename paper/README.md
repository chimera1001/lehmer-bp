# paper/ — the per-instance results behind the tables of the paper

`scripts/make_tables.py` regenerates Tables 2–8 and Figure 1 from these files (`--check` compares them with `expected_tables.md`).
All runs: 600 s per instance, one thread, `--deterministic` (the two-thread arm of Table 8 excepted), Intel Xeon w5-2465X, GCC 14.2,
HiGHS 1.11, `-O3 -march=native`, one job per physical core. A run counts as solved only when its status is `optimal`, it has no mismatch with the known optimum and no uncertified
closure; mean times count unsolved runs at 600 s.

| file | rows | configuration | used in |
|---|---|---|---|
| `classical.csv` | 5 695 | preset `default`, every classical instance of BPPLIB | Tables 2, 3, 4 |
| `aiani.csv` | 1 500 | the 500 AI / ANI instances under the presets `engine`, `tools-after-portfolio` and `default` (column `config`; since v1.0.1 the `engine` and `tools-after-portfolio` rows are the runs of the corrected solver) | Tables 5, 6, 7 (upper part), Figure 1 |
| `tools_alone.csv` | 500 | the perfect-packing tools alone at the σ = 0 roots (docs/options.md, "The perfect-packing tools alone"): the status of each instance under each of the four configurations, `-` when the root is decided before the tools | Table 7 (lower part) |
| `ablation_root.csv` | 6 500 | the root arms of the ablation on the 500 AI / ANI (`--preset engine-ablation`, `node_limit=1`), arm names of the paper (two further arms marked "not in the paper") | Table 8 (top) |
| `ablation_tree.csv` | 1 020 | the tree arms on 60 AI / ANI instances, 6 per group (five further arms marked "not in the paper"); since v1.0.1 the runs of the corrected engine | Table 8 (bottom) |
| `literature.csv` | 51 | the results of NF-F, dSS and BELOV, each row with its source | Tables 2, 3, 5 |
| `known_optima.csv` | 6 195 | BPPLIB's published optimal values and bounds (BPPLIB `Solutions.rar`, sheet per class); used by `lbp` to flag a mismatch | — |
| `certificates/reduction_certificates.tar.gz` | 575 | the reduction certificates (xred logs) of the `default` runs: every AI / ANI instance and the 75 classical ones whose root has σ = 0 | Table 6 |
| `certificates/independent_checks.csv` | 575 | the verdict of the independent checker on each of them (all pass) | — |
| `expected_tables.md` | — | the tables of the paper in the layout of `make_tables.py` (v1.0.1: regenerated from the corrected runs) | — |
| `figure1_expected.pdf` | — | Figure 1 as drawn by `make_tables.py` from `aiani.csv` (running it writes `figure1.pdf` next to it) | Figure 1 |

Columns: `status` (optimal, timeout, ...), `ub` / `lb` (the final bounds), `time_s` (wall-clock seconds), `nodes` (tree nodes),
`root_closed` (1: closed at the root), `root_closed_by` (bound, primal, cuts, xred-x0 (an item without a completion), xred-xsearch (the
reductions and the search), xred-backdoor, xred-empty, xred-solver, or empty for a tree), `root_cert` (bound, xred, tree), `peak_rss_mb`,
`mismatch` (0: consistent with the known optimum), `uncertified_closures` (0 on every run), `xcheck` (the in-solver check of the reduction
certificate: pass, or `-` when the tools did not run), `reductions_s`, `search_s`, `backdoor_s` (seconds in each tool), `backdoor_reserve_size`.
The full rows of a run (about 800 columns) are what `lbp --csv` writes.

To check a stored certificate: `tar -xzf certificates/reduction_certificates.tar.gz`, then
`build/xcheck --log reduction_certificates/aiani/xred_1002_80000_DI_0.log instances/BPP_Benchmarks/ANI_AI_CSP/AI/1002_80000_DI_0.txt`.
