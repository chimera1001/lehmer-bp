# Options of `lbp`

Every option is a key of `--set KEY=VALUE` (repeatable, applied in the order given). A preset (`--preset NAME`, default `default`) is a
named set of keys applied *before* every `--set`, so a `--set` always overrides the preset. Section and result numbers refer to the paper
(Ataei, *Entropic Column Generation and Lehmer Branch-and-Price for Bin Packing Problem*). The complete key list, generated from the
sources, is at the end.

## Presets

| preset | paper | keys it sets (on top of the previous line where indicated) |
|---|---|---|
| `default` | **LBP**: Tables 1–8 (rows "LBP"), Figure 1 | `tools-after-portfolio` + `bd=on pf_sigma0_first=on` (backdoor peeling; at a σ = 0 root after FFD / BFD the tools run before the rest of the portfolio) |
| `tools-after-portfolio` | Table 7 "+ reductions and search", Figure 1 "+ reductions and search, after the portfolio" | `engine` + `xred=root xsearch_slice0=0.5` (exchange reductions and the search at a σ = 0 root after the portfolio, the search in two slices: 0.5 s before the root column generation, the rest of `xsearch_s` after the root phase) |
| `tools-one-slice` | — | `engine` + `xred=root` (the search in one slice) |
| `engine` | Table 5 "LBP engine", Table 7 "branch-and-price engine", Figure 1 | `engine-ablation` + `safeguard=v20 cut_nodes=root-lift price_k=30` |
| `engine-ablation` | Table 8 "engine default" (the default of the ablation) | `root-cut-loop` + `target_below=converge target_below_rel=1e-6 target_min_price=1 pf_skip_ss_c=1e5 dive_beta_fixed=on cover_nodes=off pf_sigma0=off` |
| `root-cut-loop` | — | `decision-stop` + `node_pricer=split split_cuts=tree cut_root_rounds=15 cut_root_budget=0.3 cut_stall_rounds=4 cut_sizes=345 cut_rounds_node=1 dive_share_sigma0=0.35 root_restarts=2 residual_exact=0 pf_sigma0=on zg_ip_time=10 proof_gate=20000` |
| `split-pricer` | — | `decision-stop` + `node_pricer=split split_cuts=tree root_restarts=20 residual_exact=60 dive_nodes_sigma0=off pf_sigma0=on safeguard=v20 zg_ip_time=10 proof_gate=20000` |
| `decision-stop` | — | `node_stop=decision node_pricer=auto precision=on safeguard=v19 decision_stall_tight=20` |
| `sigma-branch` | — | none at parse time (the rule below only) |
| `none` (command line) / `off` | — | no preset: every key at its own default |

**The preset rule at the root.** For every preset of the table, once the heuristic portfolio has run, the solver sets (unless the key was
given with `--set`): at a root with σ = 0 (Theorem 6: σ = M1 (UB − 1) − W) `slack_mode=full slack_budget=on finish=off search=off
space=full cuts=off fix=off fix_nodes=off gf_root=off gf_cuts=off cert_sigma0=off cover_mode=mip zg=ip gip=<preset_gip>` (`zg=slices` for
`sigma-branch` and `decision-stop`); otherwise `slack_mode=auto finish=off search=off space=full cuts=off fix=off fix_nodes=off gf_root=off
gf_cuts=off cover_mode=lp zg=off`. The CSV column `preset_branch` records which (`sigma0` / `sigma+`).

## The parameters of the paper (Table 1) under `--preset default`

| Table 1 | value | key(s) |
|---|---|---|
| τ, certification tolerance | 10⁻⁹ | built in (the bound of a node is max(L1, L2, ⌈LB_Lagr − τ⌉), inequality (17)) |
| η, relative tolerance of the strict-below rule (18) | 10⁻⁶ | `target_below=converge`, `target_below_rel=1e-6` |
| k0 = 30, k1 = 52: coarse pricing scale, fine scale of the certifying pass | 30, 52 | `cert_bits` (30; the fine pass is at 52 bits with 128-bit products, built in) |
| tightened tolerances min(10⁻⁹, 0.1 δ/T) at nodes with lift δ < 10⁻⁵; LP tolerances 10⁻¹⁰, objective scaled by 2⁸ | — | `precision=on` (`prec_delta`, `prec_lp_tol`, `prec_scale`, `prec_eps_force`) |
| α ∈ [0, 0.9], range of the Wentges weight | — | `stab` (Wentges smoothing, the default), `alpha0`, `alpha_auto` |
| τr = 10⁻³ and 10⁻⁶: rounded stop and relative gap ending the root column generation | 10⁻³, 10⁻⁶ | `early_tau=1e-3`, `gap_tol=1e-6` |
| Ncol = 30, distinct improving patterns per pass of the window and type-split pricers | 30 | `price_k=30` (`kmax`, `root_k`) |
| c > 10⁵: capacities at which the subset-sum heuristics are skipped | 10⁵ | `pf_skip_ss_c=1e5` |
| root cut loop: 15 rounds, 30 % of the remaining time, 4 rounds without lift | 15, 0.3, 4 | `cut_root_rounds=15`, `cut_root_budget=0.3`, `cut_stall_rounds=4` (`cut_sizes=345`: triples, 4- and 5-sets) |
| dives: fractions 1, 0.75, 0.5 of the sorted columns; work budget 35 % at σ = 0 nodes | — | `dive=prefix`, `dive_share_sigma0=0.35` |
| 2 vertex restarts after a failed root dive, relative cost perturbation 10⁻⁶ | 2 | `root_restarts=2` (perturbation built in) |
| search of Section 4: first slice 0.5 s, total time 16.9 s, node limit 10⁶ per root | — | `xsearch_slice0=0.5`, `xsearch_s=16.888`, `xsearch_nodes=1e6` (`xsearch_blocker=on`) |
| budget of backdoor peeling min(30 s, 5 % of the time limit) | — | `bd_s=-1` (−1 = that rule) |
| κ = 60; μ = 12, 4, 150 | — | `bd_kernel=60`; `bd_maxconf=12`; 4 items per candidate reserve (built in); `bd_maxcand=150` |
| b = 5, nV = 8; 5 + 5 rolled-out candidates | — | `bd_beam=5`, `bd_maxD=8`; `bd_rollout=on`, `bd_rollout_k=5`, `bd_rollout_singles=5`, `bd_rollout_depth=1` |
| 4 exempt large weights; search on each residual 5 s, 10⁶ nodes | — | 4 and 10⁶ built in; `bd_finish_s=5` |

## The ablation of the paper (Table 8) as key settings

All arms run on top of `--preset engine-ablation`; the root arms with `--set node_limit=1` (the tree disabled), on the 500 AI/ANI
instances, the tree arms on the 60-instance sample of `paper/ablation_tree.csv`, 600 s, one thread, `--deterministic` (except "two threads").

| Table 8 row | settings |
|---|---|
| engine default | (none) |
| no stabilization | `stab=none` |
| zero initial centre | `stab=wentges-zero` |
| no exchange columns | `doi=none` |
| no harvesting of incumbents | `harvest=off` |
| diverse graph pricer | `root_pricer=sigma-k` |
| entropic seed | `init=portfolio+gibbs` |
| entropic coarse bound | `init=portfolio+gibbs-coarse` |
| smoothing at every iteration | `stab=entropic` |
| portfolio of FFD and BFD | `pf_variants=fit` |
| portfolio with SS-2 | `pf_variants=full` |
| no cuts | `split_cuts=off` |
| cuts at the root only | `split_cuts=root` |
| subset-row triples only | `cut_sizes=3` |
| convergence at every node | `node_stop=optimal` |
| target stop | `node_stop=target` |
| no tightened tolerances | `precision=off` |
| no dives | `dive=off` |
| column branching first | `branching=column` |
| window pricer | `node_pricer=window` |
| graph pricer | `node_pricer=sigma` |
| two threads | `--threads 2` (without `--deterministic`) |

Every arm of Tables 7 and 8 can be run with this release; no arm is missing.

## The perfect-packing tools alone (Table 7, lower part)

At the σ = 0 roots, without column generation (instances whose root is decided before the tools count as decided):

| Table 7 row | settings |
|---|---|
| reductions, exact cover of the residual | `--preset engine --set xred=root --set xred_only=on --set xsearch=off` |
| + search, fewest-completion branching | `--preset engine --set xred=root --set xred_only=on --set xsearch_s=-1 --set xsearch_blocker=off` |
| + blocker branching | `--preset engine --set xred=root --set xred_only=on --set xsearch_s=-1` |
| + backdoor peeling | `--preset tools-after-portfolio --set xred=root --set bd_only=on` |

(`xsearch_s=-1`: min(60 s, 10 % of the limit), the budget of these runs.) The paper's runs of these rows used the program at the time each
tool was added; the rows are cumulative (an instance counts as decided once one of the tools up to that row decided it).

## Other settings used in the paper

| paper | settings |
|---|---|
| the post-solve ensemble pass (Section 6: effective number of patterns, the Gibbs identity and the entropic bounds at root duals) | `--ensemble-csv FILE` |
| the numerical checks of the identities, bounds and stopping rules (Section 6: "about 1.3 · 10⁵ numerical checks") | `--theorem-pass`; `--set check_every=1` for the sampled pricer checks; the CSV columns `th_*_chk`, `th_*_viol`, `th_*_worst` |
| the reduction certificates | `--certificate DIR` (or `--set xred_log=DIR`), checked by `xcheck` |

## All keys

Generated from the sources. "default" is the member's initial value before any preset; `--preset default` changes the keys listed above.

### Branch-and-price keys (197; BpOptions, include/lbp/BranchPrice.h)

| key | default | values | description |
|---|---|---|---|
| `K_enum` | `200000` |  |  |
| `alt_primal` | `true` | on \| off |  |
| `arc_test_lp` | `"cg"` | cg \| ipm \| simplex | cg: the dual form of, the LP over G with one unit of flow through the arc by |
| `arc_test_max` | `1000000` |  | no arc tests above this many arcs of G (the LP has 2 \|G\| rows) |
| `arc_test_time` | `60` |  | safeguard per arc-test LP (s) |
| `arc_tests` | `20` |  | exact arc tests per round on the item arcs of largest fractional flow (0: off) |
| `bd` | `"off"` | off \| on | bd = on: backdoor peeling at a σ = 0 root on the presolve's residual when the presolve and xsearch's slice 0 leave the instance open, budget bd_s (< 0: min(30 s, 5 % of the limit)); a packing found closes the instance (closure xred-backdoor, the packing checked bin by bin on the original items and by xcheck); else the run goes on as tools-after-portfolio. bd_kernel (κ), bd_beam, bd_maxD, … |
| `bd_beam` | `5` |  |  |
| `bd_finish_s` | `5` |  |  |
| `bd_kernel` | `60` |  |  |
| `bd_log` | `""` |  |  |
| `bd_maxD` | `8` |  |  |
| `bd_maxcand` | `150` |  |  |
| `bd_maxconf` | `12` |  |  |
| `bd_only` | `false` | on \| off |  |
| `bd_rollout` | `true` | on \| off |  |
| `bd_rollout_depth` | `1` |  |  |
| `bd_rollout_k` | `5` |  |  |
| `bd_rollout_singles` | `5` |  |  |
| `bd_s` | `-1` |  |  |
| `branching` | `"pair"` | pair \| column | pair (pair-first, column fallback) \| column |
| `cert_sigma0` | `true` | on \| off | certificate tools (root cuts, fixing, graph IP) only at sigma = 0, the root included |
| `check_every` | `1000` |  | one pricing call in check_every at a σ = 0 node is re-priced by an independent pricer (split / DAG vs the window pricer; Lemma 17, Lemma 15); 0 = off |
| `compact_queue` | `true` | on \| off | queued nodes keep a compact parent basis, LP columns rebuilt from the pool |
| `count_branching` | `true` | on \| off | count rows z_ik for types with d > 1 |
| `cover_lp` | `"highs"` | highs | backend of the cover MIP (HiGHS) |
| `cover_max_cols` | `5000` |  | candidate columns of the cover MIP (lowest reduced cost first) |
| `cover_mode` | `"lp"` | mip \| lp | lp: LP relaxation rounded (default by the rule: 2 971 vs 2 969 non-trivial solved |
| `cover_nodes` | `2000 (and on)` | N \| on \| off | a number: the node limit of the root cover MIP; off / on: the cover heuristic at tree nodes |
| `cover_nodes_node` | `200` |  | is the whole time budget of a Falkenauer T tree) |
| `cover_time` | `2.0` |  | cover MIP limits at the root (2 s or 2000 nodes) |
| `cover_time_node` | `0.25` |  | at the other tree nodes and dive nodes (choice: 2 s per node |
| `cut_cleanup` | `false` | on \| off |  |
| `cut_loop` | `"stall"` | stall \| budget | N1: cut_loop = engine-ablation \| budget: no stall rule, the loop runs to its budget — cut_root_budget of the time left after the root CG, raised to cut_root_budget_lift while the previous round lifted the certified LB — or cut_root_rounds; cut_cleanup = on: a cut with a zero dual in two consecutive rounds leaves the LP for a pool whose violated cuts re-enter at each separation (off: … |
| `cut_node_cap` | `0` |  | N2: cut_node_cap > 0: the tree inherits at most this many of the root's cuts, those with the largest \|dual\| at the root's final cut LP (dropping cuts is a relaxation: valid); 0 = all (engine-ablation) |
| `cut_node_rounds` | `5` |  |  |
| `cut_node_time` | `5` |  |  |
| `cut_nodes` | `"all"` | all \| root-lift | Every key is a switch whose default is engine-ablation's behaviour. The k-best pricing of is cg.price_k (ColGen.h). / N3: cut_nodes = all (engine-ablation) \| root-lift: cut rounds at tree nodes only if the root cut loop's last LP ended with z_RMP > T + 1e-6 (an ANI signature; on AI the cut LP stays at T, Proposition 18); bp.csv cut_nodes_enabled |
| `cut_per_round` | `100` |  | root (proof side, after fixing stalls; kept in the tree) \| tree: + at sigma = 0 nodes with T = ceil(LB) (cut_node_rounds rounds, cut_node_time s) \| off |
| `cut_root_budget` | `0` |  | (--preset root-cut-loop = PC + the keys below; notes). cut_root_budget: the root cut loop ends when this share of the time left after the root CG is used (0: none); cut_stall_rounds > 0: it ends after that many consecutive rounds ending at z_RMP <= T cut_sizes: 3 (subset-row triples) \| 345 (+ rank-1 cuts of size 4, 5); dive_share_sigma0: dives at a σ = 0 tree node only while the tree's dive work … |
| `cut_root_budget_lift` | `0.5` |  |  |
| `cut_root_rounds` | `1 << 30` |  | root cut rounds on G at most (checks; default: until the stall rule / no violation) |
| `cut_round_time` | `60` |  | safeguard of one cut round in the alternation (a stuck pricing call) |
| `cut_rounds_node` | `3` |  |  |
| `cut_sep45` | `"anchor"` | anchor \| complete |  |
| `cut_sizes` | `3` |  |  |
| `cut_stall_rounds` | `0` |  |  |
| `cut_stall_tol` | `1e-10` |  |  |
| `cuts` | `"cap"` | cap \| root \| tree \| off | cap: the root cut rounds (capacity-priced, before G) \| root: cut rounds on G at the |
| `cuts_csv` | `""` |  | per-run logs (empty: off) — root_iters.csv (one row per root CG iteration), cuts.csv (one row per cut round, root and nodes), events.csv (t, UB, LB, source: every change of the global bounds) |
| `decision_first` | `30` |  |  |
| `decision_first_it` | `1000` |  | safeguard = v20 (deterministic): no time cap; an iteration cap of max(decision_floor_it, 10 x the median CG iterations of the tree nodes so far), decision_first_it before the first node has finished (the stall rules stay) |
| `decision_floor` | `2` |  |  |
| `decision_floor_it` | `100` |  | safeguard = v20 (deterministic): no time cap; an iteration cap of max(decision_floor_it, 10 x the median CG iterations of the tree nodes so far), decision_first_it before the first node has finished (the stall rules stay) |
| `dfs_backtracks` | `3` |  | per level |
| `dfs_dive` | `true` | on \| off | the depth-first relax-and-fix dive on G (primal side of the alternation) |
| `dive` | `"prefix"` | prefix \| lds \| off | prefix ({1,.75,.5}) \| lds (single column, B = 3) \| off |
| `dive_beta_fixed` | `false` | on \| off | A'.3: dive_beta_fixed = on: the dive budget at a tree node subtracts the node's fixed bins (Corollary 5, β = UB - 1 - fixed - d̄·y); off (root-cut-loop): β = UB - 1 - d̄·y (valid, looser by `fixed`) |
| `dive_nodes` | `3` |  |  |
| `dive_nodes_root` | `20` |  | dive-node budget at the root / at other tree nodes |
| `dive_nodes_sigma0` | `true` | on \| off |  |
| `dive_score` | `"D"` | D \| lambda \| L2 | D \| lambda \| L2 |
| `dive_share_sigma0` | `1e9` |  |  |
| `enum_beta_max` | `0.05` |  |  |
| `enum_finish` | `"graph"` | on \| off | graph: the graph finish (GraphFinish.h) \| list: the enumeration finish |
| `enum_ip_nodes` | `100000` |  |  |
| `enum_ip_time` | `10` |  |  |
| `enum_time` | `10` |  |  |
| `eta` | `1e-2` |  | cover costs gamma_a = 1 - eta R(a) / \|R_min\| |
| `events_csv` | `""` |  | per-run logs (empty: off) — root_iters.csv (one row per root CG iteration), cuts.csv (one row per cut round, root and nodes), events.csv (t, UB, LB, source: every change of the global bounds) |
| `exch_tree` | `"unconstrained"` | unconstrained \| root | exchange columns at nodes without pair rows / bounds \| root |
| `finish` | `"graph"` | graph \| list \| off | graph: the graph finish (GraphFinish.h) \| list: the enumeration finish |
| `fix` | `true` | on \| off | sub-optimal-dual fixing: in the graph finish at the root (T = ceil(LB)) and at sigma = 0 nodes, after the members (σ, RMP dual, cut dual): up to fix_rounds rounds of fixingLP on the support S, arc-wise intersection, closures (empty / coverage / arc-flow LP infeasible), the arc-flow IP once the kept graph has <= gf_target item arcs (gf_ip_time at the root / gf_ip_time_node at nodes), else S <- the … |
| `fix_budget` | `0` |  | root: total time of the fixing rounds (s; 0 = the remaining time) (H1' arm B: 300) |
| `fix_csv` | `""` |  | one row per fixing round (key fix_csv=FILE) |
| `fix_eps` | `1e-6` |  |  |
| `fix_lp_max` | `3000000` |  | no arc-flow LP above this many compressed arcs (then the pool fallback) |
| `fix_lp_time` | `120` |  | the arc-flow LP over the kept graph |
| `fix_lp_time_node` | `5` |  | the arc-flow LP over the kept graph |
| `fix_margin` | `0.5` |  | the LP of (P_S) targets T - fix_margin·eps (room for the exact certificate) |
| `fix_nodes` | `false` | on \| off | the fixing LP at tree nodes; off: sigma = 0 nodes keep only the graph |
| `fix_rounds` | `20` |  |  |
| `fix_rounds_root` | `1000` |  | rounds at the root (0 = fix_rounds); H1' arm B: 1000 (the root budget fix_budget bounds them) |
| `fix_shrink` | `0.01` |  | stop when \|G\| shrank by less than 1 % in a round |
| `fix_targeted` | `true` | on \| off | targeted variant |
| `fix_targeted_arcs` | `50` |  |  |
| `fix_time` | `60` |  | per fixingLP call |
| `fix_time_node` | `5` |  | per fixingLP call |
| `fix_weights` | `"uniform"` | lambda \| uniform | lambda \| uniform (decision 2026-10-11 after H1: with g = lambda the (D_S) |
| `fixlp` | `"cg"` | cg \| compact | the G-relative fixing LP: cg (column generation with the DAG pricer) \| compact (potentials) |
| `gf_cut_time` | `60` |  | root cap 60 s (stall rule in RootCuts.h) |
| `gf_cut_time_node` | `10` |  | root cap 60 s (stall rule in RootCuts.h) |
| `gf_cuts` | `true` | on \| off | the IP only on graphs of <= gf_target kept item arcs; at the root a larger graph is intersected with the cut duals of gf_cut_time s of subset-row rounds (root non-IRUP signature only) G6 follow-up (G2 configuration): the cut phase runs at the root and at every node with ceil LB = UB - 1 (and z_RMP within 1e-3 of an integer), on the node's residual instance; a certified (52-bit) proof closes the … |
| `gf_cuts_nodes` | `false` | on \| off | cuts at nodes off |
| `gf_ip_lp` | `"highs"` | highs | backend of the graph IP (HiGHS) |
| `gf_ip_max` | `20000` |  | no IP above this many arcs |
| `gf_ip_time` | `10` |  | the root IP is a 10 s safeguard |
| `gf_ip_time_node` | `5` |  | the root IP is a 10 s safeguard |
| `gf_ip_time_primal` | `10` |  | the arc-flow IP of the primal side (forked) |
| `gf_mem_gb` | `8` |  | kernel memory cap per call |
| `gf_presolve_max` | `20000` |  | HiGHS presolve on the arc-flow IP up to this many arcs (GraphFinish.h) |
| `gf_root` | `true` | on \| off | \| off. Key enum_finish=on\|off = list\|off. graph is the default and runs only at the root and at sigma = 0 nodes (finish = off at sigma > 0 nodes; Hard28 lost to node IPs) graph finish: at the root before CG when sigma = M1 (UB - 1) - W = 0 (Π = {w / M1}, exact integer graph, equality rows), and at every node after CG when beta <= enum_beta_max (Π = {w / M1 in σ-mode, the Farley-scaled RMP duals}, … |
| `gf_root_ip_max` | `20000` |  | the σ-graph IP before CG only when the compressed graph has <= gf_root_ip_max arcs, limit gf_root_ip_time |
| `gf_root_ip_time` | `5` |  |  |
| `gf_target` | `20000` |  | 2e4 |
| `gf_time` | `60` |  | kernel time limit of one finish (all members) |
| `gf_time_node` | `10` |  | kernel time limit of one finish (all members) |
| `gip` | `"highs"` | highs \| gcheck | Z + the graph proof side after the root. off \| slices (the Z tree and the proof side alternate in honest slices slice0, 2 slice0, ... capped at slice_cap; every unit gets the slice deadline) \| thread (ZG2: the tree and the proof side on two threads, shared UB and G). The proof side runs only if \|G\| <= proof_gate (G = σ-graph ∩ the root dual's member, item arcs); the tree prices on G once \|G\| (all … |
| `gip_check` | `true` | on \| off | (gip_check = on, default): no status of HiGHS is a proof (Definition 1): a graph IP's "infeasible" verdict closes only when the engine's certified search on the same graph (gcheck, GCheck.h) confirms it within the IP's time budget (certificate gcheck); its feasible cover becomes an incumbent; otherwise no closure. Every other closure whose certificate would be "mip" (the fixing rounds' IP, the … |
| `interleave` | `false` | on \| off | I1: interleave = on: after the root phase, when the root is open with UB = LB + 1 at σ = 0, the primal engine (PPS) and the tree alternate in honest slices on a deterministic work clock (Pps.h / of the spec: the tree's CG iterations and the engine's word operations converted to model seconds), growing slice0_work, 2 slice0_work, ... capped at slice_cap_work model seconds, 50 / 50; with threads >= … |
| `j0_csv` | `""` |  |  |
| `j0_ip_time` | `60` |  |  |
| `j0_reps` | `5` |  |  |
| `lds_backtracks` | `3` |  |  |
| `mask_cap_gb` | `2` |  |  |
| `mip` | `true` | on \| off | off: no HiGHS MIP anywhere (the cross-check of mip closures) |
| `mip_dump` | `""` |  | every mip closure is written as a residual CSP instance DIR/<instance>__<k>.txt (claim: no solution with <= T bins) plus a row of DIR/<instance>__index.csv; the cross-check re-solves them with mip = off |
| `node_gfix` | `true` | on \| off | sigma = 0 tree nodes on G: rc arc fixing with the node's duals (two DP passes), closures, |
| `node_limit` | `0` |  | 0 = none |
| `node_mask` | `true` | on \| off | node-local reduced-cost fixing (with the node's Farley-scaled duals, β = T - LB): a bitset over G_σ's arcs, AND-ed down the tree; a node prices over G_σ filtered by its mask when the mask keeps <= sigma_compact of the arcs (else over G_σ, a valid superset); masks of queued nodes are dropped (worst bound first) above mask_cap_gb |
| `node_pricer` | `"window"` | window \| sigma \| auto \| split | node_pricer: window = the node pricer (plain kernel + exact-load window DP at σ = 0) \| sigma = at σ = 0 nodes and dives one 52-bit longest-path pass over G_σ (GraphPricer), the plain kernel's full columns first \| auto \| split: at σ = 0 nodes and dive nodes the type-split pricer (SplitPricer.h; cg.split_k columns per call), no G_σ and no node masks |
| `node_probe` | `false` | on \| off | G_σ: the root's σ-graph (full patterns with the root's caps), built once at a σ = 0 root of the full-pattern tree when node_probe or node_pricer = sigma needs it, kept for the whole tree. node_probe: at every branched tree node of a σ = 0 tree whose CG ended with z_RMP > T (T = UB - 1 - fixed), the CG is continued on a private copy (own column pool, the node's final LP, exact 52-bit DAG pricing … |
| `pf_sigma0` | `false` | on \| off | pf_sigma0 = on: FFD and BFD first; when they give UB = L1 + 1 with σ = M1 (UB - 1) - W = 0 the SS variants are skipped |
| `pf_sigma0_first` | `false` | on \| off | pf_sigma0_first = on: FFD and BFD first; when they give UB = L1 + 1 with σ = M1 (UB - 1) - W = 0, the presolve, xsearch's slice 0 and the backdoor run before the rest of the portfolio, which runs only if the instance is still open (then the run goes on as tools-after-portfolio) |
| `pf_skip_ss_c` | `0` |  | A'.2: pf_skip_ss_c > 0: when c > pf_skip_ss_c the root portfolio runs FFD and BFD only (BpResult::pf_c_cap, bp.csv pf_skipped = c-cap); the SS repack of dive residuals is unchanged. 0 = off |
| `pps` | `false` | on \| off | P2: pps = on: the perfect-packing search of (Pps.h) at the same roots: merge / shift moves on the (UB)-packings, the exact re-cover of (N plus up to pps_k random full bins, at most pps_items items, pps_dfs_nodes search nodes), a re-cover every pps_recover_every moves, at most pps_shift_cap shift moves without a merge, Luby restarts of pps_restart_unit moves; without the interleaving (I1) it runs … |
| `pps_budget` | `30` |  |  |
| `pps_dfs_nodes` | `200000` |  |  |
| `pps_items` | `60` |  |  |
| `pps_k` | `4` |  |  |
| `pps_recover_every` | `50` |  |  |
| `pps_restart_unit` | `2000` |  |  |
| `pps_shift_cap` | `200` |  |  |
| `preset` | `"off"` | default \| tools-after-portfolio \| tools-one-slice \| engine \| engine-ablation \| root-cut-loop \| split-pricer \| decision-stop \| sigma-branch \| off | the preset (see Presets; lbp applies `default` unless --preset or --set preset= is given) |
| `preset_gip` | `"highs"` | highs \| gcheck | ZG with the HiGHS graph IP, re-checked by gcheck |
| `price_k_dive` | `0` |  | price_k_dive = 1: the dive nodes price with price_k = 1 and the cover heuristic's MIP leaves out the pool columns that entered only as k-best extras; 0 = price_k everywhere (engine) |
| `pricer_bench` | `""` |  | report: pricer timing at the first pricer_bench_nodes σ = 0 tree nodes (CSV file; node_pricer = split) |
| `pricer_bench_nodes` | `20` |  |  |
| `pricer_tarc` | `0` |  | (which pricer at a node): node_pricer = auto: at every σ = 0 tree node and dive node, the DAG pass over the node's σ pricing graph (G_σ compacted by its mask when the mask keeps <= sigma_compact, else G_σ) if t_arc \|G\| < t_cell n c r, r = the mean number of window-DP runs per pricing call of the window-priced CGs of the tree so far (1 before any call); else the window pricer, with the 52-bit pass … |
| `pricer_tcell` | `0` |  | (which pricer at a node): node_pricer = auto: at every σ = 0 tree node and dive node, the DAG pass over the node's σ pricing graph (G_σ compacted by its mask when the mask keeps <= sigma_compact, else G_σ) if t_arc \|G\| < t_cell n c r, r = the mean number of window-DP runs per pricing call of the window-priced CGs of the tree so far (1 before any call); else the window pricer, with the 52-bit pass … |
| `primal` | `true` | on \| off | cover heuristic + dives (off: tests that exercise the tree only) |
| `primal_share` | `1e9` |  | tree nodes: the primal side (cover + dives) runs at a node only while its CG |
| `probe_iters` | `200` |  |  |
| `probe_time` | `30` |  |  |
| `proof_gate` | `3e6` |  |  |
| `residual_exact` | `0` |  |  |
| `residual_nodes` | `2000000` |  |  |
| `residual_time` | `0.5` |  |  |
| `restart_test` | `false` | on \| off |  |
| `rm_mip` | `false` | on \| off | P1: rm_mip = on: at a σ = 0 root with UB = LB + 1 still open after the root CG, the cut loop, the first dive and the restarts, the restricted-master exact cover over the pool's full columns (Σ_a a λ_a = d, λ integer, objective 0) as a forked HiGHS MIP with the budget max(rm_mip_s, rm_mip_frac x the time left); a feasible point is a packing of UB - 1 bins (checked: exact cover, every bin <= c) |
| `rm_mip_frac` | `0.1` |  |  |
| `rm_mip_s` | `10` |  |  |
| `root_iters_csv` | `""` |  | per-run logs (empty: off) — root_iters.csv (one row per root CG iteration), cuts.csv (one row per cut round, root and nodes), events.csv (t, UB, LB, source: every change of the global bounds) |
| `root_k` | `30` |  |  |
| `root_pricer` | `"default"` | default \| sigma-k |  |
| `root_restarts` | `0` |  | (a) vertex restarts at a σ = 0 root whose cover and first dive failed: the converged root RMP re-solved with costs 1 + 1e-6 u (u uniform, seeded by cg.seed and the restart), no pricing, and a dive from the new vertex with the root dive's budget, at most root_restarts times, until a packing; restart_test = on: the first root dive is skipped (the test: the packing is found from another vertex). (b) … |
| `root_share` | `0` | off | > 0: the root phase ends after this share of the time left after the root CG (J1 option 0.5) |
| `root_tau` | `-1` |  |  |
| `run_limit` | `120` |  | portfolio per-variant limit (s) |
| `safeguard` | `"v18"` | v18 \| v19 \| v20 | the decision stop's safeguard. v18 = (stall 50; time cap 10 x the median node CG time, none before the first node); v19 = stall decision_stall_tight (CgOptions) once z_RMP - T < 1e-9 T and LB has not increased, time cap 10 x the median CG time of all tree nodes so far with a floor of decision_floor s, decision_first s before the first node |
| `search` | `"alt"` | alt \| off | alt = at a sigma = 0 root, the primal and the proof search in alternating slices \| |
| `sep_work` | `1e7` |  |  |
| `sigma_bits` | `10` |  | rule bits of the DAG pass over G_σ (cutwidth); above, the lazy B&B |
| `sigma_compact` | `0.5` |  |  |
| `slice` | `10` |  | slice length (s), the primal side first (slice_growth = off) |
| `slice0` | `1` |  |  |
| `slice0_work` | `1.0` |  |  |
| `slice_cap` | `20` |  |  |
| `slice_cap_work` | `20.0` |  |  |
| `slice_growth` | `true` | on \| off | growing slices slice0, 2 slice0,... capped at slice_cap |
| `space` | `"graph"` | graph \| full | graph: once the root holds a kept graph G, the root LP, the dives and the tree price over |
| `split` | `"off"` | search \| off | --threads 2 --split search: the primal and the proof search of the root alternation run concurrently, then the tree with the requested workers (deterministic mode: unchanged, one thread) |
| `split_cuts` | `"off"` | off \| root \| tree \| nodes | subset-row cuts priced by the type-split pricer (node_pricer = split): off \| root (at a σ = 0 root with T = ceil(LB), after the root CG and its primal side, until the stall rule) \| tree (root + at most cut_rounds_node rounds at every σ = 0 decision node whose CG ended at target; children inherit the node's cuts) \| nodes (tests: the node rounds only) |
| `strong_branch` | `0` |  |  |
| `test_il_stop` | `0` |  | tests: the interleave loop ends after this many tree slices, as when the deadline passes |
| `test_seed_singletons` | `false` | on \| off | tests: the root CG starts from singleton columns and the start packing only |
| `test_xcheck_corrupt` | `false` | on \| off |  |
| `theta` | `1.0` |  | D(a) = theta log lambda_a + R_omega(a) |
| `trivial_ub` | `false` | on \| off | tests: start from one bin per item (the portfolio's UB is ignored) |
| `xcheck_gate` | `true` | on \| off | (xcheck_gate = on, default): the perfect-packing tools' certificate (the xred log: reductions, the search tree, the decision) must pass the independent checker (XCheck.h) for the run to report optimal: xsearch's memo identifies failed residuals by hashes only, and only xcheck compares them in full (Definition 1(iv): the chain re-verified by independent code); a failure leaves the run uncertified … |
| `xred` | `"off"` | off \| root \| root+nodes | exchange reductions at σ = 0. xred = off (engine) \| root: after the portfolio, at a σ = 0 root (UB = L + 1, W = L M1), X0-X4 to a fixpoint (caps xred_work word operations, xred_s seconds; < 0: min(60, 10 % of the limit)), then the residual decided by the exact-cover DFS when \|R\| <= xred_kernel (no node cap), else the solver on the reduced instance (L - fixed bins of load M1; its packing expanded … |
| `xred_dfs_nodes` | `0` |  |  |
| `xred_dfs_s` | `-1` |  | ): the residual exact-cover DFS is capped at xred_dfs_s seconds (< 0: min(30 s, 5 % of the limit); 0: no cap, the spec's run to completion, used in E1); a capped DFS leaves the residual undecided and the solver runs on the reduced instance (it has a perfect packing iff the original has). xred_dfs_nodes > 0: a node cap as well (tests: deterministic) |
| `xred_kernel` | `60` |  |  |
| `xred_log` | `""` |  |  |
| `xred_node_work` | `1e8` |  |  |
| `xred_only` | `false` | on \| off |  |
| `xred_s` | `-1` |  |  |
| `xred_work` | `1e9` |  |  |
| `xsearch` | `true` | on \| off | xsearch = on (default): the residual (any size) is decided by xsearch (Xred.h: X0-X4 at every node, MRV branching on the item with the fewest completions, Zobrist memo), capped at xsearch_s (16.888 s, below) and xsearch_nodes; a capped search leaves the residual to the solver on the reduced instance. off: the plain DFS above |
| `xsearch_blocker` | `true` | on \| off | blocker branching in xsearch (off: fewest-completions branching only) |
| `xsearch_diag` | `false` | on \| off | E1d: the first-descent diagnostics (bp.csv xd_* columns) |
| `xsearch_nodes` | `1000000` |  |  |
| `xsearch_s` | `16.888` |  | xsearch_s = min(60, max) = min(60, max(10, 2 x 8.444)) = 16.888 s (< 0: min(60 s, 10 % of the limit), the E1b / E1c rule) |
| `xsearch_slice0` | `0` |  | tools-after-portfolio: xsearch_slice0 > 0: xsearch runs in two slices — xsearch_slice0 s at the σ = 0 root before the column generation, the rest of xsearch_s after the root phase (CG, cuts, dives, restarts) when the root is still open at σ = 0 (UB = LB + 1). The second slice RESTARTS the search from the same residual (deterministic: the same nodes in the same order, then further); it does not … |
| `zg` | `"off"` | off \| slices \| thread \| ip | off \| slices \| thread \| ip |
| `zg_ip_time` | `20` |  | thread mode: the forked graph IP's limit (slices: the slice's time) |

### Column-generation keys (69; CgOptions, include/lbp/ColGen.h; reached through the same --set)

| key | default | values | description |
|---|---|---|---|
| `K` | `20` |  | parameters |
| `K_exact` | `20` |  | parameters |
| `Q` | `4` |  | parameters |
| `age_limit` | `50` |  | drop RMP columns non-basic for this many solves (0 = off) |
| `age_off_gap` | `1e-2` |  | aging off once z_RMP - ceil(LB) < this (< 0: never) |
| `alpha0` | `0.5` |  | Wentges smoothing start |
| `alpha_auto` | `true` | on \| off | false: alpha fixed at alpha0 (misprices still use pi) |
| `bound_every` | `10` |  | exact pricing at the RMP duals every k iterations (bounds) |
| `centre_fix` | `true` | on \| off | centre_fix = on (default): every dual vector at which a bound is evaluated (the RMP duals, the blended Wentges point, the centre) is clipped to its row signs (items >= 0 on >= rows, free on the root's equality rows; pair / count rows: 'L' <= 0, 'G' >= 0; cuts <= 0; the arc row >= 0) and a bound evaluated at a vector with a wrong-signed multiplier is counted (CgResult::sign_bad) and never used; … |
| `coarse_c` | `2000` |  | c' of the coarse Gibbs seed (12) |
| `decision_iters` | `0` |  | (safeguard v20, deterministic): the safeguard also stops after decision_iters CG iterations (0: off) |
| `decision_stall` | `50` |  |  |
| `decision_stall_tight` | `0` |  | decision_stall_tight > 0: the safeguard also stops after that many consecutive iterations with 0 <= z_RMP - T < decision_tight_rel T in which LB_Lagr has not increased (status safeguard, why "tight") |
| `decision_tight_rel` | `1e-9` |  |  |
| `decision_time` | `0` |  |  |
| `doi` | `"pairs+triples"` | none \| pairs \| pairs+triples | exchange columns: none \| pairs \| pairs+triples |
| `doi_m` | `50` |  | triples for the doi_m largest items |
| `doi_safe` | `true` | on \| off | only exchanges into types with d_j >= floor(c / w_j) (1 with a <= d) |
| `dp_budget` | `2e8` |  | exact cut / rule DP while Σ_l \|G_l\| 2^{w(l)} <= this |
| `early_node` | `"prune"` | tau \| prune | tree nodes: prune = no early stop |
| `early_stop` | `true` | on \| off | early stop |
| `early_tau` | `1e-3` |  |  |
| `entropic_cert` | `false` | on \| off | 4 before exact calls |
| `farkas` | `true` | on \| off | a converged RMP with artificials is infeasible only by a Farkas certificate (phase-I ray rounded to 2^52, exact pricing pass); otherwise its improving Farkas column is added (up to farkas_rounds) |
| `farkas_rounds` | `50` |  |  |
| `farkas_time` | `1.0` |  | time cap of one exact pass (s; was a 4000-node cap) |
| `gap_tol` | `1e-6` |  | optimal: z_RMP - LB <= gap_tol max(1, z_RMP) |
| `gibbs_seed` | `2000` |  | samples of the Gibbs seed |
| `graph_bits` | `12` |  | exact DP while the cutwidth <= this, lazy B&B above |
| `graph_harvest` | `1` |  | paths harvested per DAG pricing call (k best; 1, the |
| `graph_heur` | `true` | on \| off | knapsack-first pricing on G (columns kept iff paths of G); exact DAG pass last |
| `harvest` | `true` | on \| off | incumbent harvesting |
| `harvest_cap` | `20` |  |  |
| `init` | `"portfolio"` |  | ffd \| ss1 \| ss2 \| portfolio \| portfolio+gibbs \| portfolio+gibbs-coarse |
| `itemfix` | `true` | on \| off | Corollary 5 item test at the end of CG when UB - 1 - LB < 1 |
| `kbest_engine` | `"fknap"` |  | heuristic K-best lists: fknap \| combo |
| `kbest_states` | `20000` |  | effort cap of one heuristic K-best call |
| `kmax` | `30` |  | parameters |
| `lp` | `"highs"` | highs | the LP solver (HiGHS) |
| `lp_method` | `-1 (auto)` | auto \| primal \| dual | HiGHS simplex: auto (primal after column additions, dual after bound or row changes), primal, dual |
| `node_stop` | `"optimal"` | target \| optimal \| probe \| decision | while LB_node = UB - 1 < fixed + z_RMP (the unit the stop may lose is the prune); tau = the early stop at every node (target stop at nodes): target = at a tree node with an incumbent, CG stops (status "target") as soon as z_RMP <= T + 1e-9, T = UB - 1 - fixed, with no artificial in the RMP solution (then no bound of this node can reach T + 1); the node branches on the current RMP solution. … |
| `pair_bb_cap` | `20000` |  | node pricer: pair branch-and-bound nodes per call (effort cap, nuBar stays valid) |
| `pf_staged` | `false` | on \| off | FFD, BFD, subset-sum-ñ first, stop at UB = max(L1, L2), then |
| `pf_stop` | `true` | on \| off | unstaged order, stop at UB = max(L1, L2) kept (one thread) |
| `pf_variants` | `"measured"` | measured \| full \| fit | measured \| full |
| `polluted` | `"fknap"` | fknap \| bb | exact pricing at polluted nodes: fknap \| bb (fknap's B&B; A6) |
| `portfolio` | `"sequential"` | concurrent \| sequential | sequential \| concurrent (with the root CG, threads >= 2; A12) |
| `prec_delta` | `1e-5` |  |  |
| `prec_eps_force` | `0` |  |  |
| `prec_lp_tol` | `1e-10` |  |  |
| `prec_scale` | `256` |  |  |
| `precision` | `false` | on \| off | (precision of the decision stop): prec_mode at decision nodes, entered once 0 < δ = z_RMP - T < prec_delta: the LP's feasibility / optimality tolerances prec_lp_tol and its objective scaled by prec_scale (LpBackend::setPrecision; the LP is re-solved), and the column-acceptance threshold of every pricer ε_acc = min(eps, 0.1 δ / T) at each iteration with δ > 0 (prec_eps_force > 0: ε_acc fixed, … |
| `price_k` | `1` |  | (K1): columns per exact-load window DP call (root at σ = 0) and per type-split call (the R-DP's chunk-best completions of the best leaves on top of the split_k leaves); 1 = engine-ablation. The selection then takes max(kmax, price_k) |
| `pricing` | `"split"` |  | split (exact, 1 column) \| kbest (fknap K-best lists + split exact) |
| `rcfix` | `"remove"` | off \| mark \| remove | Corollary 5 column test after exact calls at pi: off \| mark \| remove |
| `seed` | `1` |  |  |
| `selection` | `"bestk"` |  | all \| bestk \| gibbs |
| `slack_budget` | `false` | on \| off | 3 /.3' at the root |
| `slack_mode` | `"auto"` | filter \| window \| full \| off \| auto | tree (Theorem 6): filter (sigma < 0 prune, pool window filter, dive prune) \| off |
| `space_graph_max` | `1e6` |  | price over G only while \|G\| (arcs) <= this; above, the full-pattern |
| `split_k` | `10` |  | columns per type-split pricing call (the k best K-subpatterns) |
| `split_nodes` | `5000000` |  | enumeration nodes per call (then the open subtrees' bounds: nuBar stays valid) |
| `stab` | `"wentges-wc"` |  | none \| wentges-wc \| wentges-lehmer \| entropic \| dumerle |
| `stop` | `"v13"` | v13 \| task11 | v13: \| task11: rules |
| `target_below` | `"off"` | off \| converge | A'.1 (the strict-below rule): target_below = converge: at a decision node, when the target condition z_RMP <= T holds with z_RMP < T - delta, delta = target_below_rel max(1, T), the target stop does not fire; CG continues to convergence under the standard node rules (pruned / gap / early stop / resolution, as node_stop = optimal) and the node branches on the converged solution (CgResult::below_T … |
| `target_below_rel` | `1e-6` |  |  |
| `target_min_price` | `0` |  | (arm F4b1): at a decision node the target stop is not taken before the node's LP has been priced target_min_price times (the first LP over the inherited columns, it_T = 1 with no pricing, gets that many pricing calls before the stop decides); a pricer that then converges with z_RMP <= T ends the CG at target. 0 = off |
| `test_art_noise` | `0` |  |  |
| `test_stop_iter` | `0` |  | noise test hooks: stop every CG as "converged" from iteration test_stop_iter on (0 off); one more artificial column on the first demanded row with cost -1 and upper bound test_art_noise (0 off), so the final RMP keeps it |

