// BranchPrice.h — branch-and-price for the cutting-stock master
//
//
// LBP(instance)
//   LB0 = max(L1, L2); UB0 = SS-portfolio (concurrent with the root CG when threads >= 2) -> pool
//   root CG (ColGen.h, node = nullptr); node bound LB_node = max(L1, L2, ceil(LB_Lagr - 1e-9))
//   queue = {root}: best bound, depth-first plunging, T workers (std::thread), shared UB / pool / queue
//   node: prune by the parent's bound; CG with the node pricer (pair rows, bounded columns, caps);
//         reduced-cost fixing; prune; integral -> UB; cover heuristic + dives (UB only); branch:
//         most fractional pair y_ij (pair-first), else the fractional column maximizing D (column
//         branch, the >= child first).
// The node bound is the rigorous one only (never ceil(z_RMP)). Fixed columns (column branch >=,
// dive prefixes) are removed from the LP: the node works on the residual demands d̄ with patterns
// a <= d̄ (an optimal solution with exact coverage exists, so restricting every subtree to
// exact-coverage solutions keeps one optimum on some path).
#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "lbp/ColGen.h"
#include "lbp/GraphPricer.h"
#include "lbp/Instance.h"

namespace lbp::bp {

// the xred log of a run (root block, node blocks, decision), shared with the solve of a reduced instance
struct XredSink {
  std::mutex mu;
  std::string text;
  bool nodeBlocks = false;
  void add(const std::string &s) { std::lock_guard<std::mutex> lk(mu); text += s; }
};

struct BpOptions {
  cg::CgOptions cg;                     // CG options of every node (root included)
  int threads = 1;                      // tree workers (deterministic: 1); the root portfolio uses them too
  bool deterministic = false;
  double time_limit = 600;
  long node_limit = 0;                  // 0 = none
  std::string branching = "pair";       // pair (pair-first, column fallback) | column
  bool count_branching = true;          // count rows z_ik for types with d > 1
  double theta = 1.0;                   // D(a) = theta log lambda_a + R_omega(a)
  std::string dive = "prefix";          // prefix ({1,.75,.5}) | lds (single column, B = 3) | off
  std::string dive_score = "D";         // D | lambda | L2
  int dive_nodes_root = 20;             // dive-node budget at the root / at other tree nodes
  int dive_nodes = 3;
  int lds_backtracks = 3;
  std::string cover_lp = "highs";       // backend of the cover MIP (HiGHS)
  std::string cover_mode = "lp";        // lp: LP relaxation rounded (default by the rule: 2 971 vs 2 969 non-trivial solved
                                        // at 600 s) | mip: the MIP with node / time limits (A13)
  double cover_time = 2.0;              // cover MIP limits at the root (2 s or 2000 nodes)
  long cover_nodes = 2000;
  double cover_time_node = 0.25;        // at the other tree nodes and dive nodes (choice: 2 s per node
  long cover_nodes_node = 200;          //     is the whole time budget of a Falkenauer T tree)
  int cover_max_cols = 5000;            // candidate columns of the cover MIP (lowest reduced cost first)
  double eta = 1e-2;                    // cover costs gamma_a = 1 - eta R(a) / |R_min|
  bool primal = true;                   // cover heuristic + dives (off: tests that exercise the tree only)
  double primal_share = 1e9;            // tree nodes: the primal side (cover + dives) runs at a node only while its CG
                                        // iterations (+ 20 per cover call) <= share x the tree's CG iterations
                                        // (deterministic work measure; default 1e9 = every node;
                                        // Hard28 60 s: 24 solved at every node, 14 / 15 at share 1 / 0.25)
  bool trivial_ub = false;              // tests: start from one bin per item (the portfolio's UB is ignored)
  std::string exch_tree = "unconstrained";   // exchange columns at nodes without pair rows / bounds | root
  double run_limit = 120;               // portfolio per-variant limit (s)
  int log = 0;                          // 1: one line per node on stderr
  std::string nodes_csv;                // one row per processed node (RESULTS_SCHEMA nodes.csv)
  // enumeration finish: after CG (and the primal side) at a node with
  // beta = UB - 1 - fixed - LB(y) <= enum_beta_max (y the best dual-feasible point of the node's CG), enumerate
  // E = {a in A_node : rc_y(a) <= beta} (enumknap, cap K_enum patterns, enum_time s) and solve the set-cover IP
  // over E (HiGHS, enum_ip_time s / enum_ip_nodes nodes): infeasible or optimal -> node finished
  std::string finish = "graph";         // graph: the graph finish (GraphFinish.h) | list: the enumeration finish
                                        // | off. Key enum_finish=on|off = list|off. graph is the default and runs only at
                                        // the root and at sigma = 0 nodes (finish = off at sigma > 0 nodes; Hard28 lost to
                                        // node IPs)
  // graph finish: at the root before CG when sigma = M1 (UB - 1) - W = 0 (Π = {w / M1}, exact integer graph,
  // equality rows), and at every node after CG when beta <= enum_beta_max (Π = {w / M1 in σ-mode, the Farley-scaled
  // RMP duals}, stop at gf_target kept item arcs); IP limits gf_ip_time at the root, gf_ip_time_node at nodes
  bool gf_root = true;
  long gf_target = 20000;               // 2e4
  double gf_ip_time = 10, gf_ip_time_node = 5;   // the root IP is a 10 s safeguard
  double gf_time = 60, gf_time_node = 10;   // kernel time limit of one finish (all members)
  // Z + the graph proof side after the root. off | slices (the Z tree and the proof side alternate in
  // honest slices slice0, 2 slice0, ... capped at slice_cap; every unit gets the slice deadline) | thread (ZG2: the tree and
  // the proof side on two threads, shared UB and G). The proof side runs only if |G| <= proof_gate (G = σ-graph ∩ the root
  // dual's member, item arcs); the tree prices on G once |G| (all arcs) <= cg.space_graph_max
  // the graph IP (root proof side and σ = 0 nodes on G): highs (the arc-flow MIP) | gcheck (the engine's
  // certified search on the same graph, same time limit; GCheck.h)
  std::string gip = "highs";
  // --preset sigma-branch (notes): decided at the root from the portfolio's UB. σ = 0: the A9-full
  // behaviour (full-pattern root and tree, finish off, no cuts / fixing / alternation) + the ZG proof side with gip =
  // preset_gip; σ > 0: the defaults without fixing (finish off, slack_mode auto, cover lp, search off, space full, cuts off)
  std::string preset = "off";
  std::string preset_gip = "highs";       // ZG with the HiGHS graph IP, re-checked by gcheck
  std::string zg = "off";               // off | slices | thread | ip
  double proof_gate = 3e6;
  double zg_ip_time = 20;               // thread mode: the forked graph IP's limit (slices: the slice's time)
  bool mip = true;                      // off: no HiGHS MIP anywhere (the cross-check of mip closures)
  // (gip_check = on, default): no status of HiGHS is a proof (Definition 1): a graph IP's "infeasible" verdict closes only
  // when the engine's certified search on the same graph (gcheck, GCheck.h) confirms it within the IP's time budget (certificate
  // gcheck); its feasible cover becomes an incumbent; otherwise no closure. Every other closure whose certificate would be "mip"
  // (the fixing rounds' IP, the root graph finish, the node finishes) is not taken. off: the released behaviour (certificate mip)
  bool gip_check = true;
  long gf_ip_max = 20000;               // no IP above this many arcs
  double gf_mem_gb = 8;                 // kernel memory cap per call
  long gf_presolve_max = 20000;         // HiGHS presolve on the arc-flow IP up to this many arcs (GraphFinish.h)
  std::string gf_ip_lp = "highs";       // backend of the graph IP (HiGHS)
  // the IP only on graphs of <= gf_target kept item arcs; at the root a larger graph is intersected
  // with the cut duals of gf_cut_time s of subset-row rounds (root non-IRUP signature only)
  // G6 follow-up (G2 configuration): the cut phase runs at the root and at every node with ceil LB = UB - 1 (and z_RMP within
  // 1e-3 of an integer), on the node's residual instance; a certified (52-bit) proof closes the node, else the cut duals are
  // a graph member; gf_cut_time at the root, gf_cut_time_node at nodes
  bool gf_cuts = true;
  double gf_cut_time = 60, gf_cut_time_node = 10;   // root cap 60 s (stall rule in RootCuts.h)
  bool gf_cuts_nodes = false;           // cuts at nodes off
  // the σ-graph IP before CG only when the compressed graph has <= gf_root_ip_max arcs, limit gf_root_ip_time
  long gf_root_ip_max = 20000;
  double gf_root_ip_time = 5;
  // sub-optimal-dual fixing: in the graph finish at the root (T = ceil(LB))
  // and at sigma = 0 nodes, after the members (σ, RMP dual, cut dual): up to fix_rounds rounds of fixingLP on the support S,
  // arc-wise intersection, closures (empty / coverage / arc-flow LP infeasible), the arc-flow IP once the kept graph has
  // <= gf_target item arcs (gf_ip_time at the root / gf_ip_time_node at nodes), else S <- the arc-flow LP's paths
  bool fix = true;
  double fix_eps = 1e-6;
  double fix_margin = 0.5;              // the LP of (P_S) targets T - fix_margin·eps (room for the exact certificate)
  std::string fix_weights = "uniform";  // lambda | uniform (decision 2026-10-11 after H1: with g = lambda the (D_S)
                                        // objective is T - d·pi - pi·e <= eps, so lambda weights fix almost nothing)
  double fix_budget = 0;                // root: total time of the fixing rounds (s; 0 = the remaining time) (H1' arm B: 300)
  int fix_rounds = 20;
  int fix_rounds_root = 1000;              // rounds at the root (0 = fix_rounds); H1' arm B: 1000 (the root budget fix_budget bounds them)
  double fix_shrink = 0.01;             // stop when |G| shrank by less than 1 % in a round
  double fix_time = 60, fix_time_node = 5;        // per fixingLP call
  double fix_lp_time = 120, fix_lp_time_node = 5; // the arc-flow LP over the kept graph
  long fix_lp_max = 3000000;            // no arc-flow LP above this many compressed arcs (then the pool fallback)
  bool fix_targeted = true;             // targeted variant
  int fix_targeted_arcs = 50;
  std::string fix_csv;                  // one row per fixing round (key fix_csv=FILE)
  // every mip closure is written as a residual CSP instance DIR/<instance>__<k>.txt (claim: no solution with
  // <= T bins) plus a row of DIR/<instance>__index.csv; the cross-check re-solves them with mip = off
  std::string mip_dump;
  double enum_beta_max = 0.05;
  long K_enum = 200000;
  double enum_time = 10;
  double enum_ip_time = 10;
  long enum_ip_nodes = 100000;
  bool compact_queue = true;            // queued nodes keep a compact parent basis, LP columns rebuilt from the pool

  bool fix_nodes = false;               // the fixing LP at tree nodes; off: sigma = 0 nodes keep only the graph
                                        // members (σ-graph, the node's Farley-scaled duals: two DP passes each), the closures and the
                                        // arc-flow IP up to gf_ip_max arcs
  bool cert_sigma0 = true;              // certificate tools (root cuts, fixing, graph IP) only at sigma = 0, the root included
                                        // (the root ran them whenever T = ceil(LB))
  std::string search = "alt";           // alt = at a sigma = 0 root, the primal and the proof search in alternating slices |
                                        // off = (root primal side, full-pattern master, then the proof tools)
  double slice = 10;                    // slice length (s), the primal side first (slice_growth = off)
  bool slice_growth = true;             // growing slices slice0, 2 slice0,... capped at slice_cap
  double slice0 = 1, slice_cap = 20;
  double root_share = 0;                // > 0: the root phase ends after this share of the time left after the root CG (J1 option 0.5)
  double gf_ip_time_primal = 10;        // the arc-flow IP of the primal side (forked)

  std::string space = "graph";          // graph: once the root holds a kept graph G, the root LP, the dives and the tree price over
                                        // the paths of G (GraphPricer) | full: (knapsack pricing; the B arm)
  std::string fixlp = "cg";             // the G-relative fixing LP: cg (column generation with the DAG pricer) | compact (potentials)
  int arc_tests = 20;                   // exact arc tests per round on the item arcs of largest fractional flow (0: off)
  long arc_test_max = 1000000;          // no arc tests above this many arcs of G (the LP has 2 |G| rows)
  double arc_test_time = 60;            // safeguard per arc-test LP (s)
  std::string arc_test_lp = "cg";       // cg: the dual form of, the LP over G with one unit of flow through the arc by
                                        // column generation with the DAG pricer (the compact LP did not finish in 120 s on 5.4e4
                                        // arcs); ipm | simplex: the compact LP (interior point without crossover / simplex)
  bool node_gfix = true;                // sigma = 0 tree nodes on G: rc arc fixing with the node's duals (two DP passes), closures,
                                        // the arc-flow IP when |G_node| <= gf_ip_max; the reduced graph goes to the plunge child
  bool dfs_dive = true;                 // the depth-first relax-and-fix dive on G (primal side of the alternation)
  int dfs_backtracks = 3;               // per level
  // subset-row cuts priced on G
  std::string cuts = "cap";             // cap: the root cut rounds (capacity-priced, before G) | root: cut rounds on G at the
                                        // root (proof side, after fixing stalls; kept in the tree) | tree: + at sigma = 0 nodes with
                                        // T = ceil(LB) (cut_node_rounds rounds, cut_node_time s) | off
  int cut_per_round = 100;
  int cut_node_rounds = 5;
  int cut_root_rounds = 1 << 30;        // root cut rounds on G at most (checks; default: until the stall rule / no violation)
  double cut_node_time = 5;
  double cut_stall_tol = 1e-10;
  // subset-row cuts priced by the type-split pricer (node_pricer = split): off | root (at a σ = 0
  // root with T = ceil(LB), after the root CG and its primal side, until the stall rule) | tree (root + at most cut_rounds_node rounds
  // at every σ = 0 decision node whose CG ended at target; children inherit the node's cuts) | nodes (tests: the node rounds only)
  std::string split_cuts = "off";
  // report: pricer timing at the first pricer_bench_nodes σ = 0 tree nodes (CSV file; node_pricer = split)
  std::string pricer_bench;
  long pricer_bench_nodes = 20;
  int cut_rounds_node = 3;
  // --threads 2 --split search: the primal and the proof search of the root alternation run concurrently, then the
  // tree with the requested workers (deterministic mode: unchanged, one thread)
  std::string split = "off";
  // J0: the pricer microbenchmark on the root's final G (the proof side alone: alt_primal = off), one CSV row per cut
  // count, then the run ends (status "bench")
  // tests: called with the root's kept graph and T each time it changes; ub_start > 0: the first incumbent has
  // this many bins (the portfolio's best packing, bins split until the count is reached; ignored if impossible)
  std::function<void(const cg::KeptGraph &, int64_t)> graph_hook;
  int64_t ub_start = 0;
  bool test_seed_singletons = false;    // tests: the root CG starts from singleton columns and the start packing only
  std::string j0_csv;
  bool alt_primal = true;
  int j0_reps = 5;
  double j0_ip_time = 60;
  double cut_round_time = 60;           // safeguard of one cut round in the alternation (a stuck pricing call)
  // G_σ: the root's σ-graph (full patterns with the root's caps), built once at a
  // σ = 0 root of the full-pattern tree when node_probe or node_pricer = sigma needs it, kept for the whole tree.
  // node_probe: at every branched tree node of a σ = 0 tree whose CG ended with z_RMP > T (T = UB - 1 - fixed), the CG is
  // continued on a private copy (own column pool, the node's final LP, exact 52-bit DAG pricing over G_σ every iteration, Farley
  // and Lagrangian bounds, no early / gap stop) for up to probe_iters iterations or probe_time s; logged per node (nodes.csv
  // probe_*); the node is then branched as before. The probe's time is not counted against the tree (the clock is shifted).
  bool node_probe = false;
  int probe_iters = 200;
  double probe_time = 30;
  // node_pricer: window = the node pricer (plain kernel + exact-load window DP at σ = 0) | sigma = at σ = 0 nodes
  // and dives one 52-bit longest-path pass over G_σ (GraphPricer), the plain kernel's full columns first | auto
  // | split: at σ = 0 nodes and dive nodes the type-split pricer
  // (SplitPricer.h; cg.split_k columns per call), no G_σ and no node masks
  std::string node_pricer = "window";
  int sigma_bits = 10;                  // rule bits of the DAG pass over G_σ (cutwidth); above, the lazy B&B
  // node-local reduced-cost fixing (with the node's Farley-scaled duals, β = T - LB): a bitset over G_σ's arcs, AND-ed
  // down the tree; a node prices over G_σ filtered by its mask when the mask keeps <= sigma_compact of the arcs (else over G_σ, a
  // valid superset); masks of queued nodes are dropped (worst bound first) above mask_cap_gb
  bool node_mask = true;
  double sigma_compact = 0.5;
  double mask_cap_gb = 2;
  // (which pricer at a node): node_pricer = auto: at every σ = 0 tree node and dive node, the
  // DAG pass over the node's σ pricing graph (G_σ compacted by its mask when the mask keeps <= sigma_compact, else G_σ) if
  // t_arc |G| < t_cell n c r, r = the mean number of window-DP runs per pricing call of the window-priced CGs of the tree so far
  // (1 before any call); else the window pricer, with the 52-bit pass over G_σ as the decision stop's certificate (as D).
  // t_arc / t_cell: one DAG pass over G_σ and one window DP timed at the root (pricer_tarc / pricer_tcell > 0: fixed values, s,
  // for reproducible runs and tests). Node masks are computed at window-priced σ = 0 nodes too (their exact passes' duals).
  double pricer_tarc = 0, pricer_tcell = 0;
  // the decision stop's safeguard. v18 = (stall 50; time cap 10 x the median node CG time, none before the
  // first node); v19 = stall decision_stall_tight (CgOptions) once z_RMP - T < 1e-9 T and LB has not increased, time cap
  // 10 x the median CG time of all tree nodes so far with a floor of decision_floor s, decision_first s before the first node
  std::string safeguard = "v18";
  double decision_floor = 2, decision_first = 30;
  // safeguard = v20 (deterministic): no time cap; an iteration cap of max(decision_floor_it, 10 x the median CG
  // iterations of the tree nodes so far), decision_first_it before the first node has finished (the stall rules stay)
  long decision_floor_it = 100, decision_first_it = 1000;
  // (a) vertex restarts at a σ = 0 root whose cover and first dive failed: the converged root
  // RMP re-solved with costs 1 + 1e-6 u (u uniform, seeded by cg.seed and the restart), no pricing, and a dive from the new vertex
  // with the root dive's budget, at most root_restarts times, until a packing; restart_test = on: the first root dive is skipped
  // (the test: the packing is found from another vertex). (b) the exact residual finish: at a σ = 0 dive node whose residual has
  // <= residual_exact items (with demand), the exact cover into T' full bins (ExactCover.h; residual_time s, residual_nodes search
  // nodes in deterministic mode instead of the time cap). (c) dive_nodes_sigma0 = off: no dives at σ = 0 tree nodes (the root keeps
  // its dives, σ > 0 nodes unchanged; the cover heuristic stays)
  int root_restarts = 0;
  bool restart_test = false;
  int residual_exact = 0;
  double residual_time = 0.5;
  long long residual_nodes = 2000000;
  bool dive_nodes_sigma0 = true;
  // pf_sigma0 = on: FFD and BFD first; when they give UB = L1 + 1 with σ = M1 (UB - 1) - W = 0 the SS variants are skipped
  bool pf_sigma0 = false;
  // A'.2: pf_skip_ss_c > 0: when c > pf_skip_ss_c the root portfolio runs FFD and BFD only
  // (BpResult::pf_c_cap, bp.csv pf_skipped = c-cap); the SS repack of dive residuals is unchanged. 0 = off
  double pf_skip_ss_c = 0;
  // A' (arm F4c): cover_tree = false (key cover_nodes = off): no cover heuristic at tree nodes (root and dive nodes
  // unchanged; the node's dives then start from the LP support)
  bool cover_tree = true;
  // A'.3: dive_beta_fixed = on: the dive budget at a tree node subtracts the node's fixed bins (Corollary 5,
  // β = UB - 1 - fixed - d̄·y); off (root-cut-loop): β = UB - 1 - d̄·y (valid, looser by `fixed`)
  bool dive_beta_fixed = false;
  // (--preset root-cut-loop = PC + the keys below; notes). cut_root_budget: the root cut loop ends when this share of the
  // time left after the root CG is used (0: none); cut_stall_rounds > 0: it ends after that many consecutive rounds ending at z_RMP <= T
  // cut_sizes: 3 (subset-row triples) | 345 (+ rank-1 cuts of size 4, 5);
  // dive_share_sigma0: dives at a σ = 0 tree node only while the tree's dive work (CG iterations of the primal side + 20 per cover call
  // since the tree started) <= share x the tree's CG iterations (deterministic; 1e9 = every node); root_pricer = sigma-k: root pricing
  // at a σ = 0 root by one longest-path pass over G_σ per iteration, up to root_k columns with distinct item sets (the best path through
  // each vertex), exact nuBar from the same pass; root_tau >= 0: the root CG's early-stop τ (the tree keeps its own rules);
  // strong_branch = k > 0: at a σ = 0 decision node ending at target, the k most fractional pairs are evaluated by their children's
  // decision CG and the pair with the most children pruned (then the largest lift) is branched on (pruned children are not created)
  double cut_root_budget = 0;
  int cut_stall_rounds = 0;
  int cut_sizes = 3;
  double dive_share_sigma0 = 1e9;
  std::string root_pricer = "default";
  int root_k = 30;
  double root_tau = -1;
  int strong_branch = 0;
  // Every key is a switch whose default
  // is engine-ablation's behaviour. The k-best pricing of is cg.price_k (ColGen.h).
  // / N3: cut_nodes = all (engine-ablation) | root-lift: cut rounds at tree nodes only if the root cut loop's last LP ended with z_RMP > T + 1e-6
  // (an ANI signature; on AI the cut LP stays at T, Proposition 18); bp.csv cut_nodes_enabled
  std::string cut_nodes = "all";
  // P1: rm_mip = on: at a σ = 0 root with UB = LB + 1 still open after the root CG, the cut loop, the first dive and the restarts, the
  // restricted-master exact cover over the pool's full columns (Σ_a a λ_a = d, λ integer, objective 0) as a forked HiGHS MIP with the
  // budget max(rm_mip_s, rm_mip_frac x the time left); a feasible point is a packing of UB - 1 bins (checked: exact cover, every bin <= c)
  bool rm_mip = false;
  double rm_mip_s = 10, rm_mip_frac = 0.1;
  // P2: pps = on: the perfect-packing search of (Pps.h) at the same roots: merge / shift moves on the (UB)-packings, the exact
  // re-cover of (N plus up to pps_k random full bins, at most pps_items items, pps_dfs_nodes search nodes), a re-cover every
  // pps_recover_every moves, at most pps_shift_cap shift moves without a merge, Luby restarts of pps_restart_unit moves; without the
  // interleaving (I1) it runs once before the tree for pps_budget seconds of its work clock
  bool pps = false;
  int pps_k = 4, pps_items = 60;
  long long pps_dfs_nodes = 200000;
  long pps_shift_cap = 200, pps_recover_every = 50, pps_restart_unit = 2000;
  double pps_budget = 30;
  // N1: cut_loop = engine-ablation | budget: no stall rule, the loop runs
  // to its budget — cut_root_budget of the time left after the root CG, raised to cut_root_budget_lift while the previous round lifted the
  // certified LB — or cut_root_rounds; cut_cleanup = on: a cut with a zero dual in two consecutive rounds leaves the LP for a pool whose
  // violated cuts re-enter at each separation (off: engine-ablation's rule, zero dual and slack > 1e-6 at one round); cut_sep45 = anchor (engine-ablation:
  // the 12 strongest co-occurring types per anchor) | complete: every 4- / 5-set made of an anchor and types that share a fractional
  // column with it, sep_work candidate sets per round at most (bp.csv cut_sep_capped)
  std::string cut_loop = "stall";
  double cut_root_budget_lift = 0.5;
  bool cut_cleanup = false;
  std::string cut_sep45 = "anchor";
  double sep_work = 1e7;
  // N2: cut_node_cap > 0: the tree inherits at most this many of the root's cuts, those with the largest |dual| at the root's final
  // cut LP (dropping cuts is a relaxation: valid); 0 = all (engine-ablation)
  int cut_node_cap = 0;
  // I1: interleave = on: after the root phase, when the root is open with UB = LB + 1 at σ = 0, the primal engine (PPS) and the tree
  // alternate in honest slices on a deterministic work clock (Pps.h / of the spec: the tree's CG iterations and the engine's word
  // operations converted to model seconds), growing slice0_work, 2 slice0_work, ... capped at slice_cap_work model seconds, 50 / 50;
  // with threads >= 2 (not deterministic) the engine is a thread of its own next to the tree workers (no slices)
  bool interleave = false;
  double slice0_work = 1.0, slice_cap_work = 20.0;
  long test_il_stop = 0;   // tests: the interleave loop ends after this many tree slices, as when the deadline passes
  // exchange reductions at σ = 0. xred = off (engine) | root: after the portfolio, at a σ = 0 root
  // (UB = L + 1, W = L M1), X0-X4 to a fixpoint (caps xred_work word operations, xred_s seconds; < 0: min(60, 10 % of the limit)), then
  // the residual decided by the exact-cover DFS when |R| <= xred_kernel (no node cap), else the solver on the reduced instance (L - fixed
  // bins of load M1; its packing expanded and checked) | root+nodes: + X0, X3, X4 at every σ = 0 tree node (the node's apart rules in the
  // completion tests; X1 / X2 never under branching rules), capped by xred_node_work per node. xred_log = DIR: DIR/xred_<inst>.log (the
  // certificate, checked by XCheck.h at the end of the run). xred_only: the presolve (and the DFS) only, no column generation
  std::string xred = "off";
  double xred_work = 1e9, xred_s = -1, xred_node_work = 1e8;
  int xred_kernel = 60;
  // ): the residual exact-cover DFS is capped at xred_dfs_s seconds (< 0: min(30 s, 5 % of the limit); 0: no cap,
  // the spec's run to completion, used in E1); a capped DFS leaves the residual undecided and the solver runs on the reduced instance (it has
  // a perfect packing iff the original has). xred_dfs_nodes > 0: a node cap as well (tests: deterministic)
  double xred_dfs_s = -1;
  long long xred_dfs_nodes = 0;
  // xsearch = on (default): the residual (any size) is decided by xsearch (Xred.h: X0-X4 at every node, MRV branching on
  // the item with the fewest completions, Zobrist memo), capped at xsearch_s (16.888 s, below) and xsearch_nodes; a
  // capped search leaves the residual to the solver on the reduced instance. off: the plain DFS above
  bool xsearch = true;
  // xsearch_s = min(60, max) = min(60, max(10,
  // 2 x 8.444)) = 16.888 s (< 0: min(60 s, 10 % of the limit), the E1b / E1c rule)
  double xsearch_s = 16.888;
  long long xsearch_nodes = 1000000;
  // tools-after-portfolio: xsearch_slice0 > 0: xsearch runs in two slices — xsearch_slice0 s at the σ = 0 root before the column
  // generation, the rest of xsearch_s after the root phase (CG, cuts, dives, restarts) when the root is still open at σ = 0 (UB = LB + 1).
  // The second slice RESTARTS the search from the same residual (deterministic: the same nodes in the same order, then further); it
  // does not resume slice 0's stack. 0 = one slice (tools-one-slice)
  double xsearch_slice0 = 0;
  // internal (the reduced-instance solve): the late slice, run by the outer solver on its residual when the inner's root phase ends open;
  // returns 1 (a packing: binsW = the residual's bins by weight), 2 (no packing, certified by the trace in the outer log), 0 (capped)
  std::function<int(std::vector<std::vector<int64_t>> &)> xsearch_late_fn;
  bool xsearch_blocker = true;   // blocker branching in xsearch (off: fewest-completions branching only)
  bool xsearch_diag = false;     // E1d: the first-descent diagnostics (bp.csv xd_* columns)
  std::string xred_log;
  bool xred_only = false;
  // (xcheck_gate = on, default): the perfect-packing tools' certificate (the xred log: reductions, the search tree, the decision)
  // must pass the independent checker (XCheck.h) for the run to report optimal: xsearch's memo identifies failed residuals by hashes only,
  // and only xcheck compares them in full (Definition 1(iv): the chain re-verified by independent code); a failure leaves the run
  // uncertified (status xcheck-fail, LB without the tools). off: the released behaviour (XCHECK FAIL is printed, the status stays).
  // test_xcheck_corrupt (tests): one bogus line is appended to the text the in-run check reads, so that it fails
  bool xcheck_gate = true;
  bool test_xcheck_corrupt = false;
  bool xred_inner = false;   // internal: the solve of a reduced instance (no root presolve of its own)
  std::shared_ptr<XredSink> xred_sink;   // internal: the log the reduced instance's node blocks go to
  // bd = on: backdoor peeling at a σ = 0 root on the presolve's
  // residual when the presolve and xsearch's slice 0 leave the instance open, budget bd_s (< 0: min(30 s, 5 % of the limit)); a packing found
  // closes the instance (closure xred-backdoor, the packing checked bin by bin on the original items and by xcheck); else the run goes on as
  // tools-after-portfolio. bd_kernel (κ), bd_beam, bd_maxD, bd_maxconf, bd_maxcand, bd_rollout, bd_rollout_k, bd_rollout_depth, bd_rollout_singles,
  // bd_finish_s: Backdoor.h. bd_only: the presolve and the backdoor only (no xsearch, no column generation). bd_log = DIR:
  // DIR/bd_<inst>.txt (the search lines and the root candidates)
  std::string bd = "off";
  double bd_s = -1, bd_finish_s = 5;
  int bd_kernel = 60, bd_beam = 5, bd_maxD = 8, bd_maxconf = 12, bd_maxcand = 150, bd_rollout_k = 5, bd_rollout_depth = 1, bd_rollout_singles = 5;
  bool bd_rollout = true, bd_only = false;
  std::string bd_log;
  // pf_sigma0_first = on: FFD and BFD first; when they give UB = L1 + 1 with σ = M1 (UB - 1) - W = 0, the presolve, xsearch's slice 0
  // and the backdoor run before the rest of the portfolio, which runs only if the instance is still open (then the run goes on as tools-after-portfolio)
  bool pf_sigma0_first = false;
  // price_k_dive = 1: the dive nodes price with price_k = 1 and the cover heuristic's MIP leaves out the
  // pool columns that entered only as k-best extras; 0 = price_k everywhere (engine)
  int price_k_dive = 0;
  // per-run logs (empty: off) — root_iters.csv (one row per root CG iteration), cuts.csv (one row per cut round, root and
  // nodes), events.csv (t, UB, LB, source: every change of the global bounds)
  std::string root_iters_csv, cuts_csv, events_csv;
  // one pricing call in check_every at a σ = 0 node is re-priced by an independent pricer (split / DAG vs the window
  // pricer; Lemma 17, Lemma 15); 0 = off
  long check_every = 1000;
  // tests: called for every node verdict of the probe (what = "probe-<status>") and of the decision stop, with the
  // node's residual problem (demands, caps, branching rows with residual rhs, bounded columns, T = UB - 1 - fixed)
  struct NodeCheck {
    std::string what;
    std::vector<int64_t> rhs, cap;
    std::vector<cg::PairRow> rows;
    std::vector<cg::BoundedCol> bounded;
    int64_t T = 0, m1 = 0;
    double z = 0, lb = 0;
  };
  std::function<void(const NodeCheck &)> node_hook;
  // tests: called for every dive context of a tree node with (UB, the node's fixed bins, d̄·y, the budget β)
  std::function<void(int64_t, int64_t, double, double)> dive_hook;
  bool set(const std::string &key, const std::string &value);   // bp-level keys; else forwarded to cg
  // keys given on the command line (main.cpp, after --set preset=...): the run-time preset keys (σ = 0 / σ > 0 lists of
  // --preset sigma-branch*) do not override them (ablation switches such as zg=off)
  std::set<std::string> user_keys;
};

struct BpResult {
  std::string status = "error";         // optimal | timeout | nodelimit | error
  int64_t ub = -1, lb = -1;
  std::vector<std::vector<int32_t>> solution;   // the incumbent's bins (dense)
  double time = 0, t_root = 0, t_primal = 0, t_tree_cg = 0;
  // root
  cg::InitData init;
  cg::CgResult root;
  int64_t ub_root_portfolio = -1, lb_root = -1, ub_root = -1;   // ub_root: after the root's cover + dives
  bool root_closed = false;
  std::string root_closed_by;           // bound (LB_root >= UB0) | primal (cover / dives reach LB_root) | ""
  // tree
  long nodes = 0, polluted_nodes = 0, pair_branches = 0, count_branches = 0, column_branches = 0, integral_nodes = 0, pruned_nodes = 0;
  long dives = 0, dive_nodes = 0, dive_prunes_budget = 0, dive_prunes_slack = 0, dive_improvements = 0;
  long cover_calls = 0, cover_improvements = 0, cover_mip = 0, cover_greedy = 0, primal_skipped = 0;
  // enumeration finish: kernel runs, nodes finished, cap / time hits, IP limits, incumbents found, max |E|
  long enum_calls = 0, enum_closed = 0, enum_capped = 0, enum_ip_limit = 0, enum_improvements = 0, enum_max = 0, enum_cache_hits = 0;
  double t_enum = 0, t_cover = 0, t_dives = 0;
  std::string enum_root_verdict;        // at the root node after CG (list or graph finish): skip-<reason> | empty | infeasible | optimal |
                                        // cap | limit | limit-inc | ip-size; enum_root_size = |E| (list) / kept item arcs (graph)
  // graph finish: calls (nodes, the root after CG included), nodes closed, graph cap / time hits, IP limits and
  // size skips, incumbents found, largest kept item-arc count, times; the root before CG (sigma = 0): verdict, kept item arcs,
  // compressed vertices / arcs, times
  long gf_calls = 0, gf_closed = 0, gf_capped = 0, gf_ip_limit = 0, gf_ip_size = 0, gf_improvements = 0;
  int64_t gf_max_arcs = 0;
  double t_gf_graph = 0, t_gf_ip = 0;
  std::string gf_root_verdict;          // skip-<reason> | infeasible | optimal | limit-inc | limit | ip-size | cap | empty
  int64_t gf_root_arcs = -1, gf_root_vertices = -1, gf_root_carcs = -1, gf_root_sigma = -1;
  double gf_root_t_graph = 0, gf_root_t_ip = 0;
  std::string gf_root_sizes, gf_node_root_sizes;   // kept item arcs per member: before CG (sigma) / the root node after CG
  double gf_cuts_lb = -1, t_gf_cuts = 0;           // the root's cut rounds (graph finish): best bound, time, cuts, rounds, status
  long gf_cuts_added = -1, gf_cuts_rounds = -1;
  std::string gf_cuts_status;
  long cut_nodes = 0, cut_node_proofs = 0;           // the cut phase at tree nodes (root excluded): runs, certified closures, time
  double t_cut_nodes = 0;
  // sub-optimal-dual fixing: runs, closures by kind, IP outcomes, other verdicts, rounds, times; the root's run
  long fix_calls = 0, fix_closed_empty = 0, fix_closed_coverage = 0, fix_closed_lp = 0, fix_ip_infeasible = 0, fix_ip_optimal = 0,
       fix_ip_packing = 0, fix_ip_limit = 0, fix_too_large = 0, fix_infeasible_dual = 0, fix_errors = 0, fix_rounds_total = 0;
  double t_fix_lp = 0, t_fix_graph = 0, t_fix_arclp = 0, t_fix_ip = 0;
  std::string fix_root_verdict;         // closed-<kind> | ip-infeasible | ip-packing | ip-limit | too-large | infeasible-dual | error
  int fix_root_rounds = -1;
  int64_t fix_root_arcs_members = -1, fix_root_arcs_final = -1;
  double fix_root_t_lp = 0, fix_root_t_graph = 0, fix_root_t_arclp = 0, fix_root_t_ip = 0;
  double enum_root_beta = -1, enum_root_t_kernel = 0, enum_root_t_ip = 0;
  long enum_root_size = -1;
  long max_queue = 0, rebuilt_nodes = 0;
  // the root alternation — slices per side, time per side, units, progress-less pairs, how it ended
  // (proof | primal | exhausted | stalled | share | timeout | -), and the root's time split
  long alt_slices_primal = 0, alt_slices_proof = 0, alt_units_primal = 0, alt_units_proof = 0;
  double t_alt_primal = 0, t_alt_proof = 0, t_alt = 0;
  std::string alt_end;
  double t_root_cuts = 0, t_root_fix = 0, t_root_build = 0, t_root_ip = 0, t_root_dives = 0;
  // kept item arcs of the root's graph — the full knapsack graph (analytic), the σ-graph, after the members, final
  int64_t g_arcs_full = -1, g_arcs_sigma = -1, g_arcs_members = -1, g_arcs_final = -1;
  // the search on G — root LP over G (solves, z, iterations, time), fixing rounds on G (rounds, time, arcs removed,
  // infeasible duals), arc tests (tested, removed, time), DFS dive (nodes, max depth, backtracks, time), tree nodes on G
  // (rc fixing calls, closures, arcs removed, IPs, IP closures), pricing time / calls on G and by the knapsack pricer
  long g_lp_safeguard = 0;              // LP-over-G solves stopped by the 120 s safeguard (resumed)
  long g_lp_solves = 0, g_lp_iters = 0, g_fix_rounds = 0, g_fix_infeasible = 0, g_arc_tested = 0, g_arc_removed = 0;
  double g_lp_z = -1, t_g_lp = 0, t_g_fix = 0, t_g_arc = 0;
  int64_t g_fix_removed = 0, g_arc_removed_arcs = 0;
  long dfs_nodes = 0, dfs_max_depth = 0, dfs_backtracks = 0, dfs_restarts = 0;
  double t_dfs = 0;
  long node_gfix = 0, node_gfix_closed = 0, node_gip = 0, node_gip_closed = 0;
  int64_t node_gfix_removed = 0;
  long long price_g_calls = 0, price_k_calls = 0;   // CG iterations on G / in the full space (pricing time per iteration)
  long long dag_calls = 0, g_heur_calls = 0, g_heur_hits = 0;   // exact DAG passes; knapsack-first calls / hits on G
  double t_dag = 0;
  // diagnostics: z_G - T at the end of the root phase (the full-pattern master's z - T without G) and at the last
  // node CG, item arcs with fractional flow at the root, node time (total and split: pricing, LP, fixing filter / graph
  // finish, node cut rounds, cover + dives)
  double diag_zg_root_gap = -1e300, diag_last_gap = -1e300;
  long diag_frac_arcs = -1;
  double diag_node_t_total = 0, diag_node_t_pricing = 0, diag_node_t_lp = 0, diag_node_t_fix = 0, diag_node_t_cuts = 0, diag_node_t_dives = 0;
  // the certificate of every closure. root_cert: packing | bound | farkas | integer |
  // mip | tree (closed in the tree); node closures by certificate; unresolved nodes (no certificate, nothing to branch on)
  std::string root_cert;
  long long cert_packing = 0, cert_bound = 0, cert_farkas = 0, cert_integer = 0, cert_mip = 0;
  long long unresolved_nodes = 0, art_left_nodes = 0;
  std::string unresolved_why;
  long long farkas_calls = 0, farkas_certified = 0, farkas_cols = 0;
  double t_farkas = 0;
  std::map<std::string, long> farkas_reasons;   // outcome of every Farkas test (farkas_why column: reason:count|...)
  // ZG
  long gcheck_calls = 0, gcheck_infeasible = 0, gcheck_feasible = 0, gcheck_limit = 0;   // gip = gcheck
  double t_gcheck = 0;
  long long cert_gcheck = 0;            // node closures by gcheck (certified bound / Farkas on G)
  long gip_dumps = 0;                   // graph-IP closures dumped with their graph (mip_dump: <instance>__g<k>.gc)
  std::string zg_mode = "off";          // zg after the preset
  std::string preset_gip_used = "-";   // the graph IP actually used (gip after the preset)
  std::string preset_branch;             // sigma0 | sigma+ (preset sigma-branch)
  std::string zg_gate;                  // on | over (|G| > proof_gate) | sigma (sigma != 0) | none (no proof side)
  int64_t zg_gate_arcs = -1;            // |G| (item arcs) at the gate
  double slice_overrun_max = 0;         // the largest overrun of a proof slice past its deadline (s)
  double tree_overrun_max = 0;          // tree slices end at node boundaries: the largest overrun of a tree slice (s)
  int zg_worker2 = 0;                   // ZG2: 1 when the proof thread became a second tree worker
  double t_zg_worker2 = 0;
  double t_zg_tree = 0, t_zg_proof = 0;
  long zg_slices_tree = 0, zg_slices_proof = 0, zg_units_proof = 0, zg_preempted = 0;
  int64_t zg_switch_arcs = -1;          // |G| (all arcs) when the tree switched to pricing on G
  double zg_switch_t = -1;
  std::string zg_end;                   // tree | proof | timeout | exhausted (the proof side finished first)
  long long gfilter_exact = 0;          // fix: exact passes over G after the filter dropped every improving column
  long long cg_iters_gfilter = 0;       // CG iterations priced by the knapsack with the G filter (|G| > space_graph_max)
  double t_price_gfilter = 0;
  double t_price_g = 0, t_price_k = 0;
  int g_max_cutwidth = 0, g_max_bits = 0;
  double g_sum_cutwidth = 0, g_sum_mean_cutwidth = 0;
  long long g_bb_nodes = 0, g_bb_capped = 0;
  // cuts on G — rounds, cuts added, active at the end, LP rise, proofs at the root / at nodes, node rounds, time
  long gc_rounds = 0, gc_added = 0, gc_active = 0, gc_node_rounds = 0, gc_node_proofs = 0, gc_node_calls = 0;
  double gc_z_first = -1, gc_z_last = -1, t_gc = 0, t_gc_nodes = 0;
  std::string gc_status;
  long lp_infeasible_nodes = 0;
  // (node_stop = target): tree CGs stopped by the target rule, nodes re-queued after an integral target-stopped
  // RMP solution improved the incumbent
  long long target_stops = 0, target_requeued = 0;
 // (node_stop = decision): tree CGs in decision mode by outcome (pruned = certified prune, target = z_RMP <= T,
  // safeguard, resolution = converged above T without a 52-bit certificate, other), 52-bit certification passes / their columns / time
  long dec_nodes = 0, dec_pruned = 0, dec_target = 0, dec_safeguard = 0, dec_resolution = 0, dec_other = 0, cert52_calls = 0, cert52_cols = 0;
  double t_cert52 = 0;
 // (node_pricer = auto): t_arc, t_cell (s; measured at the root or fixed), tree nodes / dive nodes priced by the DAG pass
  // or the window pricer, the dive nodes' CG time by pricer, window-DP runs and pricing calls of the window-priced CGs (r)
  double pricer_tarc = -1, pricer_tcell = -1, t_dive_sigma = 0, t_dive_window = 0;
  long auto_sigma_nodes = 0, auto_window_nodes = 0, auto_dive_sigma = 0, auto_dive_window = 0;
  long long win_dp_runs = 0, win_calls = 0;
  // (precision mode): decision CGs that entered it, their outcomes, iterations in precision mode, LP tolerances /
  // objective scale accepted by the backend; safeguard stops by cause (stall 50, tight stall 20, time cap)
  long prec_nodes = 0, prec_pruned = 0, prec_target = 0, prec_safeguard = 0, prec_resolution = 0, prec_other = 0, prec_iters = 0, prec_lp = 0;
  long dec_sg_stall = 0, dec_sg_tight = 0, dec_sg_time = 0, dec_sg_iters = 0;
  // vertex restarts run, the restart that found the packing (-1: none; 0: the first dive), distinct vertices, time;
  // exact residual finishes (calls, packings found, residuals proven infeasible, limits, time); σ = 0 tree nodes without dives;
  // portfolio: SS variants skipped at σ = 0 (1), the variants run
  long restarts = 0, restart_distinct = 0;
  int restart_found = -1;
  double t_restarts = 0;
  long resid_calls = 0, resid_found = 0, resid_infeasible = 0, resid_limit = 0;
  double t_resid = 0;
  long dive_sigma0_skipped = 0;
  int pf_sigma0_skip = 0;
  // (node_pricer = split): tree nodes / dive nodes priced by the type-split pricer, σ = 0 nodes with bounded columns left to
  // the window pricer; the pricer's calls, enumeration nodes, capped calls, calls with prod(cap_K + 1) > 4e6, columns, max / Σ |K|, times
  long split_tree_nodes = 0, split_dive_nodes = 0, split_fallback = 0;
  // root cut rounds (rounds, cuts added, cuts active at the end, outcome, LB - T after them, time, proof), node cut rounds
  // (nodes, rounds, cuts added, prunes, time, outcomes of the last rounds), the largest cut set of an LP
  long cut_root_rounds = 0, cut_root_added = 0, cut_root_active = 0, cut_node_calls = 0, cut_node_rounds = 0, cut_node_added = 0, cut_node_prunes = 0;
  long cut_max_active = 0;
  int cut_root_proof = 0;
  std::string cut_root_status = "-";
  double cut_root_lift = std::numeric_limits<double>::quiet_NaN(), t_cut_root = 0, t_cut_node = 0;
  std::map<std::string, long> cut_node_outcomes;
  long long split_calls = 0, split_enum_nodes = 0, split_capped = 0, split_bigK = 0, split_cols = 0;
  int split_maxK = 0;
  double split_sumK = 0, t_split = 0, t_split_dp = 0, t_split_enum = 0;
  long closures_capped = 0;
  long closures_fallback = 0;           // closures whose certified bound came from the exact pass after a capped call
  long long split_fb_calls = 0, split_fb_kdp = 0, split_fb_bb = 0, split_fb_timeout = 0;   // exact passes after capped calls
  double t_split_fb = 0;             // closures (CG prunes, cut prunes, root cut proofs) whose certified bound came from a
                                        // capped split call (valid: the open subtrees' bound; counted)
 // nodes priced on G_σ, on a compacted G_σ, filter time; masks computed, Σ kept share, closures by the mask
  // (empty / coverage), masks evicted (queued nodes) / not stored (cap), mask time, peak mask MB
  long sg_nodes = 0, sg_compacted = 0, mask_calls = 0, mask_closed = 0, mask_evicted = 0, mask_dropped = 0;
  double t_sg_filter = 0, mask_share_sum = 0, t_mask = 0, mask_peak_mb = 0;
 // G_σ (status ok | none | limit | extract | empty | -), item arcs, all arcs, vertices, MB, build time (s)
  std::string sg_status = "-";
  int64_t sg_item_arcs = -1, sg_arcs = -1, sg_vertices = -1;
  double sg_mb = 0, t_sg_build = 0;
  // node probe: probed nodes; outcomes (prunable = certified LB > T; below = z_RMP <= T reached; converged = no improving
  // column with LB <= T; iters / time = the caps); total probe time (not counted in time_s)
  long probe_nodes = 0, probe_prunable = 0, probe_below = 0, probe_converged = 0, probe_iters_cap = 0, probe_time_cap = 0, probe_other = 0;
  double t_probe = 0;
  int slack_auto = 0;                   // slack_mode = auto: 1 = the tree switched to full-pattern mode (sigma = 0 at an open root)
  int64_t slack_auto_sigma = -1;        // sigma = M1 (UB - 1) - W after the root's primal side (-1: not evaluated)
  double t_root_full = 0;               // the full-pattern budget root (auto) // nodes pruned because their converged LP keeps artificial columns // largest queue; queued nodes whose LP was rebuilt from the pool
  // cuts separated by size (3 / 4 / 5) at the root and at nodes, separation time; strong branching (nodes, child CGs,
  // children pruned, time); the tree's dive work at σ = 0 nodes and the dives skipped by the share
  long cut_root_sep[3] = {0, 0, 0}, cut_node_sep[3] = {0, 0, 0};
  double t_cut_sep = 0;
  long sb_nodes = 0, sb_cgs = 0, sb_pruned = 0;
  double t_sb = 0;
  long dive_share_skipped = 0;
  long tmp_nodes = 0, tmp_changed = 0;         // tree nodes whose target stop was deferred by target_min_price; of them, those
                                               // where the pricing added columns or the CG did not end at target
  long dec_item_prunes = 0;                   // decision prunes by the item test (Corollary 5), not by LB > T
  long below_T_nodes = 0, below_T_iters = 0;   // decision nodes where the strict-below rule fired; their extra CG iterations
  int pf_c_cap = 0;                            // the SS variants skipped by pf_skip_ss_c (c > the cap)
  // the extra bp.csv columns (name -> value; main.cpp prints them in the fixed order of kT21Cols) and the root's
  // converged duals over the items (π*, before cuts) and the duals of root iterations 1, 10, 100 (the ensemble pass of main.cpp)
  std::map<std::string, std::string> x21;
  std::vector<double> pi_star;
  std::vector<std::vector<double>> pi_iter;   // iterations 1, 10, 100 (when reached)
  std::vector<long> pi_iter_at;
  double z_lp_root = -1;                      // the root LP value when the root CG converged (else -1)
  std::vector<std::vector<int32_t>> root_support;   // the converged root LP's support (dense patterns) and values (check)
  std::vector<double> root_lam;
  long primal_iters = 0, tree_iters = 0, pair_capped = 0;
  long cg_iters_total = 0, cols_total = 0, fknap_calls = 0, fknap_max_node = 0, max_depth = 0;
  long items_fixed = 0, cols_fixed = 0, warm_starts = 0, cold_starts = 0, exact_calls_total = 0;
  long long dp_passes = 0, certificates = 0;
  size_t pool_size = 0;
  bool solution_valid = false;
};

BpResult solve(const Instance &, const BpOptions &);

// (Corollary 5): the reduced-cost budget of the dives at a node with `fixedBins` fixed bins, incumbent `ub` and dual bound
// d̄·y of its residual (y dual feasible): an improving solution of the node uses columns with Σ c̄_y <= β = UB - 1 - fixed - d̄·y
inline double diveBeta(int64_t ub, int64_t fixedBins, double dualLb) {
  return static_cast<double>(ub) - 1.0 - static_cast<double>(fixedBins) - dualLb;
}

// Enumeration finish, the two steps used at a node.
// enumeratePatterns: E = {a : a <= cap, w·a <= c, the node's Ryan-Foster rules (pair rows: 'L' with rhs 0 = apart,
// 'G' with rhs >= 1 on two types of rhs 1 = together; count rows 'L' with rhs 0 cap a_i <= k - 1), a not forbidden,
// M1 - load(a) <= sigma (when M1 > 0), rc_y(a) = 1 - y·a - Σ_rows y_r [a in row r] <= beta} for a dual-feasible
// y over [items | rows]; enumknap on floor(2^30 y) with the row duals as ceil(2^30 y_r) terms at the threshold
// floor(2^30 (1 - beta)) - N_max (a superset, scaling lemma), filtered by the exact reduced cost (+1e-9).
// status: ok | cap (more than K patterns) | limit (time) | clip (|y| > 1024) | error.
struct EnumInput {
  std::vector<double> y;                 // n + rows
  std::vector<cg::PairRow> rows;         // residual rhs
  std::vector<int64_t> rhs, cap;         // residual demands, caps (n)
  double beta = 0;
  int64_t sigma = std::numeric_limits<int64_t>::max(), M1 = 0;
  std::vector<std::vector<int32_t>> forbidden;
  long K = 200000;
  double time = 10;
  std::function<void(const std::vector<int32_t> &)> sink;   // set: patterns of E are passed here, not stored (root-face)
  // exact integer mode: when p_int is set (n), E = {a: p_int·a >= thr_int}
  // in integers (no scaling; y, beta and rows are ignored, the cap, forbidden and slack filters still apply)
  std::vector<int64_t> p_int;
  int64_t thr_int = 0;
};
struct EnumSet {
  std::string status = "error";
  std::vector<std::vector<int32_t>> pats;   // dense, the kernel's order
  int64_t kernelCount = 0;
  int64_t kept = 0;                         // |E| (also with a sink)
  uint64_t nodes = 0;
  bool dp = false;
};
EnumSet enumeratePatterns(const Instance &, const EnumInput &);
// coverIp: min Σ λ_a s.t. Σ_a a λ_a >= rhs, Σ λ_a <= T, 0 <= λ_a <= min_i floor(rhs_i / a_i) integer (HiGHS MIP).
// verdict: infeasible | optimal (bins = an optimal cover, over-coverage not trimmed; obj its size) | limit-inc
// (a feasible cover at the limit) | limit. "optimal" is reported only below 5000 bins (HiGHS relative gap 1e-4).
struct CoverIpResult {
  std::string verdict = "limit";
  double obj = -1;
  std::vector<std::vector<int32_t>> bins;
};
CoverIpResult coverIp(const Instance &, const std::vector<std::vector<int32_t>> &pats, const std::vector<int64_t> &rhs, int64_t T,
                      long nodeLimit, double timeLimit);

// a packing (bins as dense count vectors) covers d and every bin fits
bool validSolution(const Instance &, const std::vector<std::vector<int32_t>> &bins);

// a node's Wentges centre over [items | rows | cuts] from its parent's final duals pd over [items | parentRows | parentCuts]
// by row identity (0 for the node's new rows and cuts)
std::vector<double> childCentre(size_t n, const std::vector<double> &pd, const std::vector<cg::PairRow> &parentRows,
                                const std::vector<cg::SrRow> &parentCuts, const std::vector<cg::PairRow> &rows,
                                const std::vector<cg::SrRow> &cuts);

}  // namespace lbp::bp
