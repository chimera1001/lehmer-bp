// ColGen.h — column generation engine for the cutting-stock master
// . Root node in; the node hooks (residual demands, pair rows, column
// bounds / forbidden set, count caps, warm start, parent centre) were added in
// see NodeSpec.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "lbp/ColumnPool.h"
#include "lbp/Instance.h"

namespace lbp::cg {

// Everything computed once per instance before CG: bounds and the default
// portfolio's patterns (with the runs that produced them), so that the arms of
// the experiment share it (`lbp cg-init`).
struct InitData {
  int64_t l1 = 0, l2 = 0, lbleh1 = 0;          // LB_Leh at s = 1 only (not used as a bound, decision 2026-10-06)
  int64_t ub = -1, ub_ffd = -1, ub_ss1 = -1, ub_ss2 = -1, ub_ssinf = -1;
  std::vector<std::string> runs;               // portfolio run names (bit k of a mask = run k)
  std::vector<std::pair<uint32_t, std::vector<int32_t>>> patterns;   // (run mask, dense count vector)
  double t_portfolio = 0, t_bounds = 0;
  // per run: wall seconds and bins (-1: not finished / n.a.)
  std::vector<double> run_t;
  std::vector<int64_t> run_ub;
  std::vector<std::vector<int32_t>> best_bins;   // the best run's packing (not saved to the init file)
  std::vector<std::vector<std::vector<int32_t>>> ub_bins;   // the other runs' packings attaining ub (PPS seeds; not saved)
  bool save(const std::string &path) const;     // format "lbp-init 2" (load also reads version 1)
  bool load(const std::string &path, size_t n);
};
// variants: "full" = heur:defaultVariants(), "measured" = the default after
// the drop rule (heur:measuredVariants())
// staged: the portfolio stops when UB = max(L1, L2) (heur:runPortfolio stopAt); stop without staged
// unstaged order, still stopping at UB = max(L1, L2) (one thread)
InitData computeInit(const Instance &, double run_limit, int threads, const std::string &variants = "measured", bool staged = true,
                     bool stop = false);

// The portfolio running concurrently with the root CG: the root starts from FFD's
// bins (computeInitFfd) while the other variants run on threads - 1 OpenMP threads of a
// background std::thread; the engine merges them (UB, patterns, per-run times) when done.
struct AsyncPortfolio {
  std::thread th;
  std::atomic<bool> done{false};
  InitData result;                 // the full portfolio's InitData (FFD included), valid when done
  double t_start = 0, t_wall = 0;
  ~AsyncPortfolio() { if (th.joinable()) th.join(); }
};
// bounds + FFD only (runs/run_t/run_ub list every variant; the others are -1 until merged)
InitData computeInitFfd(const Instance &, const std::string &variants = "measured");
std::unique_ptr<AsyncPortfolio> startPortfolio(const Instance &, double run_limit, int threads,
                                               const std::string &variants = "measured");
// merges a finished asynchronous portfolio into D (ub, patterns, run stats, t_portfolio)
void mergePortfolio(InitData &D, const InitData &full);

// Tree node. Rows: n item rows (residual demands d̄, 'G') then one
// row per pair constraint y_ij(λ) = Σ_a λ_a [a_i >= 1][a_j >= 1] or count constraint z_ik(λ) = Σ_a λ_a [a_i >= k]
// (sense 'L' / 'G', rhs net of the fixed columns). Columns of the LP are the residual copies (fixed copies are not in it).
// Count rows: k >= 1 makes the row z_ik(λ) =
// Σ_a λ_a [a_i >= k] on type i (j = i); its dual enters pricing as a step at a_i >= k.
struct PairRow {
  int i = 0, j = 0;
  char sense = 'L';
  double rhs = 0;
  int k = 0;                         // 0: pair row y_ij; >= 1: count row z_ik
};
// the row's coefficient (0/1) for a dense / sparse pattern
inline bool rowHits(const PairRow &p, const std::vector<int32_t> &a) {
  return p.k > 0 ? a[static_cast<size_t>(p.i)] >= p.k : a[static_cast<size_t>(p.i)] > 0 && a[static_cast<size_t>(p.j)] > 0;
}
inline bool rowHits(const PairRow &p, const std::vector<std::pair<int32_t, int32_t>> &entries) {
  bool hi = false, hj = false;
  for (const auto &e : entries) {
    if (e.first == p.i) hi = p.k > 0 ? e.second >= p.k : e.second > 0;
    if (e.first == p.j) hj = e.second > 0;
  }
  return p.k > 0 ? hi : hi && hj;
}
// one rank-1 cut Σ_a floor(Σ_{i∈S} u_i a_i) λ_a <= rhs: multipliers
// u_i = u[k] / q for the k-th type of S (u empty: all 1). q = 2, u empty: the subset-row cut u = ½ (|S| = 3); |S| = 4 with
// u = (⅔, ⅓, ⅓, ⅓) (q = 3, u = 2 at the rotated type) and |S| = 5 with u = ⅓ (q = 3). Every such cut is the Chvátal–Gomory
// rounding of the exact-coverage rows (u ≥ 0), so it is valid for every exact-coverage solution (Theorem 6 at σ = 0).
struct SrRow {
  std::vector<int> S;   // types, increasing
  double rhs = 0;
  std::vector<int> u;   // numerators per type of S (empty: all 1)
  int q = 2;            // denominator
  int mult(size_t k) const { return u.empty() ? 1 : u[k]; }
  bool half() const { return q == 2 && u.empty(); }
};
inline int64_t srCoef(const SrRow &r, const std::vector<int32_t> &a) {
  int64_t s = 0;
  for (size_t k = 0; k < r.S.size(); ++k) s += static_cast<int64_t>(r.mult(k)) * a[static_cast<size_t>(r.S[k])];
  return s / r.q;
}
inline int64_t srCoef(const SrRow &r, const std::vector<std::pair<int32_t, int32_t>> &entries) {
  int64_t s = 0;
  for (const auto &e : entries)
    for (size_t k = 0; k < r.S.size(); ++k) if (r.S[k] == e.first) s += static_cast<int64_t>(r.mult(k)) * e.second;
  return s / r.q;
}
// floor(Σ_{i∈S} u_i max(0, v_i)) over a demand / cap vector v (the cut's rhs on residual demands; its largest coefficient on caps)
inline int64_t srFloor(const SrRow &r, const std::vector<int64_t> &v) {
  int64_t s = 0;
  for (size_t k = 0; k < r.S.size(); ++k) s += static_cast<int64_t>(r.mult(k)) * std::max<int64_t>(0, v[static_cast<size_t>(r.S[k])]);
  return s / r.q;
}
struct KeptGraph;   // GraphPricer.h
struct BoundedCol {                  // column branch λ_a <= ub on the residual (ub = 0: forbidden)
  std::vector<int32_t> a;            // dense
  double ub = 0;
};
struct ExchangeDef {                 // exchange column: -1 in row i, +mult in the rows of S
  int i = 0;
  std::vector<std::pair<int, int>> S;
};
struct NodeSpec {
  std::vector<int64_t> rhs;          // d̄ (n)
  std::vector<int64_t> cap;          // per-type count caps of the node's patterns (n): min(d̄, floor(c/w), item test)
  std::vector<PairRow> pairs;
  std::vector<BoundedCol> bounded;   // F; pricing excludes every bounded pattern (with K = |F| + 1)
  // warm start: the parent's final LP (pattern columns in LP order, exchange definitions, basis
  // over [slacks n][pair artificials m_parent][exchanges][patterns] and its rows); empty = cold
  std::vector<int> cols;
  std::vector<ExchangeDef> exch;
  std::vector<int> basisCols, basisRows;
  std::vector<double> centre;        // Wentges centre (n + pairs; the parent's final duals, new rows 0)
  bool exchanges = false;            // exchange columns active (no pair rows, no bounded columns)
  int64_t ub = -1;                   // incumbent
  int64_t fixedBins = 0;             // bins fixed on the path (the LP is the residual: LB_node = fixed + LB_residual)
  int64_t sigma = std::numeric_limits<int64_t>::max();   // slack budget left for the residual: M1 (UB - 1) - W - slack(fixed) (Theorem 6)
  int64_t m1 = 0;                    // max pattern load (Theorem 6)
  // the node's patterns are the paths of this kept graph (priced by GraphPricer);
  // pool columns that are not paths of G stay out of the LP (ub 0); no exchange columns
  std::shared_ptr<const KeptGraph> graph;
  // subset-row cut rows 'L' after the pair rows (rhs on the residual demands); duals <= 0, priced on G
  std::vector<SrRow> cuts;
  // (dual form): one more row Σ_{a ∋ e} λ_a >= 1 for the arc e of the graph (index into graph->arcs)
  int32_t force_arc = -1;
  // the CG of a tree node (process()); CgOptions:node_stop = target applies only here
  bool tree_node = false;
  // (node pricing at σ = 0): graph is the root's σ-graph G_σ (its paths are the full
  // patterns); exact pricing is one 52-bit longest-path pass over it (GraphPricer) whatever its size
  // (space_graph_max does not apply), after the plain knapsack (no window) whose full improving columns are taken first
  // (CgOptions::graph_heur)
  bool sigma_graph = false;
  // the 52-bit certification graph of the decision stop when the node's pricer is not the DAG pass (window pricing):
  // G_σ, whose paths are the node's full patterns; one exact pass over it when the pricer has converged
  std::shared_ptr<const KeptGraph> cert_graph;
  // (Lemma 17): at a σ = 0 node (window lo = M1) without bounded columns and without a kept graph,
  // exact pricing is the type-split pricer (SplitPricer.h): one exact-load DP over the types outside the rows and cuts plus an
  // enumeration of the K-subpatterns, the k best as columns; each call is the 52-bit certificate (no cert_graph pass)
  bool split = false;
};

struct CgOptions {
  // switches (the behaviour is the arm "task11-default", see arm())
  std::string init = "portfolio";            // ffd | ss1 | ss2 | portfolio | portfolio+gibbs | portfolio+gibbs-coarse
  std::string stab = "wentges-wc";           // none | wentges-wc | wentges-lehmer | entropic | dumerle
  std::string selection = "bestk";           // all | bestk | gibbs
  std::string pricing = "split";             // split (exact, 1 column) | kbest (fknap K-best lists + split exact)
                                             // | combo+bouknap | sectors | coarse
  std::string stop = "v13";                  // v13: | task11: rules
  bool early_stop = true;                    // early stop
  double early_tau = 1e-3;
  std::string early_node = "prune";          // tree nodes: prune = no early stop
                                             // while LB_node = UB - 1 < fixed + z_RMP (the unit the stop may lose is the prune);
                                             // tau = the early stop at every node
  // (target stop at nodes): target = at a tree node with an incumbent, CG stops (status
  // "target") as soon as z_RMP <= T + 1e-9, T = UB - 1 - fixed, with no artificial in the RMP solution (then no bound of this
  // node can reach T + 1); the node branches on the current RMP solution. optimal = the behaviour. Applies only to
  // the CG of a tree node (NodeSpec::tree_node: not the root, dives, cut rounds, arc tests or fixing LPs).
  // probe = the node probe's CG (BranchPrice node_probe): stops only on a certified prune (pruned), z_RMP <= T
  // (target), a converged LP (no improving column of the exact pass) or its iteration / time caps (early stop and gap stop are
  // switched off by the caller)
  // (decision stop): decision = at a tree node (BranchPrice sets it only where T = ceil(LB_node))
  // CG stops only on a certified LB > T + 1e-9 (pruned), z_RMP <= T (target), or the safeguard: no decrease of z_RMP - T and no
  // increase of LB_Lagr for decision_stall iterations, or decision_time s (> 0) (status safeguard); no relative gap tolerance, no
  // early stop. A converged pricer (no improving column) is followed by the exact 52-bit pass (the DAG pass itself on G_σ, else one
  // pass over NodeSpec::cert_graph): new columns continue CG; otherwise the bound is certified at 52 bits and, without a prune,
  // the status is resolution (LP converged above T but the prune is below the 52-bit resolution)
  std::string node_stop = "optimal";
  int decision_stall = 50;
  double decision_time = 0;
  // decision_stall_tight > 0: the safeguard also stops after that many consecutive iterations with
  // 0 <= z_RMP - T < decision_tight_rel T in which LB_Lagr has not increased (status safeguard, why "tight")
  int decision_stall_tight = 0;
  // (safeguard v20, deterministic): the safeguard also stops after decision_iters CG iterations (0: off)
  long decision_iters = 0;
  double decision_tight_rel = 1e-9;
  // A'.1 (the strict-below rule): target_below = converge: at a decision node, when the target
  // condition z_RMP <= T holds with z_RMP < T - delta, delta = target_below_rel max(1, T), the target stop does not fire; CG continues
  // to convergence under the standard node rules (pruned / gap / early stop / resolution, as node_stop = optimal) and the node branches
  // on the converged solution (CgResult::below_T = 1, below_T_iters the extra iterations). z_RMP in [T - delta, T]: the target stop as
  // before. off (default): the decision stop unchanged.
  // delta: 1e-6 max(1, T) (decision at Phase A': the decision stop's vertex sits at exactly T or a few 1e-3 below it; delta
  // must lie above the LP tolerances, 1e-10 in precision mode, and below those gaps — the spec's 1e-3 T fired at no node)
  std::string target_below = "off";
  double target_below_rel = 1e-6;
  // (arm F4b1): at a decision node the target stop is not taken before the node's LP has been priced target_min_price times
  // (the first LP over the inherited columns, it_T = 1 with no pricing, gets that many pricing calls before the stop decides); a
  // pricer that then converges with z_RMP <= T ends the CG at target. 0 = off
  int target_min_price = 0;
  // (precision of the decision stop): prec_mode at decision nodes, entered once
  // 0 < δ = z_RMP - T < prec_delta: the LP's feasibility / optimality tolerances prec_lp_tol and its objective scaled by
  // prec_scale (LpBackend::setPrecision; the LP is re-solved), and the column-acceptance threshold of every pricer
  // ε_acc = min(eps, 0.1 δ / T) at each iteration with δ > 0 (prec_eps_force > 0: ε_acc fixed, tests). Every prune stays the
  // 52-bit certified bound.
  bool prec_mode = false;
  double prec_delta = 1e-5, prec_lp_tol = 1e-10, prec_scale = 256, prec_eps_force = 0;
  bool entropic_cert = false;                // 4 before exact calls
  bool harvest = true;                       // incumbent harvesting
  int harvest_cap = 20;
  std::string doi = "pairs+triples";         // exchange columns: none | pairs | pairs+triples
  int doi_m = 50;                            // triples for the doi_m largest items
  bool doi_safe = true;                      // only exchanges into types with d_j >= floor(c / w_j) (1 with a <= d)
  bool slack_budget = false;                 // 3 /.3' at the root
  std::string rcfix = "remove";              // Corollary 5 column test after exact calls at pi: off | mark | remove
  bool itemfix = true;                       // Corollary 5 item test at the end of CG when UB - 1 - LB < 1
  std::string slack_mode = "auto";           // tree (Theorem 6): filter (sigma < 0 prune, pool window filter, dive prune) | off
                                             // | auto: the standard root; an open root with sigma = 0 is
                                             // re-solved on the full-pattern budget master and the tree runs in full mode,
                                             // otherwise filter (bp only; in `lbp cg` auto = filter)
                                             // | window (+ windowed pricing) | full (+ full patterns at sigma = 0)
  long long pair_bb_cap = 20000;             // node pricer: pair branch-and-bound nodes per call (effort cap, nuBar stays valid)
  std::string polluted = "fknap";             // exact pricing at polluted nodes: fknap | bb (fknap's B&B; A6)
  std::string portfolio = "sequential";      // sequential | concurrent (with the root CG, threads >= 2; A12)
  std::string pf_variants = "measured";      // measured | full
  bool pf_staged = false;                    // FFD, BFD, subset-sum-ñ first, stop at UB = max(L1, L2), then
                                             // the SS / MBS' variants cheapest first while the gap remains
  bool pf_stop = true;                       // unstaged order, stop at UB = max(L1, L2) kept (one thread)
  double age_off_gap = 1e-2;                 // aging off once z_RMP - ceil(LB) < this (< 0: never)
  int coarse_c = 2000;                       // c' of the coarse Gibbs seed (12)
  // parameters
  int kmax = 30, K = 20, K_exact = 20, Q = 4, coarse_bits = 14, cert_bits = 30;
  double eps = 1e-9;
  double gap_tol = 1e-6;                     // optimal: z_RMP - LB <= gap_tol max(1, z_RMP)
  double time_limit = 600;
  long max_iters = 100000000;
  int bound_every = 10;                      // exact pricing at the RMP duals every k iterations (bounds)
  int entropic_m = 5;                        // ascent steps between RMP solves (stab = entropic)
  int gibbs_seed = 2000;                     // samples of the Gibbs seed
  double alpha0 = 0.5;                       // Wentges smoothing start
  bool alpha_auto = true;                    // false: alpha fixed at alpha0 (misprices still use pi)
  double merle_delta = 0.02, merle_eps = 0.5;
  std::string kbest_engine = "fknap";        // heuristic K-best lists: fknap | combo
  uint64_t kbest_states = 20000;             // effort cap of one heuristic K-best call
  std::string lp = "highs";                  // the LP solver (HiGHS)
  int lp_method = -1;                        // -1 auto (primal after column additions, dual after bound/row changes), 0 primal, 1 dual
  int age_limit = 50;                        // drop RMP columns non-basic for this many solves (0 = off)
  int threads = 1;
  bool deterministic = false;
  const std::atomic<bool> *abort = nullptr;  // set by the other root search when the root is decided (stops CG)
  int graph_harvest = 1;                     // paths harvested per DAG pricing call (k best; 1, the
                                             // knapsack-first step supplies the columns)
  double space_graph_max = 1e6;              // price over G only while |G| (arcs) <= this; above, the full-pattern
                                             // knapsack with a G-membership filter
  double dp_budget = 2e8;                    // exact cut / rule DP while Σ_l |G_l| 2^{w(l)} <= this
  // a converged RMP with artificials is infeasible only by a Farkas certificate
  // (phase-I ray rounded to 2^52, exact pricing pass); otherwise its improving Farkas column is added (up to farkas_rounds)
  bool farkas = true;
  // centre_fix = on (default): every dual vector at which a bound is evaluated (the RMP duals, the blended Wentges point,
  // the centre) is clipped to its row signs (items >= 0 on >= rows, free on the root's equality rows; pair / count rows: 'L' <= 0, 'G' >= 0;
  // cuts <= 0; the arc row >= 0) and a bound evaluated at a vector with a wrong-signed multiplier is counted (CgResult::sign_bad) and never
  // used; the child's centre is built by row identity (BranchPrice). off: the released behaviour (the counter still counts; Part C)
  bool centre_fix = true;
  std::atomic<long long> *sign_bad_total = nullptr;   // the solve's count of such evaluations over every CG (set by BranchPrice)
  bool lp_deadline = false;                  // every LP solve gets the remaining CG time (a stopped solve = timeout)
  // noise test hooks: stop every CG as "converged" from iteration test_stop_iter on (0 off); one more artificial
  // column on the first demanded row with cost -1 and upper bound test_art_noise (0 off), so the final RMP keeps it
  int test_stop_iter = 0;
  double test_art_noise = 0;
  int farkas_rounds = 50;
  double farkas_time = 1.0;                  // time cap of one exact pass (s; was a 4000-node cap)
  bool graph_heur = true;                    // knapsack-first pricing on G (columns kept iff paths of G); exact DAG pass last
  int graph_bits = 12;                       // exact DP while the cutwidth <= this, lazy B&B above
  int split_k = 10;                          // columns per type-split pricing call (the k best K-subpatterns)
  long long split_nodes = 5000000;           // enumeration nodes per call (then the open subtrees' bounds: nuBar stays valid)
  // (K1): columns per exact-load window DP call (root at σ = 0) and per type-split call (the R-DP's
  // chunk-best completions of the best leaves on top of the split_k leaves); 1 = engine-ablation. The selection then takes max(kmax, price_k)
  int price_k = 1;
  int log = 0;                               // 2: one line per CG iteration on stderr
  uint64_t seed = 1;
  // (root_pricer = sigma-k): at the root in full-pattern budget mode (σ = 0, equality rows) exact pricing is one
  // longest-path pass over this graph (G_σ: its paths are the full patterns) returning up to root_k columns with
  // distinct item sets (the best path through each vertex, best first) and the exact nuBar of the same pass (52-bit, Lemma 15)
  std::shared_ptr<const KeptGraph> root_graph;
  int root_k = 30;
  // called once per CG iteration (root_iters.csv): iteration, z_RMP, best certified LB, nuBar at the RMP duals (NaN without
  // an exact call), columns added (harvested among them), the pricer that supplied them (heur | stab | exact | none), Wentges α, time
  // from the start of CG, and the RMP duals over the rows
  struct IterLog {
    long iter = 0;
    double z = 0, lb = 0, nu = 0, alpha = 0, t = 0;
    long cols = 0, harvest = 0;
    const char *pricer = "none";
    const std::vector<double> *pi = nullptr;
  };
  std::function<void(const IterLog &)> iter_hook;
  // every check_every-th exact call at the RMP duals of a σ = 0 node priced by the split pricer (kind "split") or the
  // DAG pass over G_σ ("dag") is re-priced by the window pricer (NodePricer, 30-bit; only when no cut has a nonzero dual).
  // check_hook(kind, nuArg = value of the checked pricer's argmax - 1 (exact, double), nu30 = the window pricer's nuBar, nu52 = the
  // checked pricer's nuBar, slack30 = (N_max + rows + 1) 2^-30 (nu30 - slack30 <= nu <= nu30), capped = the window call hit its effort cap)
  long check_every = 0;
  std::function<void(const char *, double, double, double, double, bool)> check_hook;
  // arm name -> options. Names apply to the default; "task11-<arm>" starts from the
  // default (Lehmer-centred Wentges, combo + sectors K-best heuristics, bouknap exact,
  // stop rules, dual simplex, no harvesting) and applies the arm <arm>.
  static bool arm(const std::string &name, CgOptions &o);
  // one "key=value" override (keys = the field names above); false on an unknown key / bad value
  bool set(const std::string &key, const std::string &value);
};

struct CgResult {
  std::string status = "error";              // optimal | early | pruned | resolution | target | timeout | error
  double z_rmp = 0;                          // RMP value at the end (= z_LP when optimal; z^sigma_LP in budget mode)
  double farley = 0;                         // best rigorous real lower bound LB_Lagr (Farley / Lagrangian / entropic)
  int64_t lb = 0;                            // integer node bound max(L1, L2, ceil(LB_Lagr - 1e-9)) (capped at UB in budget mode)
  double lb_farley_first = -1;               // Farley bound at the first exact pricing at the RMP duals
  double nu_bar = -1;                        // nuBar(pi) of the last exact call at the RMP duals
  long iters = 0, cols_added = 0, misprices = 0, exact_calls = 0, heuristic_rounds = 0, dp_fallback = 0;
  long certificates = 0, saved_exact = 0;    // entropic certificates (4 a / b)
  long long dp_passes = 0, lp_iters = 0;
  long cols_removed = 0, kbest_capped = 0;
  size_t cols_pool = 0;
  double t_init = 0, t_lp = 0, t_pricing = 0, t_entropic = 0, t_total = 0;
  bool early_stop = false;
  bool gap_stop = false;                     // stopped by gap_tol (LP optimal within tolerance)
  double entropic_bound = -1;                // best entropic bound (stab = entropic)
  double entropic_s = 0;
  double slack = 0;                          // sum of the slack columns' values (must be 0)

  long it_gap[3] = {-1, -1, -1};
  double t_gap[3] = {-1, -1, -1};            // and the time // first iteration with z_RMP - ceil(LB) < 1e-2, 1e-3, 1e-4
  long harvest_added = 0;                    // harvested columns added to the RMP
  long long harvest_reported = 0;            // incumbents reported by the kernel
  long long lp_primal = 0, lp_dual = 0;      // re-solves by primal / dual simplex
  long doi_cols = 0;                         // exchange columns
  double doi_used = 0;                       // sum of the exchange columns' values at the end
  int doi_recovered = -1;                    // primal recovery: 1 ok, 0 failed, -1 not needed
  long doi_overd = 0;                        // recovered patterns with a_j > d_j (1 needs a <= d)
  int budget_mode = 0;                       // 0 off, 1 window, 2 full patterns (sigma = 0), 3 UB optimal (sigma < 0)
  long long sigma = -1;                      // slack budget M1 (UB - 1) - W
  int64_t m1 = -1;                           // max pattern load
  long budget_fixed = 0;                     // pool columns with slack > sigma (not in the RMP)
  long long window_calls = 0, window_dp = 0; // windowed pricing calls / window DP runs
  double t_window = 0;
  double z_coarse_lb = std::numeric_limits<double>::quiet_NaN();   // entropic bound on (floor(w/g), c')
  int64_t coarse_g = 0;                      // coarse-graining factor of the Gibbs seed
  long gibbs_cols = 0;                       // seed columns added (Gibbs / coarse Gibbs, incl. singletons)
  long coarse_infeasible = 0;                // seed columns infeasible for the original instance (must be 0)
  long rcfix_marked = 0, rcfix_removed = 0;  // 2 column test: pool columns marked / removed from the RMP
  double leh_dpi = -1;                       // d·pi^(s*) of the best Lehmer dual (logged only)
  std::vector<std::pair<int, double>> lambda;   // (pool index, value) > 0 (after DOI recovery)
  std::vector<double> duals;

  int64_t ub = -1;                           // incumbent known to the engine at the end (portfolio merged)
  std::vector<int64_t> cap;                  // node caps after the item test (Corollary 5)
  long itemfix_tests = 0, itemfix_fixed = 0; // item tests run / caps lowered
  double t_itemfix = 0;
  long fknap_calls = 0, pair_leaves = 0;     // node pricing
  long long pair_capped = 0;                 // node pricer calls stopped by the pair B&B effort cap
  bool polluted = false;                     // some exact call had a bounded pattern as the plain kernel's best
  double t_portfolio_wait = 0;               // root: time waiting for the concurrent portfolio after CG
  bool pf_concurrent = false;
  bool lp_infeasible = false;                // certified only (a verified Farkas ray, cert = farkas)
  bool art_left = false;                     // artificials > 1e-6 in the final RMP (no packing, not a proof)
  long farkas_calls = 0, farkas_cols = 0;    // Farkas tests, columns added from failed tests
  std::map<std::string, long> farkas_reasons;   // every test of this run by outcome
  std::string farkas_why;                    // the last test's outcome (certified | max-positive | pd-nonpositive | ...)
  double t_farkas = 0;
  // the best dual-feasible point seen, y = q / (1 + max(0, nuBar(q))) over every exact
  // call (at the RMP duals and at the stabilized points), with its value rhs·y over the node's rows (residual
  // demands and branching rows; + the bounded columns' term). feas_y empty when none.
  std::vector<double> feas_y;
  double feas_lb = -std::numeric_limits<double>::infinity();
  // the same for the root's full-pattern budget master (sigma = 0, equality rows; duals of any sign, nuBar from
  // the windowed pricing over the full patterns): y·a <= 1 for every full pattern a, so it bounds the full-pattern
  // (perfect-packing) solutions only — the graph finish uses it together with the sigma = 0 member
  std::vector<double> feas_y_full;
  double feas_lb_full = -std::numeric_limits<double>::infinity();
  int warm = -1;                             // child warm start: 1 basis set, 0 rejected, -1 none                // artificial columns in the final solution (node infeasible)
  // pricing on the kept graph (GraphPricer): calls, DP passes, B&B nodes, capped calls, time, cutwidth (max over
  // calls; sums over calls of each call's max and mean), the largest exact bit count
  long cert52_calls = 0, cert52_cols = 0;      // 52-bit certification passes over cert_graph, columns they found
  double t_cert52 = 0;
  // precision mode entered (1; 0 not), δ = z_RMP - T at entry, the smallest ε_acc used, iterations in precision mode,
  // LP tolerances / scale accepted by the backend: why a safeguard stopped (stall | tight | time)
  int prec = 0, prec_lp = 0;
  int below_T = 0;                           // the strict-below rule fired (z_RMP < T - delta at the target condition)
  int pruned_by_item = 0;                    // the item test (Corollary 5) pruned the node (an item can no longer be covered)
  long below_T_iters = 0;                    // ... and the CG iterations after it
  int tmp_deferred = 0;                      // a target stop was deferred by target_min_price
  long tmp_cols = -1;                        // ... the columns added by the first deferred pricing call (-1: none)
  double prec_delta0 = -1, prec_eps = -1;
  long prec_iters = 0;
  std::string safeguard_why;
  // type-split pricing — calls, enumeration nodes, capped calls, calls with prod(cap_K + 1) > 4e6, columns offered,
  // max / sum of |K|, time (total, the R DP, the K enumeration), fallbacks to the window pricer (bounded columns)
  long long split_calls = 0, split_nodes = 0, split_capped = 0, split_bigK = 0, split_cols = 0;
  int split_maxK = 0;
  double split_sumK = 0, split_t = 0, split_t_dp = 0, split_t_enum = 0;
  bool lb_capped = false;
  // bound evaluations at a dual vector with a wrong-signed multiplier (expected 0 with centre_fix = on: such a bound is
  // discarded; off: used, as released), and whether the final LB_Lagr (R.farley) came from one (off only)
  long sign_bad = 0;
  bool lb_wrongsign = false;
  // exact passes after capped calls (calls, K-DP / B&B, stopped at the deadline, time); the final LB_Lagr set by one of them
  long long split_fb_calls = 0, split_fb_kdp = 0, split_fb_bb = 0, split_fb_timeout = 0;
  double split_fb_t = 0;
  bool lb_fallback = false;                    // the final LB_Lagr (R.farley) was set by a capped split call (valid: the bound of
                                             // the open subtrees; flagged so that closures resting on it are counted)
  long long graph_calls = 0, graph_dp = 0, graph_bb = 0, graph_capped = 0;
  double graph_t = 0, graph_sum_cutwidth = 0, graph_sum_mean_cutwidth = 0;
  int graph_max_cutwidth = 0, graph_max_bits = 0;
  int graph_scale_bits = 0;                  // the smallest profit scale 2^b of the DAG passes (52 unless lowered)
  bool on_graph = false;                     // priced over a kept graph
  bool graph_filter = false;                 // priced by the knapsack with the G-membership filter
  long graph_filter_exact = 0;              // fix: exact passes over G after the filter dropped every column
  long long graph_heur_calls = 0, graph_heur_hits = 0;   // knapsack-first calls / calls that found G-columns
  double graph_heur_t = 0;
  // (node profile): pricing time by component — the plain kernel (bouknap; at the root the Pricer's exact stage
  // without its window DP), the window DP, fknap, the kernel's state-budget DP fallback, the pair branch-and-bound's own work
  // (node pricer time minus the kernels), the exact DAG pass on G (incl. the filter's exact passes), the G filter / knapsack-
  // first step on G, the root's heuristic stage; and the exact calls by role: at the stabilized point, at the RMP duals with
  // an improving column, at the RMP duals without one (the certificate passes). kernel calls, pair B&B nodes, the first LP solve.
  double t_pr_kernel = 0, t_pr_window = 0, t_pr_fknap = 0, t_pr_dpfb = 0, t_pr_bb = 0, t_pr_graph = 0, t_pr_filter = 0, t_pr_heur = 0;
  double t_pr_stab = 0, t_pr_pi = 0, t_pr_cert = 0;
  long long kernel_calls = 0, bb_nodes = 0;
  double t_lp_first = 0;
  // the trajectory w.r.t. the node's improving target T = UB - 1 - fixed (residual; NaN without an incumbent): z_RMP and
  // LB_Lagr (Farley / Lagrangian) at the first iteration (LB: the first finite one), at the first iteration with z_RMP <= T,
  // and at the end; it_T / t_at_T: that iteration (-1: never) and its time from the start of CG
  double target = std::numeric_limits<double>::quiet_NaN();
  long it_T = -1;
  double t_at_T = -1;
  double z_first = std::numeric_limits<double>::quiet_NaN(), lb_first = std::numeric_limits<double>::quiet_NaN();
  double z_at_T = std::numeric_limits<double>::quiet_NaN(), lb_at_T = std::numeric_limits<double>::quiet_NaN();
  // final LP for the children's warm start
  std::vector<int> lpCols;
  // the rows behind `duals` = [items n | lpRows pair / count rows | lpCuts cut rows | arc row]: the children's centres are
  // built by row identity from them
  std::vector<PairRow> lpRows;
  std::vector<SrRow> lpCuts;
  std::vector<ExchangeDef> lpExch;
  std::vector<int> basisCols, basisRows;
  // final Wentges α; best Farley and best Lagrangian bounds separately; the first iteration with z_RMP - LB_Lagr < 1e-2,
  // 1e-4, 1e-6 (real gap); split-pricer time in calls with cut duals, |K| histogram (0 .. 63, 64 = larger); smallest profit scale of the
  // split pricer; check counters of check_every
  double alpha_end = -1, lb_farley_best = -std::numeric_limits<double>::infinity(), lb_lagr_best = -std::numeric_limits<double>::infinity();
  long it_gapz[3] = {-1, -1, -1};
  double split_t_cuts = 0;
  std::vector<long long> split_khist;
  int split_min_bits = 64;
  long long check_calls = 0;
  long long check_dag_paths = 0;             // window candidates that are paths of the DAG-priced graph (check)
  long long kbest_offered = 0;               // k-best columns beyond the argmax offered by the window DP / split pricer (improving at π)
  long long lp_retries = 0;                  // the LP backend's numerical-recovery re-solves
  // per iteration with added columns: best reduced cost (w.r.t. pi), z_RMP, pool size (tail statistics)
  std::vector<double> trace_rc, trace_z;
  std::vector<long> trace_cols;
};

// node == nullptr: the root (portfolio columns, Lehmer / w-c centre); otherwise a tree node.
// async: the concurrent portfolio (root only), merged into the engine's UB / pool when done.
CgResult runColGen(const Instance &, const InitData &, const CgOptions &, ColumnPool &, const NodeSpec *node = nullptr,
                   AsyncPortfolio *async = nullptr);

// reduced cost of a dense pattern w.r.t. duals over [items | pair rows]
double reducedCost(const std::vector<int32_t> &a, const std::vector<double> &y, const std::vector<PairRow> &pairs);

}  // namespace lbp::cg
