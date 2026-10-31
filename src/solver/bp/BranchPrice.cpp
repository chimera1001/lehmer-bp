// BranchPrice.cpp — see BranchPrice.h.
#include "lbp/BranchPrice.h"
#include "lbp/Backdoor.h"
#include "lbp/Lehmer.h"
#include "lbp/GCheck.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <tuple>
#include <unordered_map>

#include "lbp/Bounds.h"
#include "lbp/ColumnPool.h"
#include "lbp/ExactCover.h"
#include "lbp/Pps.h"
#include "lbp/GraphFinish.h"
#include "lbp/GraphPricer.h"
#include "lbp/GraphSearch.h"
#include "lbp/Fixing.h"
#include "lbp/RootCuts.h"
#include "lbp/Heuristics.h"
#include "lbp/LpBackend.h"
#include "lbp/Kernels.h"
#include "lbp/NodePricer.h"
#include "lbp/Pricer.h"
#include "lbp/SplitPricer.h"
#include "lbp/XCheck.h"
#include "lbp/Xred.h"

namespace lbp::bp {
namespace {

using cg::ColumnPool;
using cg::NodeSpec;
using cg::PairRow;
using Bins = std::vector<std::vector<int32_t>>;
__extension__ typedef __int128 i128;

double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr double kFrac = 1e-6;   // integrality tolerance of LP values

// the parent's final LP (warm start of its children)
struct Warm {
  std::vector<int> cols;
  std::vector<cg::ExchangeDef> exch;
  std::vector<int> bc, br;
  std::vector<double> duals;   // [items | parent's pair rows | parent's cut rows]
  std::vector<cg::PairRow> rows;   // the rows behind duals (CgResult:lpRows / lpCuts)
  std::vector<cg::SrRow> cuts;
};

// the compact form of a parent's final LP kept by its queued children: the basic sets and the
// duals; the LP column set is rebuilt from the pool when the child is popped (compatible columns with the
// lowest reduced cost at these duals, up to the parent's LP size, the basic ones first)
struct WarmC {
  std::vector<float> duals;                     // [items | parent's rows]
  std::vector<cg::PairRow> rows;                // the rows behind duals (Warm:rows / cuts)
  std::vector<cg::SrRow> cuts;
  std::vector<int> basicPool, basicExch, basicSlack, basicArt, basicRows;
  int lpSize = 0, mParent = 0;
  bool basis = false;
};

struct Node {
  long id = 0;
  int depth = 0;
  int64_t lb = 0;
  bool lbWrong = false;   // lb came from a bound at a wrong-signed dual vector (centre_fix = off)
  std::vector<std::pair<int, int32_t>> fixed;   // (pool index, copies)
  std::vector<PairRow> pairs;                   // rhs on the totals (fixed copies included)
  std::vector<std::pair<int, double>> bounds;   // (pool index, ub on the total lambda_a)
  std::vector<std::pair<int, int64_t>> capOv;   // inherited caps below min(d̄, floor(c/w)) (item test; sparse)
  int fsize = 0;                                // column-branch <= decisions on the path
  std::shared_ptr<const Warm> warm;             // the parent's final LP (plunged child)
  std::shared_ptr<const WarmC> warmc;           // its compact form (queued children, compact_queue)
  // the node's kept graph (a plunged child inherits its parent's reduced graph; queued nodes: null = the root's)
  std::shared_ptr<const cg::KeptGraph> g;
  // the node's subset-row cuts (types; rhs recomputed on the residual demands)
  std::shared_ptr<const std::vector<cg::SrRow>> cuts;
  // the node's arc mask over G_σ (null: all arcs)
  std::shared_ptr<const std::vector<uint64_t>> smask;
};

// per-node time split: CG's LP and pricing time, cover, dives, enumeration (kernel + IP)
struct NodeTimes {
  double cover = 0, dives = 0, enumK = 0, enumIp = 0;
  long enumSize = -1;
  std::string enumVerdict, sizes;
};

// per-node profile of the node being processed by this worker (process() sets it, nodeRow() reads it)
struct NodeProf {
  double t0 = 0, rebuild = 0;
  int cuts = 0, primal = -1;   // primal: 1 the cover + dives ran, 0 skipped by primal_share, -1 not reached
  // the node probe (status empty: not probed)
  std::string probe;
  long probe_iters = 0;
  double probe_t = 0, probe_t_dag = 0, probe_z = 0, probe_lb = 0, probe_nu = 0;
  int probe_bits = 0;
  // the node's pricing graph (arcs; -1: not σ pricing), compacted from G_σ by its mask, filter time; the mask computed
  // for its children (kept arcs, -1: none) and its time
  int64_t sg_arcs = -1, mask_kept = -1;
  int sg_compact = 0;
  double t_sg_filter = 0, t_mask = 0;
  // the node's pricer (sigma | window; - = not a σ = 0 node) and, with node_pricer = auto, the predicted cost of one
  // DAG pass (t_arc |G|) and of one window pricing call (t_cell n c r), r used
  std::string pricer = "-";
  double pred_sigma = -1, pred_window = -1, r_win = -1;
  // the node's cut rounds — rounds, cuts added, cuts active at the end, lift LB - T after the rounds, outcome
  int cut_rounds = 0, cut_added = 0, cut_active = 0;
  std::string cut_lift, cut_outcome = "-";
};
thread_local NodeProf tlProf;
// the σ pricing graph of the node this worker is processing (its dives price over it)
thread_local std::shared_ptr<const cg::KeptGraph> tlSigmaG;
// (node_pricer = auto): the σ = 0 node this worker is processing — its mask, the arcs a DAG pass over its pricing graph
// reads, the graph when built (its dives choose their pricer per dive node)
struct SigmaAuto {
  bool on = false;
  std::shared_ptr<const std::vector<uint64_t>> mask;
  int64_t arcs = 0;
  std::shared_ptr<const cg::KeptGraph> graph;
};
thread_local SigmaAuto tlSgAuto;

struct NodeCmp {   // best bound first, then creation order
  bool operator()(const Node &a, const Node &b) const { return a.lb != b.lb ? a.lb > b.lb : a.id > b.id; }
};

bool hits(const cg::Column &c, const PairRow &p) { return cg::rowHits(p, c.entries); }

struct CutLogX {   // N1: the cut pool (size, re-entered, dropped this round), the complete pass (capped, sets), the budget in force
  long pool = 0, readded = 0, dropped = 0;
  int capped = 0;
  long long work = 0;
  double budget = 0;
};

struct Solver {
  const Instance &in;
  BpOptions o;                 // a copy: slack_mode = auto resolves to filter / full after the root
  const BpOptions oIn;         // the options as given (the solve of a reduced instance starts from them)
  const size_t n;
  ColumnPool pool;
  cg::InitData D;
  BpResult R;
  double t0 = 0;
  int64_t M1 = 0;
  std::atomic<int64_t> ub{-1};
  std::mutex incMu, statMu, qMu, csvMu;
  std::condition_variable qCv;
  std::vector<Node> heap;
  int busy = 0;
  bool stopAll = false;
  std::string stopWhy;
  std::atomic<long> nextId{1};
  std::vector<int64_t> activeLb;   // per worker: lb of the node in process (or INT64_MAX)
  FILE *csv = nullptr;
  FILE *fixCsv = nullptr;   // fixing rounds
  // per-run logs (cuts.csv, events.csv, root_iters.csv), the global bounds of events.csv, who found the incumbent and when
  FILE *cutsF = nullptr, *eventsF = nullptr, *itersF = nullptr;
  std::mutex logMu;
  int64_t evUb = -1, evLb = -1, lbGlobal = -1;
  double rootCgLeft = 0;                   // the time left when the root CG ended (the cut loop's budget base)
  std::string incWho = "-";
  double tInc = -1;
  bool inRestart = false;                  // the vertex restarts' dives are running (incumbent source "restart")
  long primalIters0 = 0, treeIters0 = 0;   // the primal side's / the tree's CG work when the tree started (dive share)
  double cutRootLbMax = -1e300;            // the largest certified LB of the root cut rounds (Proposition 18)
  bool cutNodesOn = true;                  // cut rounds at tree nodes (cut_nodes = root-lift: only after a lifting root loop)
  std::vector<Bins> ppsSeeds;              // packings of UB bins seen (PPS seeds; under incMu)
  std::unique_ptr<Pps> ppsE;               // P2: the perfect-packing search
  struct T22 {
    std::string rm_status = "-";           // P1: off | n/a | infeasible | limit | error | packing | invalid
    double t_rm = 0, rm_limit = 0;
    long rm_cols = 0;
    int pps_ran = 0, il_on = 0, il_closed_by = 0;   // I1: 0 none, 1 primal, 2 tree
    long il_slices_p = 0, il_slices_t = 0;
    double il_t_p = 0, il_t_t = 0, il_work_p = 0, il_work_t = 0, t_pps_setup = 0;
    std::string il_mode = "-";             // slices | thread | budget
    double t_pps_found = -1;
  } t22;
  long treeIt0 = 0;                        // CG iterations when the tree started
  long long treePiv0 = 0, treeCalls0 = 0;  // LP pivots and pricing calls when the tree started (its work clock)
  long cutsToTree = -1;                    // N2: the root cuts the tree inherits (-1: no root cut LP)
  long sepCapped = 0;                      // N1: separations whose complete 4 / 5 pass hit sep_work
  std::vector<double> cutRootZ;            // (Proposition 18): per root cut round, the cut LP's value (z_RMP of a target / converged
                                           // round, else its certified LB)
  int64_t ceilZlp = -1;                    // ⌈z_LP⌉ of the root when known (IRUP status)
  uint64_t nodesHash = 1469598103934665603ULL;   // FNV-1a over the deterministic fields of the node rows (replay hash)
  std::string iterPhase = "root";
  // per theorem: checked, violated, worst residual
  struct Th { long chk = 0, viol = 0; double worst = 0; };
  std::map<std::string, Th> th;
  void thAdd(const std::string &k, bool violated, double residual) {   // caller holds statMu
    Th &t = th[k];
    ++t.chk;
    if (violated) ++t.viol;
    if (std::isfinite(residual)) t.worst = std::max(t.worst, std::fabs(residual));
  }
  void cutsLog(long node, int round, const int by[3], long active, double z, double lift, double tSep, double t, const std::string &outcome,
               const CutLogX &x = CutLogX()) {
    if (!cutsF) return;
    std::lock_guard<std::mutex> lk(logMu);
    std::fprintf(cutsF, "%ld,%d,%d,%d,%d,%d,%ld,%.10g,%.6g,%.4f,%.4f,%s,%ld,%ld,%ld,%d,%lld,%.3g\n", node, round, by[0] + by[1] + by[2], by[0], by[1], by[2], active,
                 z, lift, tSep, t, outcome.c_str(), x.pool, x.readded, x.dropped, x.capped, x.work, x.budget);
  }
  void eventLog(int64_t u, int64_t l, const char *src) {   // one row per change of (UB, LB)
    std::lock_guard<std::mutex> lk(logMu);
    if (u == evUb && l == evLb) return;
    evUb = u;
    evLb = l;
    if (eventsF) std::fprintf(eventsF, "%.4f,%lld,%lld,%s\n", elapsed(), (long long) u, (long long) l, src);
  }
  void lbEvent(int64_t l, const char *src) {   // the global LB rises (monotone)
    int64_t cur;
    {
      std::lock_guard<std::mutex> lk(logMu);
      if (l <= lbGlobal) return;
      lbGlobal = l;
      cur = lbGlobal;
    }
    eventLog(ub.load(), cur, src);
  }
  std::vector<int64_t> rootCap;
  Bins rootGuide;
  std::vector<cg::ExchangeDef> rootExch;   // the exchange-column family of the tree (the root's)
  // enumeration finish: exact ids of the enumerated patterns and the IPs proven infeasible. IP
  // infeasible => IP(E, d̄, T) infeasible for every E ⊆ E0 and T <= T0 (a solution of the latter solves the
  // former); degenerate node LPs repeat the same E at many nodes
  std::mutex enumMu;
  std::vector<std::vector<int32_t>> enumPats;                   // dense
  std::unordered_map<uint64_t, std::vector<int>> enumByHash;
  struct InfeasibleIp { std::vector<int64_t> rhs; int64_t T; std::vector<int> ids; };
  std::vector<InfeasibleIp> enumInfeasible;                     // FIFO, at most 32
  int enumId(const std::vector<int32_t> &a) {   // caller holds enumMu
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < a.size(); ++i)
      if (a[i]) { h ^= (uint64_t) i * 0x9E3779B97F4A7C15ULL + (uint64_t) a[i]; h *= 1099511628211ULL; }
    auto &v = enumByHash[h];
    for (int id : v)
      if (enumPats[static_cast<size_t>(id)] == a) return id;
    enumPats.push_back(a);
    v.push_back(static_cast<int>(enumPats.size()) - 1);
    return v.back();
  }
  double rootTc = 0, rootTd = 0;           // root cover / dive time (nodes.csv row of the root)
  bool rootAltDone = false;                // the root's certificate tools ran in the alternation
  std::shared_ptr<const cg::KeptGraph> rootG;   // the root's kept graph, valid for T = UB - 1
  std::shared_ptr<const std::vector<cg::SrRow>> rootCutRows;   // the root's cuts on G (inherited by the tree)
  std::atomic<bool> altAbort{false};       // the two root searches stop (the root is decided)
  bool altParallel = false, pendingFull = false;
  std::mutex altMu;                        // the proof side's published graph / LP over G


  Solver(const Instance &i, const BpOptions &op) : in(i), o(op), oIn(op), n(i.n()), pool(i) {
    if (!o.cg.sign_bad_total) o.cg.sign_bad_total = &signBad;   // (the solve of a reduced instance counts into the outer one)
  }
  std::atomic<long long> signBad{0};   // bound evaluations at a wrong-signed dual vector (every CG of this solve)
  std::atomic<long> closuresWrong{0};  // closures resting on such a bound (centre_fix = off only)

  double elapsed() const { return nowSec() - t0; }
  double remaining() const { return o.time_limit > 0 ? o.time_limit - elapsed() : 1e30; }
  // the time a unit may use: the global limit and the current slice's deadline (ZG slices; 1e300 = none)
  double sliceEnd = 1e300;
  // the primal side of a tree node (dives) stops at the end of the tree's slice; the node's own CG never does
  double primalEnd = 1e300;
  double unitLeft() const { return std::min(remaining(), sliceEnd - nowSec()); }
  bool sliced() const { return sliceEnd < 1e299; }
  // the graph the tree prices on: space = graph -> the root's G; ZG -> the proof side's G once |G| <= space_graph_max
  mutable std::mutex gMu;
  std::shared_ptr<const cg::KeptGraph> pubG;
  std::shared_ptr<const cg::KeptGraph> treeGraph() const {
    if (gSpace()) return rootG;
    if (o.zg == "off") return nullptr;
    std::lock_guard<std::mutex> lk(gMu);
    return pubG;
  }
  int64_t sigmaOf(int64_t u, i128 fixedSlack = 0) const {   // Theorem 6: sigma = M1 (UB - 1) - W, net of the fixed slack
    if (u <= 0 || M1 <= 0 || o.cg.slack_mode == "off") return std::numeric_limits<int64_t>::max();   // A9: no slack prune / filter
    const i128 s = (i128) M1 * (u - 1) - (i128) in.totalWeight() - fixedSlack;
    return s > (i128) (INT64_MAX / 4) ? INT64_MAX / 4 : s < -(i128) (INT64_MAX / 4) ? -INT64_MAX / 4 : static_cast<int64_t>(s);
  }

  bool gSpace() const { return o.space == "graph"; }
  // the root's σ-graph G_σ (paths = the full patterns within the root's caps); probeT: the time spent in
  // node probes, shifted out of the run's clock
  std::shared_ptr<const cg::KeptGraph> sigmaG;
  double probeT = 0;
  void buildSigmaGraph() {
    const double t0s = nowSec();
    GfInput I;
    I.rhs.assign(in.d.begin(), in.d.end());
    I.cap.resize(n);
    for (size_t i = 0; i < n; ++i)
      I.cap[i] = std::max<int64_t>(0, std::min({rootCap.size() == n ? rootCap[i] : in.d[i], in.d[i], in.c / in.w[i]}));
    I.T = ub.load() - 1;
    GfMember sm;
    sm.name = "sigma";
    sm.load = true;
    sm.sigma = 0;
    sm.m1 = M1;
    I.members.push_back(sm);
    I.equality = true;
    I.stage = "none";
    I.run_ip = false;
    I.force_members = true;
    I.time = std::max(0.01, std::min(120.0, remaining()));
    I.mem_bytes = static_cast<int64_t>(o.gf_mem_gb * 1073741824.0);
    GfResult G0 = graphFinish(in, I);
    if (G0.status != "ok") { R.sg_status = G0.status == "limit" ? "limit" : "none"; R.t_sg_build = nowSec() - t0s; return; }
    R.sg_item_arcs = G0.item_arcs;
    if (G0.item_arcs <= 0) { R.sg_status = "empty"; R.t_sg_build = nowSec() - t0s; return; }
    auto K = std::make_shared<cg::KeptGraph>();
    if (!extractGraph(in, I.cap, I.mem_bytes, std::max(0.01, std::min(120.0, remaining())), *K)) {
      R.sg_status = "extract";
      R.t_sg_build = nowSec() - t0s;
      return;
    }
    R.sg_status = "ok";
    R.sg_item_arcs = K->itemArcs;
    R.sg_arcs = static_cast<int64_t>(K->arcs.size());
    R.sg_vertices = K->nv();
    R.sg_mb = static_cast<double>(K->bytes()) / 1048576.0;
    sigmaG = K;
    R.t_sg_build = nowSec() - t0s;
    if (o.log >= 1)
      std::fprintf(stderr, "bp %s: G_sigma %lld item arcs, %lld arcs, %lld vertices, %.1f MB, %.3f s\n", in.name.c_str(), (long long) R.sg_item_arcs,
                   (long long) R.sg_arcs, (long long) R.sg_vertices, R.sg_mb, R.t_sg_build);
  }
  // the node's cut rows with the right-hand sides on its residual demands (floor(½ Σ_S d̄))
  std::vector<cg::SrRow> residualCuts(const std::shared_ptr<const std::vector<cg::SrRow>> &C, const std::vector<int64_t> &rhs) const {
    std::vector<cg::SrRow> out;
    if (!C) return out;
    for (const auto &c : *C) {
      cg::SrRow r = c;
      r.rhs = static_cast<double>(cg::srFloor(c, rhs));   // floor(Σ u_i d̄_i) for every rank-1 cut
      out.push_back(std::move(r));
    }
    return out;
  }
  void farkasStatsLocked(const cg::CgResult &cr) {   // the Farkas tests of one CG run (caller holds statMu)
    R.farkas_calls += cr.farkas_calls;
    R.farkas_certified += cr.lp_infeasible;
    R.farkas_cols += cr.farkas_cols;
    R.t_farkas += cr.t_farkas;
    for (const auto &kv : cr.farkas_reasons) R.farkas_reasons[kv.first] += kv.second;
  }
  void farkasStats(const cg::CgResult &cr) { std::lock_guard<std::mutex> lk(statMu); farkasStatsLocked(cr); }
  void addSplitStats(const cg::CgResult &cr) {   // caller holds statMu;
    R.split_calls += cr.split_calls;
    R.split_enum_nodes += cr.split_nodes;
    R.split_capped += cr.split_capped;
    R.split_bigK += cr.split_bigK;
    R.split_cols += cr.split_cols;
    R.split_maxK = std::max(R.split_maxK, cr.split_maxK);
    R.split_sumK += cr.split_sumK;
    R.t_split += cr.split_t;
    R.t_split_dp += cr.split_t_dp;
    R.t_split_enum += cr.split_t_enum;
    R.split_fb_calls += cr.split_fb_calls;
    R.split_fb_kdp += cr.split_fb_kdp;
    R.split_fb_bb += cr.split_fb_bb;
    R.split_fb_timeout += cr.split_fb_timeout;
    R.t_split_fb += cr.split_fb_t;
  }
  void addPricingStats(const cg::CgResult &cr) {   // caller holds statMu; per CG iteration (heuristic + exact)
    farkasStatsLocked(cr);
    acc21(cr);
    if (cr.graph_filter) {
      R.cg_iters_gfilter += cr.iters;
      R.t_price_gfilter += cr.t_pricing;
      R.gfilter_exact += cr.graph_filter_exact;
    } else if (cr.on_graph) {
      R.price_g_calls += cr.iters;
      R.t_price_g += cr.t_pricing;
      R.dag_calls += cr.graph_calls;
      R.t_dag += cr.graph_t;
      R.g_heur_calls += cr.graph_heur_calls;
      R.g_heur_hits += cr.graph_heur_hits;
      R.g_max_cutwidth = std::max(R.g_max_cutwidth, cr.graph_max_cutwidth);
      R.g_max_bits = std::max(R.g_max_bits, cr.graph_max_bits);
      R.g_sum_cutwidth += cr.graph_sum_cutwidth;
      R.g_sum_mean_cutwidth += cr.graph_sum_mean_cutwidth;
      R.g_bb_nodes += cr.graph_bb;
      R.g_bb_capped += cr.graph_capped;
    } else {
      R.price_k_calls += cr.iters;
      R.t_price_k += cr.t_pricing;
    }
  }

  // ------------------------------------------------------------ incumbent
  bool tryIncumbent(const Bins &bins, const char *who) {
    if (!validSolution(in, bins)) {
      std::fprintf(stderr, "FATAL bp: invalid packing from %s (%zu bins)\n", who, bins.size());
      std::abort();
    }
    int64_t v;
    {
      std::lock_guard<std::mutex> lk(incMu);
      v = static_cast<int64_t>(bins.size());
      // packings of UB bins are PPS seeds (the engine's other (L1 + 1)-packings: dives, restarts, covers); at most 32
      if (o.pps && ub.load() > 0 && v == ub.load() && ppsSeeds.size() < 32) ppsSeeds.push_back(bins);
      if (ub.load() > 0 && v >= ub.load()) return false;
      if (o.pps && ub.load() > 0 && v < ub.load()) ppsSeeds.clear();   // a better incumbent: the earlier seeds are of the old UB
      ub.store(v);
      R.solution = bins;
      incWho = inRestart && std::strncmp(who, "dive", 4) == 0 ? std::string("restart-") + who : std::string(who);
      tInc = elapsed();
      if (o.log >= 1) std::fprintf(stderr, "bp %s: incumbent %lld (%s) t %.2f\n", in.name.c_str(), (long long) v, who, elapsed());
    }
    int64_t l;
    { std::lock_guard<std::mutex> lk(logMu); l = lbGlobal; }
    eventLog(v, l, who);
    return true;
  }
  // every LP's verdicts. An integral LP solution (with the fixed columns) is a packing -> incumbent; returns 2
  // when the LP has no solution (its converged RMP keeps artificials: the node / root master is infeasible), 1 when integral,
  // 0 otherwise
  int lpVerdict(const cg::CgResult &cr, const std::vector<std::pair<int, int32_t>> &fixed, const char *who) {
    if (cr.lp_infeasible) return 2;   // a verified Farkas certificate (cert farkas)
    if (cr.art_left || cr.lambda.empty() || cr.status == "timeout") return 0;
    for (const auto &l : cr.lambda)
      if (std::fabs(l.second - std::round(l.second)) > kFrac) return 0;
    Bins s = expand(fixed);
    for (const auto &l : cr.lambda)
      for (long t = 0; t < std::lround(l.second); ++t) s.push_back(pool.dense(static_cast<size_t>(l.first)));
    if (validSolution(in, s)) tryIncumbent(s, who);
    return 1;
  }
  Bins expand(const std::vector<std::pair<int, int32_t>> &fixed) const {
    Bins b;
    for (const auto &f : fixed)
      for (int32_t c = 0; c < f.second; ++c) b.push_back(pool.dense(static_cast<size_t>(f.first)));
    return b;
  }

  // ------------------------------------------------------------ node data
  struct Residual {
    bool feasible = true;
    std::vector<int64_t> rhs, cap;
    int64_t remaining = 0;
    int64_t fixedBins = 0;
    i128 fixedSlack = 0;   // Σ_fixed (M1 - load(a)) (Theorem 6)
  };
  Residual residual(const std::vector<std::pair<int, int32_t>> &fixed, const std::vector<int64_t> &capIn) const {
    Residual r;
    r.rhs.assign(in.d.begin(), in.d.end());
    for (const auto &f : fixed)
      for (const auto &e : pool[static_cast<size_t>(f.first)].entries) r.rhs[static_cast<size_t>(e.first)] -= static_cast<int64_t>(e.second) * f.second;
    for (const auto &f : fixed) {
      r.fixedBins += f.second;
      r.fixedSlack += (i128) f.second * (M1 - pool[static_cast<size_t>(f.first)].load);
    }
    r.cap.resize(n);
    for (size_t i = 0; i < n; ++i) {
      if (r.rhs[i] < 0) r.feasible = false;   // fixed over-coverage: no exact-coverage solution here
      r.cap[i] = std::max<int64_t>(0, std::min({r.rhs[i], in.c / in.w[i], capIn.empty() ? INT64_MAX : capIn[i]}));
      r.remaining += std::max<int64_t>(0, r.rhs[i]);
      if (r.rhs[i] > 0 && r.cap[i] <= 0) r.feasible = false;
    }
    return r;
  }

  std::vector<int64_t> capDense(const Node &nd) const {
    std::vector<int64_t> c(n, INT64_MAX);
    for (const auto &ov : nd.capOv) c[static_cast<size_t>(ov.first)] = std::min(c[static_cast<size_t>(ov.first)], ov.second);
    return c;
  }
  // caps of a node's CG result stored for its children: only those below min(d̄, floor(c / w))
  std::vector<std::pair<int, int64_t>> capOverrides(const std::vector<int64_t> &cap, const Residual &res) const {
    std::vector<std::pair<int, int64_t>> ov;
    for (size_t i = 0; i < n && i < cap.size(); ++i)
      if (cap[i] < std::min(std::max<int64_t>(0, res.rhs[i]), in.c / in.w[i])) ov.emplace_back(static_cast<int>(i), cap[i]);
    return ov;
  }

  // ------------------------------------------------------------ CG at a node
  std::function<void(const char *, double, double, double, double, bool)> chkHook;   // (set in run())
  cg::CgOptions nodeCg() const {
    cg::CgOptions c = o.cg;
    c.time_limit = std::max(0.01, unitLeft());
    c.threads = 1;
    c.log = o.log >= 2 ? 2 : 0;
    c.check_hook = chkHook;
    c.check_every = o.check_every;
    return c;
  }

  // ------------------------------------------------------------ primal side
  double score(const cg::Column &c, double lambda) const {
    if (o.dive_score == "lambda") return lambda;
    if (o.dive_score == "L2") {   // rho_a(2) = K_a(2) - log E_2(a) (theta = 0, omega = delta_2)
      const double wj = static_cast<double>(in.w[static_cast<size_t>(c.jmax)]), cc = static_cast<double>(in.c);
      return c.K[4] - std::log(wj * wj + (cc - wj) * (cc - wj));
    }
    return (lambda > 0 ? o.theta * std::log(lambda) : -1e300) + c.rigidity;
  }

  // set multicover over the pool for the residual rhs (cover rounding); returns exact-cover
  // bins (over-covered copies removed from the bins of lowest rigidity) or empty
  Bins cover(const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap, const std::vector<double> &y, double nuBar,
             const std::vector<PairRow> &pairs, int64_t fixedBins, bool &usedMip, bool atRoot = false) {
    usedMip = false;
    // reduced-cost budget (Corollary 5): an improving solution uses only columns with rc_{y'} <= beta,
    // y' = y / (1 + nuBar) dual feasible, beta = (UB - 1 - fixed) - LB(y')
    std::vector<double> ys;
    double beta = 1e300;
    const int64_t u = ub.load();
    if (!y.empty() && nuBar > -1 && std::isfinite(nuBar) && u > 0) {
      ys = y;
      const double sc = 1.0 / (1.0 + std::max(0.0, nuBar));
      for (double &v : ys) v *= sc;
      double lbd = 0;
      for (size_t i = 0; i < n; ++i) lbd += static_cast<double>(rhs[i]) * ys[i];
      for (size_t p = 0; p < pairs.size() && n + p < ys.size(); ++p) lbd += pairs[p].rhs * ys[n + p];
      beta = static_cast<double>(u - 1 - fixedBins) - lbd;
    }
    std::vector<std::pair<double, int>> cand;
    double rmin = 0;
    const size_t P = pool.size();
    for (size_t k = 0; k < P; ++k) {
      const cg::Column &c = pool[k];
      if (o.price_k_dive == 1 && pool.kExtra(k)) continue;   // the cover's pool without the k-best extras
      bool ok = !c.entries.empty(), useful = false;
      for (const auto &e : c.entries) {
        ok &= e.second <= cap[static_cast<size_t>(e.first)];
        useful |= rhs[static_cast<size_t>(e.first)] > 0;
      }
      if (!ok || !useful) continue;
      const double rc = ys.empty() ? 0.0 : cg::reducedCost(pool.dense(k), ys, pairs);
      if (rc > beta + 1e-9) continue;
      cand.emplace_back(rc, static_cast<int>(k));
      rmin = std::min(rmin, c.rigidity);
    }
    if (cand.empty() && !ys.empty()) return {};   // no improving cover in the pool
    std::stable_sort(cand.begin(), cand.end());
    if (static_cast<int>(cand.size()) > o.cover_max_cols) cand.resize(static_cast<size_t>(o.cover_max_cols));
    auto gamma = [&](int k) { return 1.0 - (rmin < 0 ? o.eta * pool[static_cast<size_t>(k)].rigidity / std::fabs(rmin) : 0.0); };
    std::vector<int64_t> mu(cand.size(), 0);
    bool have = false;
    if (!cand.empty() && o.cover_time > 0) {
      lp::LpOptions lo;
      // the LP relaxation of cover_mode = lp gets the cover time limit too (it had none: one cover LP at an
      // AI-1002 node ran for minutes, runs overran 600 s by up to 300 s); a limit-stopped LP falls back to the greedy cover
      lo.time_limit = std::max(0.05, std::min(atRoot ? o.cover_time : o.cover_time_node, remaining()));
      auto B = lp::makeBackend(o.cover_lp, lo);
      if (B) {
        std::vector<int> row(n, -1);
        int nr = 0;
        for (size_t i = 0; i < n; ++i)
          if (rhs[i] > 0) { row[i] = nr++; B->addRow({}, 'G', static_cast<double>(rhs[i])); }
        std::vector<int> ic;
        for (size_t q = 0; q < cand.size(); ++q) {
          const cg::Column &c = pool[static_cast<size_t>(cand[q].second)];
          lp::SparseCol sc;
          int64_t u = 1;
          for (const auto &e : c.entries) {
            const size_t i = static_cast<size_t>(e.first);
            if (row[i] < 0) continue;
            sc.idx.push_back(row[i]);
            sc.val.push_back(e.second);
            u = std::max<int64_t>(u, (rhs[i] + e.second - 1) / e.second);
          }
          ic.push_back(B->addColumn(sc, gamma(cand[q].second), static_cast<double>(u)));
        }
        if (u > 0) {   // improving covers only: at most UB - 1 - fixed bins
          lp::SparseRow card;
          for (int j : ic) { card.idx.push_back(j); card.val.push_back(1.0); }
          B->addRow(card, 'L', static_cast<double>(u - 1 - fixedBins));
        }
        const double tl = atRoot ? o.cover_time : o.cover_time_node;
        const long nl = atRoot ? o.cover_nodes : o.cover_nodes_node;
        // cover_mode = lp: the LP relaxation, rounded (what the HiGHS backend returned in, when it ignored
        // integrality under solver = simplex); mip: the MIP with the node / time limits
        const lp::Status st = o.cover_mode == "lp" ? B->solve(false) : B->solveInteger(ic, nl, std::min(tl, std::max(0.05, remaining())));
        if (st == lp::Status::Optimal || (st == lp::Status::Limit && o.cover_mode != "lp")) {
          const auto &x = B->primal();
          for (size_t q = 0; q < cand.size(); ++q) mu[q] = std::llround(x[q]);
          have = true;
          usedMip = true;
        } else if (st == lp::Status::Infeasible && !ys.empty()) {
          usedMip = true;
          return {};   // the budget columns cannot cover the residual: no improving cover in the pool
        }
      }
    }
    std::vector<int64_t> r = rhs;
    Bins S;
    if (have) {
      for (size_t q = 0; q < cand.size(); ++q)
        for (int64_t t = 0; t < mu[q]; ++t) {
          S.push_back(pool.dense(static_cast<size_t>(cand[q].second)));
          for (const auto &e : pool[static_cast<size_t>(cand[q].second)].entries) r[static_cast<size_t>(e.first)] -= e.second;
        }
    } else {   // greedy fallback: most residual weight per cost
      while (true) {
        double best = 0;
        int bq = -1;
        for (size_t q = 0; q < cand.size(); ++q) {
          double cov = 0;
          for (const auto &e : pool[static_cast<size_t>(cand[q].second)].entries)
            cov += static_cast<double>(std::min<int64_t>(e.second, std::max<int64_t>(0, r[static_cast<size_t>(e.first)]))) *
                   static_cast<double>(in.w[static_cast<size_t>(e.first)]);
          cov /= gamma(cand[q].second);
          if (cov > best) { best = cov; bq = static_cast<int>(q); }
        }
        if (bq < 0) break;
        S.push_back(pool.dense(static_cast<size_t>(cand[static_cast<size_t>(bq)].second)));
        for (const auto &e : pool[static_cast<size_t>(cand[static_cast<size_t>(bq)].second)].entries) r[static_cast<size_t>(e.first)] -= e.second;
      }
    }
    // uncovered items (greedy, or a MIP over too few columns): FFD on the rest
    Instance rest;
    rest.c = in.c;
    std::vector<size_t> map;
    for (size_t i = 0; i < n; ++i)
      if (r[i] > 0) { rest.w.push_back(in.w[i]); rest.d.push_back(r[i]); map.push_back(i); }
    if (!rest.w.empty()) {
      heur::Packing f = heur::ffd(rest);
      for (const auto &b : f.bins) {
        std::vector<int32_t> a(n, 0);
        for (size_t k = 0; k < map.size(); ++k) a[map[k]] = b[k];
        S.push_back(a);
      }
      for (size_t k = 0; k < map.size(); ++k) r[map[k]] = 0;
    }
    return trim(std::move(S), r);
  }

  // over-coverage (r_i < 0): delete the excess copies from the bins of lowest rigidity; drop empty bins
  Bins trim(Bins S, std::vector<int64_t> r) const {
    std::vector<double> rig(S.size());
    for (size_t b = 0; b < S.size(); ++b) {
      const int k = pool.find(S[b]);
      rig[b] = k >= 0 ? pool[static_cast<size_t>(k)].rigidity : 0.0;
    }
    std::vector<size_t> ord(S.size());
    for (size_t b = 0; b < S.size(); ++b) ord[b] = b;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return rig[a] < rig[b]; });
    for (size_t i = 0; i < n; ++i)
      for (size_t q = 0; q < ord.size() && r[i] < 0; ++q) {
        auto &a = S[ord[q]];
        const int64_t t = std::min<int64_t>(a[i], -r[i]);
        a[i] -= static_cast<int32_t>(t);
        r[i] += t;
      }
    Bins out;
    for (auto &a : S) {
      bool nz = false;
      for (int32_t v : a) nz |= v != 0;
      if (nz) out.push_back(std::move(a));
    }
    return out;
  }

  // completion of a residual by the SS-portfolio (leftover repacking after a dive)
  Bins repack(const std::vector<int64_t> &rhs) const {
    Instance rest;
    rest.c = in.c;
    rest.name = in.name + "-rest";
    std::vector<size_t> map;
    for (size_t i = 0; i < n; ++i)
      if (rhs[i] > 0) { rest.w.push_back(in.w[i]); rest.d.push_back(rhs[i]); map.push_back(i); }
    Bins out;
    if (rest.w.empty() || remaining() < 2.0) return out;   // deadline
    heur::Portfolio P = heur::runPortfolio(rest, heur::variantsByName(o.cg.pf_variants), 1.0, 1);
    if (P.best < 0) return out;
    for (const auto &b : P.runs[static_cast<size_t>(P.best)].packing.bins) {
      std::vector<int32_t> a(n, 0);
      for (size_t k = 0; k < map.size(); ++k) a[map[k]] = b[k];
      out.push_back(a);
    }
    return out;
  }

  struct DiveCtx {
    int budget = 0;
    std::vector<double> y;       // the tree node's duals scaled to dual feasibility (items | pairs)
    std::vector<PairRow> pairs;
    double beta = 1e300;         // reduced-cost budget T - LB, T = UB - 1 - fixed (Corollary 5; diveBeta)
    std::vector<double> centre;  // items only (dive children are unconstrained)
    std::vector<int> cols;       // the tree node's final LP columns (initial columns of the dive children)
    int64_t uAtStart = -1;
    std::shared_ptr<const cg::KeptGraph> graph;   // dives price over the node's kept graph
    bool sigma = false;                            // graph is the node's σ pricing graph
    SigmaAuto sgAuto;                              // node_pricer = auto, the choice per dive node
  };

  // one dive node: fixed columns, CG on the residual, completion, children (prefix or LDS)
  void diveNode(DiveCtx &C, const std::vector<std::pair<int, int32_t>> &fixed, const std::vector<int64_t> &capIn, int depth) {
    if (C.budget <= 0 || remaining() <= 0 || nowSec() >= primalEnd) return;
    --C.budget;
    { std::lock_guard<std::mutex> lk(statMu); ++R.dive_nodes; }
    Residual res = residual(fixed, capIn);
    if (!res.feasible) return;
    if (res.remaining == 0) {
      if (tryIncumbent(expand(fixed), "dive")) { std::lock_guard<std::mutex> lk(statMu); ++R.dive_improvements; }
      return;
    }
    NodeSpec sp;
    sp.rhs = res.rhs;
    sp.cap = res.cap;
    sp.ub = ub.load();
    sp.exchanges = o.exch_tree != "root";
    sp.centre = C.centre;
    sp.m1 = M1;
    sp.fixedBins = res.fixedBins;
    sp.sigma = sigmaOf(sp.ub, res.fixedSlack);
    if (sp.sigma < 0) { std::lock_guard<std::mutex> lk(statMu); ++R.dive_prunes_slack; return; }
    // at σ = 0 an improving completion is a perfect packing of the residual into
    // T' = UB - 1 - fixed full bins; with <= residual_exact items it is decided by the exact cover (a packing: the incumbent;
    // none: this dive node is abandoned; a limit: the dive continues as before)
    if (o.residual_exact > 0 && sp.sigma == 0 && M1 > 0 && sp.ub > 0 && res.remaining <= o.residual_exact) {
      std::vector<int64_t> w, cnt;
      std::vector<size_t> map;
      for (size_t i = 0; i < n; ++i)
        if (res.rhs[i] > 0) { w.push_back(in.w[i]); cnt.push_back(res.rhs[i]); map.push_back(i); }
      const ExactCoverResult X = exactCover(w, cnt, M1, sp.ub - 1 - res.fixedBins, o.deterministic ? 1e9 : std::min(o.residual_time, remaining()),
                                            o.deterministic ? o.residual_nodes : 0);
      {
        std::lock_guard<std::mutex> lk(statMu);
        ++R.resid_calls;
        R.t_resid += X.t;
        ++(X.status == "found" ? R.resid_found : X.status == "infeasible" ? R.resid_infeasible : R.resid_limit);
      }
      if (X.status == "found") {
        Bins s = expand(fixed);
        for (const auto &b : X.bins) {
          std::vector<int32_t> a(n, 0);
          for (size_t k = 0; k < map.size(); ++k) a[map[k]] = b[k];
          s.push_back(std::move(a));
        }
        if (tryIncumbent(s, "residual-exact")) { std::lock_guard<std::mutex> lk(statMu); ++R.dive_improvements; }
        return;
      }
      if (X.status == "infeasible") return;
    }
    sp.cols = C.cols;
    if (C.graph) { sp.graph = C.graph; sp.exchanges = false; sp.sigma_graph = C.sigma; }
    cg::CgOptions co = nodeCg();
    if (o.price_k_dive > 0) co.price_k = o.price_k_dive;   // k-best pricing off in dive nodes (price_k_dive = 1)
    if (C.sigma) co.graph_bits = o.sigma_bits;
    // node_pricer = auto, the pricer of this dive node (σ = 0 within the σ = 0 node's subtree)
    int autoDive = -1;   // 1 DAG pass, 0 window, -1 not auto
    if (!C.graph && C.sgAuto.on && sp.sigma == 0) {
      autoDive = predictSigma(C.sgAuto.arcs, nullptr) ? 1 : 0;
      if (autoDive == 1) {
        if (!C.sgAuto.graph) C.sgAuto.graph = compactSigma(C.sgAuto.mask.get(), nullptr);
        sp.graph = C.sgAuto.graph;
        sp.sigma_graph = true;
        sp.exchanges = false;
        co.graph_bits = o.sigma_bits;
      }
    }
    // node_pricer = split, the type-split pricer at σ = 0 dive nodes (the root's dives included)
    const bool splitDive = o.node_pricer == "split" && !sp.graph && sp.sigma == 0 && M1 > 0 && o.cg.slack_mode == "full";
    sp.split = splitDive;
    if (primalEnd < 1e299) co.time_limit = std::max(0.01, std::min(co.time_limit, primalEnd - nowSec()));
    cg::CgResult cr = cg::runColGen(in, D, co, pool, &sp);
    {
      std::lock_guard<std::mutex> lk(statMu);
      if (splitDive) { ++R.split_dive_nodes; addSplitStats(cr); }
      if (autoDive >= 0) {
        ++(autoDive ? R.auto_dive_sigma : R.auto_dive_window);
        (autoDive ? R.t_dive_sigma : R.t_dive_window) += cr.t_total;
      }
      if (sp.sigma == 0 && !sp.graph && M1 > 0 && o.cg.slack_mode == "full") { R.win_dp_runs += cr.window_dp; R.win_calls += cr.exact_calls; }
      R.cg_iters_total += cr.iters;
      R.cols_total += cr.cols_added;
      R.primal_iters += cr.iters;
      addPricingStats(cr);
    }
    const int64_t u = ub.load();
    if (u > 0 && cr.lb >= u) { std::lock_guard<std::mutex> lk(statMu); ++R.dive_prunes_budget; return; }
    if (cr.status == "timeout" || cr.lambda.empty()) return;
    // integral -> incumbent; else completion by cover rounding and by the portfolio
    bool integral = true;
    for (const auto &l : cr.lambda) integral &= std::fabs(l.second - std::round(l.second)) <= kFrac;
    Bins base = expand(fixed);
    if (cr.lp_infeasible || cr.art_left) return;   // no solution of the dive node's master (or artificials left)
    if (integral) {
      Bins s = base;
      for (const auto &l : cr.lambda)
        for (long t = 0; t < std::lround(l.second); ++t) s.push_back(pool.dense(static_cast<size_t>(l.first)));
      if (tryIncumbent(s, "dive-integral")) { std::lock_guard<std::mutex> lk(statMu); ++R.dive_improvements; }
      return;
    }
    bool mip;
    Bins S = cover(res.rhs, res.cap, cr.duals, cr.nu_bar, {}, res.fixedBins, mip);
    if (!S.empty()) {
      Bins s = base;
      s.insert(s.end(), S.begin(), S.end());
      if (tryIncumbent(s, "dive-cover")) { std::lock_guard<std::mutex> lk(statMu); ++R.dive_improvements; }
    }
    {
      Bins p = repack(res.rhs);
      Bins s2 = base;
      s2.insert(s2.end(), p.begin(), p.end());
      if (!p.empty() && tryIncumbent(s2, "dive-repack")) { std::lock_guard<std::mutex> lk(statMu); ++R.dive_improvements; }
    }
    std::map<int, double> lam(cr.lambda.begin(), cr.lambda.end());
    children(C, fixed, cr.cap, S, lam, depth, res.rhs, res.fixedBins);
  }

  // the LP support as a dive selection: columns by the dive score, copies (max(1, floor(lambda)))
  // packed while they fit the residual demand (used when the cover is not improving)
  Bins lpSelection(const std::map<int, double> &lam, const std::vector<int64_t> &rhs) const {
    std::vector<std::pair<double, int>> ord;
    for (const auto &l : lam)
      if (l.second > kFrac) ord.emplace_back(-score(pool[static_cast<size_t>(l.first)], l.second), l.first);
    std::stable_sort(ord.begin(), ord.end());
    std::vector<int64_t> r = rhs;
    Bins out;
    for (const auto &o2 : ord) {
      const int k = o2.second;
      const long copies = std::max(1L, static_cast<long>(std::floor(lam.at(k) + kFrac)));
      for (long t = 0; t < copies; ++t) {
        bool fits = true;
        for (const auto &e : pool[static_cast<size_t>(k)].entries) fits &= e.second <= r[static_cast<size_t>(e.first)];
        if (!fits) break;
        for (const auto &e : pool[static_cast<size_t>(k)].entries) r[static_cast<size_t>(e.first)] -= e.second;
        out.push_back(pool.dense(static_cast<size_t>(k)));
      }
    }
    return out;
  }

  // dive children of a node: S = the cover (exact cover of the residual) when it is improving, else
  // the LP support packed within the residual (lpSelection); prefixes at {1, .75, .5} of S by D
  void children(DiveCtx &C, const std::vector<std::pair<int, int32_t>> &fixed, const std::vector<int64_t> &capIn, const Bins &S0,
                const std::map<int, double> &lam, int depth, const std::vector<int64_t> &rhs, int64_t fixedBins, Bins *guide = nullptr) {
    const int64_t u0 = ub.load();
    const bool coverImproving = !S0.empty() && (u0 <= 0 || fixedBins + static_cast<int64_t>(S0.size()) < u0);
    if (!coverImproving && !S0.empty() && !C.y.empty() && u0 > 0 && C.beta < 1e299 && guide && C.pairs.empty()) {
      // as stated: at a tree node without branching rows, a non-improving cover S
      // (fixed + |S| >= UB) has Σ_S c̄_π > β_{UB-1}(π) = UB - 1 - fixed - d̄·π for the Farley-scaled RMP duals π (c102); the proper
      // prefixes at {.75, .5} of the dive order are measured separately (c102p). (The dive context's budget C.beta is this β with
      // dive_beta_fixed = on; with off (root-cut-loop) it ignores the fixed bins: valid, looser by `fixed`.)
      double dpi = 0;
      for (size_t i = 0; i < n; ++i) dpi += static_cast<double>(rhs[i]) * C.y[i];
      const double betaChk = static_cast<double>(u0 - 1 - fixedBins) - dpi;
      std::vector<std::pair<double, double>> rs;   // (-score, rc)
      for (const auto &a : S0) {
        const int k = pool.find(a);
        auto it = k >= 0 ? lam.find(k) : lam.end();
        const double l = it == lam.end() ? 0.0 : it->second;
        rs.emplace_back(k >= 0 ? -score(pool[static_cast<size_t>(k)], l) : 0.0, cg::reducedCost(a, C.y, C.pairs));
      }
      std::stable_sort(rs.begin(), rs.end(), [](const auto &x, const auto &y) { return x.first < y.first; });
      std::lock_guard<std::mutex> lk(statMu);
      for (double frac : {1.0, 0.75, 0.5}) {
        const size_t len = static_cast<size_t>(std::ceil(frac * static_cast<double>(rs.size())));
        double sum = 0;
        for (size_t q = 0; q < len; ++q) sum += rs[q].second;
        thAddV(frac == 1.0 ? "c102" : "c102p", !(sum > betaChk + 1e-9), sum - betaChk - 1e-9, true);
      }
    }
    const Bins S = coverImproving ? S0 : lpSelection(lam, rhs);
    if (guide) *guide = S;
    if (C.budget <= 0 || S.empty()) return;
    // the bins of S as pool columns, sorted by the dive score (columns with lambda > 0 first)
    struct It { int k; double key; bool pos; };
    std::vector<It> items;
    for (const auto &a : S) {
      const int k = pool.insert(a).first;
      auto it = lam.find(k);
      const double l = it == lam.end() ? 0.0 : it->second;
      items.push_back({k, score(pool[static_cast<size_t>(k)], l), l > 0});
    }
    std::stable_sort(items.begin(), items.end(), [](const It &a, const It &b) { return a.pos != b.pos ? a.pos : a.key > b.key; });
    auto budgetOk = [&](const std::vector<int> &pref) {   // Corollary 5 and Theorem 6 (exact cover: e = 0)
      double rcSum = 0;
      i128 slack = 0;
      for (int k : pref) {
        if (!C.y.empty()) rcSum += cg::reducedCost(pool.dense(static_cast<size_t>(k)), C.y, C.pairs);
        slack += M1 - pool[static_cast<size_t>(k)].load;
      }
      if (rcSum > C.beta + 1e-9) { std::lock_guard<std::mutex> lk(statMu); ++R.dive_prunes_budget; return false; }
      const int64_t sg = sigmaOf(ub.load());
      if (M1 > 0 && slack > (i128) sg) { std::lock_guard<std::mutex> lk(statMu); ++R.dive_prunes_slack; return false; }
      return true;
    };
    if (o.dive == "lds") {   // single-column dive: fix one copy of the best column, backtrack <= B times
      int tried = 0;
      for (const auto &it : items) {
        if (C.budget <= 0 || tried > o.lds_backtracks) break;
        ++tried;
        if (!budgetOk({it.k})) continue;
        auto f = fixed;
        f.emplace_back(it.k, 1);
        diveNode(C, f, capIn, depth + 1);
        if (ub.load() > 0 && ub.load() < C.uAtStart) break;
      }
      return;
    }
    for (double frac : {1.0, 0.75, 0.5}) {   // fraction 1 of an improving cover is the cover itself (already a candidate)
      if (C.budget <= 0) break;
      const size_t len = static_cast<size_t>(std::ceil(frac * static_cast<double>(items.size())));
      if (len == 0 || (coverImproving && len >= items.size())) continue;
      std::vector<int> pref;
      for (size_t q = 0; q < len; ++q) pref.push_back(items[q].k);
      if (!budgetOk(pref)) continue;
      auto f = fixed;
      std::map<int, int32_t> add;
      for (int k : pref) ++add[k];
      for (const auto &a : add) f.emplace_back(a.first, a.second);
      diveNode(C, f, capIn, depth + 1);
    }
  }

  // cover heuristic + dives at a tree node; duals y over [items | pairs] (RMP duals),
  // nuBar the last exact value at them (for the budget)
  // guide (out): the dive selection of this node (branching order, "agreeing with the incumbent dive")
  // tCover / tDives (out): the time of the cover heuristic and of the dives (nodes.csv time split)
  void primal(const Node &nd, const Residual &res, const cg::CgResult &cr, int budget, bool atRoot = false, Bins *guide = nullptr,
              double *tCover = nullptr, double *tDives = nullptr, bool doCover = true) {
    if (!o.primal) return;
    const double tp = nowSec();
    Bins S;
    if (doCover) {   // the vertex restarts dive only (the cover does not depend on the vertex)
      { std::lock_guard<std::mutex> lk(statMu); ++R.cover_calls; R.primal_iters += 20; }
      bool mip = false;
      S = cover(res.rhs, res.cap, cr.duals, cr.nu_bar, nd.pairs.empty() ? std::vector<PairRow>{} : nodePairs(nd), res.fixedBins, mip, atRoot);
      Bins s = expand(nd.fixed);
      s.insert(s.end(), S.begin(), S.end());
      const bool imp = !S.empty() && tryIncumbent(s, "cover");
      std::lock_guard<std::mutex> lk(statMu);
      R.cover_improvements += imp;
      R.cover_mip += mip;
      R.cover_greedy += !mip;
    }
    const double tc = nowSec() - tp;
    if (tCover) *tCover = tc;
    const int64_t u = ub.load();
    if (budget <= 0 && guide && !cr.lambda.empty()) {   // no dives, but the branching guide (the dive selection)
      const bool coverImproving = !S.empty() && (u <= 0 || res.fixedBins + static_cast<int64_t>(S.size()) < u);
      std::map<int, double> lam(cr.lambda.begin(), cr.lambda.end());
      *guide = coverImproving ? S : lpSelection(lam, res.rhs);
    }
    if (o.dive != "off" && budget > 0 && !(u > 0 && nd.lb >= u)) {
      DiveCtx C;
      C.budget = budget;
      C.uAtStart = u;
      C.pairs = nd.pairs.empty() ? std::vector<PairRow>{} : nodePairs(nd);
      if (!cr.duals.empty() && cr.nu_bar > -1 && std::isfinite(cr.nu_bar)) {
        const double s = 1.0 / (1.0 + std::max(0.0, cr.nu_bar));
        C.y = cr.duals;
        for (double &v : C.y) v *= s;
        double lbDual = 0;
        for (size_t i = 0; i < n; ++i) lbDual += static_cast<double>(res.rhs[i]) * C.y[i];
        for (size_t p = 0; p < C.pairs.size(); ++p) lbDual += C.pairs[p].rhs * C.y[n + p];
        C.beta = diveBeta(u, o.dive_beta_fixed ? res.fixedBins : 0, lbDual);   // Corollary 5, beta = UB - 1 - fixed - d̄·y
        if (o.dive_hook) o.dive_hook(u, o.dive_beta_fixed ? res.fixedBins : 0, lbDual, C.beta);
      }
      C.cols = cr.lpCols;
      if (const auto tg = treeGraph(); (gSpace() || o.zg != "off") && (nd.g || tg)) C.graph = nd.g ? nd.g : tg;
      if (tlSigmaG && !C.graph) { C.graph = tlSigmaG; C.sigma = true; }   // dives priced the same way
      if (tlSgAuto.on && !C.graph) C.sgAuto = tlSgAuto;                   // dives choose per dive node
      C.centre.assign(cr.duals.begin(), cr.duals.begin() + static_cast<long>(std::min(n, cr.duals.size())));
      if (C.centre.size() != n) C.centre.clear();
      std::map<int, double> lam(cr.lambda.begin(), cr.lambda.end());
      { std::lock_guard<std::mutex> lk(statMu); ++R.dives; }
      children(C, nd.fixed, cr.cap, S, lam, nd.depth, res.rhs, res.fixedBins, guide);
    }
    const double tt = nowSec() - tp;
    if (tDives) *tDives = tt - tc;
    std::lock_guard<std::mutex> lk(statMu);
    R.t_primal += tt;
    R.t_cover += tc;
    R.t_dives += tt - tc;
    if (atRoot) R.t_root_dives += tt - tc;   // the root's dives (first dive and the vertex restarts), apart from tree dives
  }

  // the node's pair rows with residual rhs (fixed copies subtracted)
  std::vector<PairRow> nodePairs(const Node &nd) const {
    std::vector<PairRow> pr = nd.pairs;
    for (auto &p : pr)
      for (const auto &f : nd.fixed)
        if (hits(pool[static_cast<size_t>(f.first)], p)) p.rhs -= f.second;
    return pr;
  }
  int32_t fixedCopies(const Node &nd, int k) const {
    int32_t c = 0;
    for (const auto &f : nd.fixed)
      if (f.first == k) c += f.second;
    return c;
  }

  void nodeRow(const Node &nd, const cg::CgResult *cr, int64_t lb, const char *status, const NodeTimes &T = NodeTimes()) {
    {   // the deterministic replay hash (id, depth, lb, status, CG iterations, columns, z_RMP to 1e-6)
      std::lock_guard<std::mutex> lk(logMu);
      auto mix = [&](uint64_t v) { nodesHash ^= v; nodesHash *= 1099511628211ULL; };
      mix(static_cast<uint64_t>(nd.id));
      mix(static_cast<uint64_t>(nd.depth));
      mix(static_cast<uint64_t>(lb));
      for (const char *c = status; *c; ++c) mix(static_cast<uint64_t>(*c));
      if (cr) { mix(static_cast<uint64_t>(cr->iters)); mix(static_cast<uint64_t>(cr->cols_added)); mix(static_cast<uint64_t>(std::llround(cr->z_rmp * 1e6))); }
    }
    if (!csv) return;
    // the node profile (gaps w.r.t. the node's improving target T = UB - 1 - fixed, residual; empty when n.a.)
    auto g = [](double v, double t) {
      char b[32];
      if (!std::isfinite(v) || !std::isfinite(t)) return std::string();
      std::snprintf(b, sizeof b, "%.9g", v - t);
      return std::string(b);
    };
    static const cg::CgResult none;
    const cg::CgResult &c = cr ? *cr : none;
    const double tt = std::isfinite(c.target) ? c.target : std::numeric_limits<double>::quiet_NaN();
    const std::string zf = g(c.z_first, tt), lf = g(c.lb_first, tt), zT = g(c.z_at_T, tt), lT = g(c.lb_at_T, tt);
    const std::string zE = cr ? g(c.z_rmp, tt) : std::string(), lE = cr ? g(c.farley, tt) : std::string();
    std::lock_guard<std::mutex> lk(csvMu);
    std::fprintf(csv, "%s,%ld,%d,%d,%ld,%ld,%d,%lld,%s,%zu,%zu,%ld,%.4f,%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%ld,%s,%s,", in.name.c_str(), nd.id, nd.depth,
                 nd.fsize, cr ? cr->iters : 0L, cr ? cr->fknap_calls : 0L, nd.fsize > 0 ? 1 : 0, (long long) lb, status, nd.pairs.size(),
                 nd.fixed.size(), cr ? cr->itemfix_fixed : 0L, elapsed(), cr ? cr->warm : -1, cr ? cr->t_lp : 0.0, cr ? cr->t_pricing : 0.0,
                 T.cover, T.dives, T.enumK, T.enumIp, T.enumSize, T.enumVerdict.c_str(), T.sizes.c_str());
    std::fprintf(csv, "%.5f,%.5f,%.5f,%.5f,%.5f,%ld,%ld,%ld,%ld,%lld,%lld,%lld,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%s,%d,%d,",
                 tlProf.t0 > 0 ? nowSec() - tlProf.t0 : 0.0, c.t_total, c.t_init, tlProf.rebuild, c.t_lp_first, c.exact_calls, c.heuristic_rounds,
                 c.misprices, c.cols_added, c.kernel_calls, c.bb_nodes, c.window_dp, c.t_pr_kernel, c.t_pr_window, c.t_pr_fknap, c.t_pr_dpfb,
                 c.t_pr_bb, c.t_pr_graph, c.t_pr_filter, c.t_pr_heur, c.t_pr_stab, c.t_pr_pi, c.t_pr_cert, cr ? c.status.c_str() : "-",
                 tlProf.cuts, tlProf.primal);
    if (std::isfinite(tt))
      std::fprintf(csv, "%.0f,%ld,%.5f,%ld,%s,%s,%s,%s,%s,%s,", tt, c.it_T, c.t_at_T, c.it_T >= 0 ? c.iters - c.it_T : -1L, zf.c_str(), lf.c_str(),
                   zT.c_str(), lT.c_str(), zE.c_str(), lE.c_str());
    else
      std::fprintf(csv, ",-1,-1,-1,,,,,,,");
    if (tlProf.probe.empty()) std::fprintf(csv, ",,,,,,,,");
    else
      std::fprintf(csv, "%s,%ld,%.5f,%.5f,%.9g,%.9g,%.6g,%d,", tlProf.probe.c_str(), tlProf.probe_iters, tlProf.probe_t, tlProf.probe_t_dag, tlProf.probe_z,
                   tlProf.probe_lb, tlProf.probe_nu, tlProf.probe_bits);
    std::fprintf(csv, "%lld,%d,%.5f,%lld,%.5f,", (long long) tlProf.sg_arcs, tlProf.sg_compact, tlProf.t_sg_filter, (long long) tlProf.mask_kept, tlProf.t_mask);
    std::fprintf(csv, "%s,%.6g,%.6g,%.4g,", tlProf.pricer.c_str(), tlProf.pred_sigma, tlProf.pred_window, tlProf.r_win);
    std::fprintf(csv, "%d,%.6g,%.6g,%ld,%d,%s,", c.prec, c.prec_delta0, c.prec_eps, c.prec_iters, c.prec_lp, c.safeguard_why.c_str());
    std::fprintf(csv, "%lld,%d,%.5f,%.5f,%lld,%d,%d,%d,%s,%s,%lld,%d,%lld,%.5f,%d,%d,%ld,%d,%ld\n", c.split_calls, c.split_maxK, c.split_t_dp, c.split_t_enum,
                 c.split_nodes, tlProf.cut_rounds, tlProf.cut_added, tlProf.cut_active, tlProf.cut_lift.c_str(), tlProf.cut_outcome.c_str(), c.split_capped,
                 c.lb_capped ? 1 : 0, c.split_fb_calls, c.split_fb_t, c.lb_fallback ? 1 : 0, c.below_T, c.below_T_iters, c.tmp_deferred, c.tmp_cols);
  }

  // a mip closure as a residual instance (types with demand > 0; claim: no solution with <= T bins)
  std::mutex dumpMu;
  long dumpK = 0;
  void mipDump(const std::vector<int64_t> &rhs, int64_t T, const std::string &where, const std::string &verdict) {
    if (o.mip_dump.empty() || T < 0) return;
    std::lock_guard<std::mutex> lk(dumpMu);
    const std::string base = o.mip_dump + "/" + in.name + "__" + std::to_string(dumpK++);
    if (FILE *f = std::fopen((base + ".txt").c_str(), "w")) {
      long nt = 0;
      for (size_t i = 0; i < n; ++i) nt += rhs[i] > 0;
      std::fprintf(f, "%ld\n%lld\n", nt, (long long) in.c);
      for (size_t i = 0; i < n; ++i)
        if (rhs[i] > 0) std::fprintf(f, "%lld %lld\n", (long long) in.w[i], (long long) rhs[i]);
      std::fclose(f);
    }
    const std::string idx = o.mip_dump + "/" + in.name + "__index.csv";
    const bool fresh = !std::ifstream(idx).good();
    if (FILE *f = std::fopen(idx.c_str(), "a")) {
      if (fresh) std::fprintf(f, "instance,file,T,where,verdict,time_s\n");
      std::fprintf(f, "%s,%s.txt,%lld,%s,%s,%.3f\n", in.name.c_str(), base.c_str(), (long long) T, where.c_str(), verdict.c_str(), elapsed());
      std::fclose(f);
    }
  }

  // the graph IP of a σ = 0 problem on a kept graph H (claim when it closes: no cover of rhs by <= T paths of H):
  // HiGHS (the arc-flow MIP; its closures dumped with H for gcheck) or gcheck (the engine's certified search). verdicts:
  // HiGHS ones (infeasible | optimal | coverage | empty | limit ...) or gc-infeasible | gc-feasible | gc-limit
  GfResult graphIp(std::shared_ptr<const cg::KeptGraph> H, const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap, int64_t T,
                   double timeLimit, const std::string &where) {
    if (o.gip == "gcheck") {
      GCheckResult C = gcheck(in, H, rhs, cap, T, timeLimit, o.cg);
      GfResult G;
      G.status = "ok";
      G.verdict = C.verdict == "infeasible" ? "gc-infeasible" : C.verdict == "feasible" ? "gc-feasible" : "gc-limit";
      G.bins = C.bins;
      G.t_ip = C.t;
      std::lock_guard<std::mutex> lk(statMu);
      ++R.gcheck_calls;
      R.t_gcheck += C.t;
      ++(C.verdict == "infeasible" ? R.gcheck_infeasible : C.verdict == "feasible" ? R.gcheck_feasible : R.gcheck_limit);
      return G;
    }
    GfResult G = arcFlowGraph(in, *H, rhs, cap, T, true, "ip", timeLimit, o.gf_presolve_max);
    if (!o.mip_dump.empty() && (G.verdict == "infeasible" || G.verdict == "optimal")) {
      const int64_t Tc = G.verdict == "infeasible" ? T : static_cast<int64_t>(G.bins.size()) - 1;   // optimal: none with fewer bins
      std::lock_guard<std::mutex> lk(dumpMu);
      const std::string base = o.mip_dump + "/" + in.name + "__g" + std::to_string(R.gip_dumps++);
      if (gcheckSave(base + ".gc", in.path, rhs, cap, Tc, *H)) {
        const std::string idx = o.mip_dump + "/" + in.name + "__gindex.csv";
        const bool fresh = !std::ifstream(idx).good();
        if (FILE *f = std::fopen(idx.c_str(), "a")) {
          if (fresh) std::fprintf(f, "instance,file,T,where,verdict,arcs,time_s\n");
          std::fprintf(f, "%s,%s.gc,%lld,%s,%s,%lld,%.3f\n", in.name.c_str(), base.c_str(), (long long) Tc, where.c_str(), G.verdict.c_str(),
                       (long long) H->itemArcs, elapsed());
          std::fclose(f);
        }
      }
    }
    return G;
  }

  // (gip_check): a graph IP's "infeasible" verdict re-decided by the engine's certified search on the same graph: gc-infeasible
  // (closes, certificate gcheck), gc-feasible (its cover in bins: the IP's verdict was wrong), gc-limit (no closure)
  void confirmGip(GfResult &G, std::shared_ptr<const cg::KeptGraph> H, const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap, int64_t T,
                  double timeLimit) {
    if (!o.gip_check || G.verdict != "infeasible") return;
    GCheckResult C = gcheck(in, H, rhs, cap, T, std::max(0.05, std::min(timeLimit, remaining())), o.cg);
    G.verdict = C.verdict == "infeasible" ? "gc-infeasible" : C.verdict == "feasible" ? "gc-feasible" : "gc-limit";
    if (!C.bins.empty()) G.bins = C.bins;
    G.t_ip += C.t;
    std::lock_guard<std::mutex> lk(statMu);
    ++R.gcheck_calls;
    R.t_gcheck += C.t;
    ++(C.verdict == "infeasible" ? R.gcheck_infeasible : C.verdict == "feasible" ? R.gcheck_feasible : R.gcheck_limit);
  }
  // a closure resting on a HiGHS status is not taken with gip_check on
  bool mipClosureOff(const char *cert) const { return o.gip_check && !std::strcmp(cert, "mip"); }

  // a node that can be neither closed with a certificate nor branched on stays open: its bound joins the open
  // bounds (the final LB) and the instance cannot be declared optimal unless the incumbent meets that bound
  void unresolved(const Node &nd, const cg::CgResult *cr, int64_t lb, const char *why) {
    nodeRow(nd, cr, lb, "unresolved");
    if (o.log >= 1) std::fprintf(stderr, "bp %s: node %ld unresolved (%s), lb %lld\n", in.name.c_str(), nd.id, why, (long long) lb);
    {
      std::lock_guard<std::mutex> lk(statMu);
      ++R.unresolved_nodes;
      if (R.unresolved_why.empty()) R.unresolved_why = why;
    }
    std::lock_guard<std::mutex> lk(qMu);
    activeLbPush(lb);
  }
  // the certificate behind a finish verdict (gNode, graphNode, fixNode): integer (empty graph,
  // uncoverable type), bound (certified cut bound), mip (HiGHS on the arc-flow model over a graph), none (not a closure)
  static const char *certOfVerdict(const std::string &v) {
    static const char *integer[] = {"empty", "coverage", "gfix-empty", "gfix-coverage", "gip-empty", "gip-coverage", "closed-empty", "closed-coverage"};
    static const char *mip[] = {"infeasible", "optimal", "gip-infeasible", "gip-optimal", "closed-ip-infeasible", "closed-ip-optimal", "ip-infeasible",
                                "ip-packing"};
    for (const char *k : integer) if (v == k) return "integer";
    for (const char *k : mip) if (v == k) return "mip";
    if (v == "cuts") return "bound";
    if (v == "gc-infeasible") return "gcheck";   // the engine's certified search on the node's graph
    return "none";
  }

  // ------------------------------------------------------------ queued nodes
  std::shared_ptr<const WarmC> compactOf(const Warm &W) const {
    auto C = std::make_shared<WarmC>();
    C->duals.assign(W.duals.begin(), W.duals.end());
    C->rows = W.rows;
    C->cuts = W.cuts;
    C->lpSize = static_cast<int>(W.cols.size());
    const size_t ne = W.exch.size(), nc = W.cols.size();
    if (W.bc.size() >= n + ne + nc && W.br.size() >= n) {
      const size_t mp = W.bc.size() - n - ne - nc;
      if (W.br.size() == n + mp) {
        C->basis = true;
        C->mParent = static_cast<int>(mp);
        for (size_t i = 0; i < n; ++i) if (W.bc[i] == 0) C->basicSlack.push_back(static_cast<int>(i));
        for (size_t p = 0; p < mp; ++p) if (W.bc[n + p] == 0) C->basicArt.push_back(static_cast<int>(p));
        for (size_t e = 0; e < ne; ++e) if (W.bc[n + mp + e] == 0) C->basicExch.push_back(static_cast<int>(e));
        for (size_t q = 0; q < nc; ++q) if (W.bc[n + mp + ne + q] == 0) C->basicPool.push_back(W.cols[q]);
        for (size_t r = 0; r < W.br.size(); ++r) if (W.br[r] == 0) C->basicRows.push_back(static_cast<int>(r));
      }
    }
    if (!C->basis) C->mParent = static_cast<int>(W.duals.size() >= n ? W.duals.size() - n : 0);
    return C;
  }
  // a pool column is a pattern of the node: caps, Ryan-Foster rules, count caps, slack filter (ColGen capOk / slackOk)
  bool compatible(const cg::Column &c, const std::vector<int64_t> &cap, const std::vector<PairRow> &prs, const std::vector<int64_t> &rhs,
                  int64_t sg) const {
    if (c.entries.empty()) return false;
    for (const auto &e : c.entries)
      if (e.second > cap[static_cast<size_t>(e.first)]) return false;
    if (M1 > 0 && sg < std::numeric_limits<int64_t>::max() / 8 && M1 - c.load > sg) return false;
    for (const auto &p : prs) {
      if (p.k > 0) {
        if (p.sense == 'L' && p.rhs <= 1e-9 && cg::rowHits(p, c.entries)) return false;
        continue;
      }
      const bool apart = p.sense == 'L' && p.rhs <= 1e-9;
      const bool together = p.sense == 'G' && p.rhs >= 1 - 1e-9 && rhs[static_cast<size_t>(p.i)] == 1 && rhs[static_cast<size_t>(p.j)] == 1;
      if (!apart && !together) continue;
      bool hi = false, hj = false;
      for (const auto &e : c.entries) { hi |= e.first == p.i; hj |= e.first == p.j; }
      if ((apart && hi && hj) || (together && hi != hj)) return false;
    }
    return true;
  }
  // the warm start of a queued node from its parent's compact basis: the parent's basic columns, then the
  // compatible pool columns with the lowest reduced cost at the parent's duals (ties: pool order) up to the
  // parent's LP size; the basis in the parent's layout (ColGen extends it by the new row)
  void rebuild(const Node &nd, const WarmC &C, const Residual &res, const std::vector<PairRow> &prs, const std::vector<cg::BoundedCol> &bnd,
               NodeSpec &sp) const {
    std::vector<double> y(C.duals.begin(), C.duals.end());
    const size_t mp = static_cast<size_t>(C.mParent);
    std::vector<char> isBasic;
    std::vector<int> cols = C.basicPool;
    const size_t P = pool.size();
    isBasic.assign(P, 0);
    for (int k : cols) isBasic[static_cast<size_t>(k)] = 1;
    std::vector<std::pair<double, int>> cand;
    const size_t want = static_cast<size_t>(std::max(0, C.lpSize - static_cast<int>(cols.size())));
    if (want > 0) {
      std::vector<int64_t> cap = res.cap;
      for (const auto &p : prs)
        if (p.k > 0 && p.sense == 'L' && p.rhs <= 1e-9) cap[static_cast<size_t>(p.i)] = std::min<int64_t>(cap[static_cast<size_t>(p.i)], p.k - 1);
      for (size_t k = 0; k < P; ++k) {
        if (isBasic[k]) continue;
        const cg::Column &c = pool[k];
        if (!compatible(c, cap, prs, res.rhs, sp.sigma)) continue;
        double v = 0;
        for (const auto &e : c.entries) v += e.second * y[static_cast<size_t>(e.first)];
        for (size_t p = 0; p < mp && p < nd.pairs.size() && n + p < y.size(); ++p)
          if (cg::rowHits(nd.pairs[p], c.entries)) v += y[n + p];
        cand.emplace_back(1.0 - v, static_cast<int>(k));
      }
      if (cand.size() > want) {
        std::nth_element(cand.begin(), cand.begin() + static_cast<long>(want), cand.end());
        cand.resize(want);
      }
      std::sort(cand.begin(), cand.end());
      for (const auto &c : cand) cols.push_back(c.second);
    }
    for (const auto &b : bnd)   // bounded columns with ub > 0 are LP columns (ColGen adds them after the list)
      if (b.ub > 0) {
        const int k = pool.find(b.a);
        if (k >= 0 && (static_cast<size_t>(k) >= isBasic.size() || !isBasic[static_cast<size_t>(k)]) &&
            std::find(cols.begin(), cols.end(), k) == cols.end()) cols.push_back(k);
      }
    sp.cols = cols;
    sp.exch = rootExch;
    sp.centre = y;
    sp.centre.resize(n + prs.size(), 0.0);
    if (!C.basis) return;
    const size_t ne = rootExch.size();
    sp.basisCols.assign(n + mp + ne + cols.size(), 1);
    for (int i : C.basicSlack) sp.basisCols[static_cast<size_t>(i)] = 0;
    for (int p : C.basicArt) sp.basisCols[n + static_cast<size_t>(p)] = 0;
    for (int e : C.basicExch) if (static_cast<size_t>(e) < ne) sp.basisCols[n + mp + static_cast<size_t>(e)] = 0;
    for (size_t q = 0; q < C.basicPool.size(); ++q) sp.basisCols[n + mp + ne + q] = 0;
    sp.basisRows.assign(n + mp, 1);
    for (size_t p = 0; p < mp && p < nd.pairs.size(); ++p) sp.basisRows[n + p] = nd.pairs[p].sense == 'L' ? 2 : 1;
    for (int r : C.basicRows) sp.basisRows[static_cast<size_t>(r)] = 0;
  }

  // ------------------------------------------------------------ enumeration finish
  // y = the node's best dual-feasible point (CgResult::feas_y), beta = (UB - 1 - fixed) - rhs·y. Every solution of
  // value <= UB - 1 in the subtree uses only patterns of E = {a in A_node : rc_y(a) <= beta} (Corollary 5) with
  // slack <= sigma (Theorem 6). E is enumerated by enumknap on the scaled duals p = floor(2^30 y) (pair / count
  // duals as ceil(2^30 sigma) terms, Ryan-Foster rules as hard terms) at the threshold floor(2^30 (1 - beta)) - N_max
  // (a superset, scaling lemma), then filtered by the exact real reduced cost. The set-cover IP over E (rows >= d̄,
  // sum <= UB - 1 - fixed, lambda_a <= min_i floor(d̄_i / a_i): every exact-coverage solution of the subtree is
  // feasible; the node's branching rows are relaxed, so a solution of the IP is a packing) is solved by HiGHS:
  // infeasible -> no improving solution in the subtree; optimal -> its solution is the subtree's best (incumbent)
  // and the node is finished; a feasible point at the limit -> incumbent, branch.
  struct EnumRes {
    std::string verdict = "skip-off";
    double beta = -1, tK = 0, tIp = 0;
    long size = -1;
    bool closed = false;
    std::string sizes;   // graph finish: kept item arcs before / after each member
  };
  EnumRes enumFinish(const Node &nd, const Residual &res, const std::vector<PairRow> &prs, const std::vector<cg::BoundedCol> &bnd,
                     const cg::CgResult &cr) {
    EnumRes E;
    if (o.finish != "list") return E;
    const int64_t u = ub.load();
    E.verdict = "skip-dual";
    if (u <= 0 || cr.feas_y.size() != n + prs.size() || !std::isfinite(cr.feas_lb) || cr.cap.size() != n) return E;
    for (const auto &b : bnd)
      if (b.ub > 0) { E.verdict = "skip-bounded"; return E; }
    const int64_t T = u - 1 - res.fixedBins;
    E.beta = static_cast<double>(T) - cr.feas_lb;
    if (E.beta > o.enum_beta_max) { E.verdict = "skip-beta"; return E; }
    EnumInput I;
    I.y = cr.feas_y;
    I.rows = prs;
    I.rhs = res.rhs;
    I.cap.resize(n);
    for (size_t i = 0; i < n; ++i) I.cap[i] = std::max<int64_t>(0, std::min(cr.cap[i], res.cap[i]));
    I.beta = std::max(0.0, E.beta);
    I.sigma = sigmaOf(u, res.fixedSlack);
    I.M1 = M1;
    for (const auto &b : bnd) I.forbidden.push_back(b.a);
    I.K = o.K_enum;
    I.time = std::max(0.01, std::min(o.enum_time, remaining()));
    const double t0 = nowSec();
    EnumSet Es = enumeratePatterns(in, I);
    E.tK = nowSec() - t0;
    {
      std::lock_guard<std::mutex> lk(statMu);
      ++R.enum_calls;
      R.t_enum += E.tK;
    }
    if (Es.status != "ok" && std::getenv("LBP_DEBUG_ENUM")) {
      double pos = 0, neg = 0;
      for (size_t r = 0; r < prs.size(); ++r) (cr.feas_y[n + r] > 0 ? pos : neg) += cr.feas_y[n + r];
      std::fprintf(stderr, "enum node %ld depth %d rows %zu status %s feas_lb %.9f beta %.6f kernel %lld nodes %llu dp %d rowduals +%.6f %.6f z %.9f\n", nd.id,
                   nd.depth, prs.size(), Es.status.c_str(), cr.feas_lb, E.beta, (long long) Es.kernelCount, (unsigned long long) Es.nodes, Es.dp, pos, neg, cr.z_rmp);
      for (size_t r = 0; r < prs.size(); ++r)
        std::fprintf(stderr, "   row %c i %d j %d k %d rhs %.1f dual %.6f\n", prs[r].sense, prs[r].i, prs[r].j, prs[r].k, prs[r].rhs, cr.feas_y[n + r]);
    }
    if (Es.status != "ok") {
      E.verdict = Es.status;
      std::lock_guard<std::mutex> lk(statMu);
      ++R.enum_capped;
      return E;
    }
    E.size = static_cast<long>(Es.pats.size());
    if (std::getenv("LBP_DEBUG_ENUM"))
      std::fprintf(stderr, "enum node %ld depth %d rows %zu fixed %lld feas_lb %.9f beta %.6f kernel %lld |E| %zu nodes %llu dp %d z %.9f lb %lld\n", nd.id, nd.depth,
                   prs.size(), (long long) res.fixedBins, cr.feas_lb, E.beta, (long long) Es.kernelCount, Es.pats.size(), (unsigned long long) Es.nodes, Es.dp,
                   cr.z_rmp, (long long) cr.lb);
    { std::lock_guard<std::mutex> lk(statMu); R.enum_max = std::max(R.enum_max, E.size); }
    if (Es.pats.empty()) {   // the residual is not empty, so no improving solution exists in the subtree
      E.verdict = "empty";
      E.closed = true;
      return E;
    }
    const double t1 = nowSec();
    std::vector<int> ids;
    bool cached = false;
    {
      std::lock_guard<std::mutex> lk(enumMu);
      for (const auto &a : Es.pats) ids.push_back(enumId(a));
      std::sort(ids.begin(), ids.end());
      for (const auto &c : enumInfeasible)
        if (c.rhs == res.rhs && T <= c.T && std::includes(c.ids.begin(), c.ids.end(), ids.begin(), ids.end())) { cached = true; break; }
    }
    if (cached) {   // a cached set-cover MIP status is no certificate either
      E.tIp = nowSec() - t1;
      E.verdict = "infeasible-cached";
      E.closed = false;
      std::lock_guard<std::mutex> lk(statMu);
      R.t_enum += E.tIp;
      ++R.enum_cache_hits;
      return E;
    }
    // IP limits scaled by |E|: enum_ip_time x clamp(|E| / 1e5, 0.02, 1) s, enum_ip_nodes nodes
    const double scale = std::clamp(static_cast<double>(Es.pats.size()) / 1e5, 0.02, 1.0);
    CoverIpResult C = coverIp(in, Es.pats, res.rhs, T, o.enum_ip_nodes, std::max(0.05, std::min(o.enum_ip_time * scale, remaining())));
    E.tIp = nowSec() - t1;
    if (C.verdict == "infeasible") {
      std::lock_guard<std::mutex> lk(enumMu);
      if (enumInfeasible.size() >= 32) enumInfeasible.erase(enumInfeasible.begin());
      enumInfeasible.push_back({res.rhs, T, std::move(ids)});
    }
    { std::lock_guard<std::mutex> lk(statMu); R.t_enum += E.tIp; }
    if (!C.bins.empty()) {
      std::vector<int64_t> r = res.rhs;
      for (const auto &b : C.bins)
        for (size_t i = 0; i < n; ++i) r[i] -= b[i];
      Bins full = expand(nd.fixed);
      for (auto &b : trim(C.bins, r)) full.push_back(std::move(b));
      if (tryIncumbent(full, "enum")) { std::lock_guard<std::mutex> lk(statMu); ++R.enum_improvements; }
    }
    E.verdict = C.verdict;
    // the set-cover MIP over the enumerated patterns is not the arc-flow model: its status closes nothing
    // (a packing it finds is an incumbent; the node is closed by the bound if that packing meets it)
    E.closed = false;
    if (C.verdict != "infeasible" && C.verdict != "optimal") { std::lock_guard<std::mutex> lk(statMu); ++R.enum_ip_limit; }
    return E;
  }

  // ------------------------------------------------------------ graph finish
  // after CG at a node (the root included): beta = T - LB(y), T = UB - 1 - fixed, y = the node's best dual-feasible point;
  // when beta <= enum_beta_max, Π = {w / M1 in σ-mode (sigma of the node, Theorem 6), y (rows folded into the threshold)} on
  // the layered graph of the node's caps, then the arc-flow IP (GraphFinish.h). infeasible / empty -> no improving solution
  // in the subtree; optimal -> its solution is the subtree's best (incumbent), node finished; feasible at the limit ->
  // incumbent, branch.
  // the cut phase: subset-row rounds on the node's residual instance (the root: the
  // instance) from the node LP's columns, gf_cut_time s at the root / gf_cut_time_node at nodes. The cut LP over every
  // residual pattern, with item rows and cuts only, relaxes the subtree (branching rows and caps dropped; the cuts are valid
  // for its exact-coverage residual solutions, and every residual solution trims to one with the same bins), so a
  // certified LB_cuts > T = UB - 1 - fixed proves that the subtree has no improving solution. Returns the cut member's
  // dual over the instance's types (empty if none).
  struct CutPhase { bool proof = false; std::vector<double> pi; double lb = -1e300; };
  CutPhase cutPhase(const Residual &res, const cg::CgResult &cr, int64_t T, bool atRoot) {
    CutPhase P;
    const double tc = nowSec();
    std::vector<size_t> map;   // residual type -> instance type
    Instance sub;
    sub.c = in.c;
    sub.name = in.name + "-res";
    for (size_t i = 0; i < n; ++i)
      if (res.rhs[i] > 0) { map.push_back(i); sub.w.push_back(in.w[i]); sub.d.push_back(res.rhs[i]); }
    if (map.empty()) return P;
    std::vector<std::vector<int32_t>> cols;
    {
      std::vector<int> Pc(cr.lpCols.begin(), cr.lpCols.end());
      for (const auto &l : cr.lambda) Pc.push_back(l.first);
      std::sort(Pc.begin(), Pc.end());
      Pc.erase(std::unique(Pc.begin(), Pc.end()), Pc.end());
      for (int k : Pc) {
        const auto a = pool.dense(static_cast<size_t>(k));
        std::vector<int32_t> b(map.size());
        bool ok = true;
        for (size_t q = 0; q < map.size(); ++q) { b[q] = a[map[q]]; ok &= b[q] <= sub.d[q]; }
        for (size_t i = 0; i < n; ++i) ok &= a[i] == 0 || res.rhs[i] > 0;
        if (ok) cols.push_back(b);
      }
    }
    RootCutsOptions co;
    co.cut_time = 0;   // the deadline below is the cap
    RootCutsResult C;
    C.ub = T + 1;
    C.lb_cuts = -1e300;
    C.z_cuts = cr.z_rmp;
    const double cap = atRoot ? o.gf_cut_time : o.gf_cut_time_node;
    cutRounds(sub, std::move(cols), co, nowSec() + std::max(0.01, std::min(cap, remaining())), C);
    const double tt = nowSec() - tc;
    {
      std::lock_guard<std::mutex> lk(statMu);
      if (atRoot) {
        R.t_gf_cuts = tt;
        R.gf_cuts_lb = C.lb_cert > -1e299L ? static_cast<double>(C.lb_cert) : C.lb_cuts;
        R.gf_cuts_added = C.cuts_added;
        R.gf_cuts_rounds = C.rounds;
        R.gf_cuts_status = C.stalled ? C.status + "-stall" : C.status;
      } else {
        ++R.cut_nodes;
        R.cut_node_proofs += C.proof_cert;
        R.t_cut_nodes += tt;
      }
    }
    P.proof = C.proof_cert;
    P.lb = C.lb_cuts;
    if (!C.pi_best.empty()) {
      P.pi.assign(n, 0.0);
      for (size_t q = 0; q < map.size(); ++q) P.pi[map[q]] = C.pi_best[q];
    }
    return P;
  }

  // ------------------------------------------------------------ a tree node on its kept graph
  // At a sigma = 0 node with beta = T - LB(y) <= enum_beta_max (y the node's best dual-feasible point over its paths of G):
  // reduced-cost arc fixing on the node's graph with y (two longest-path passes; relative to G; the
  // row duals folded into the threshold), the closures (empty graph, coverage), the arc-flow IP when the reduced graph has
  // <= gf_ip_max arcs (equality rows: sigma = 0); the reduced graph is passed to the plunged child (gChild).
  EnumRes gNode(const Node &nd, const Residual &res, const std::vector<PairRow> &prs, const std::vector<cg::SrRow> &cutsN, const cg::CgResult &cr,
                const std::shared_ptr<const cg::KeptGraph> &gN, bool atRoot, std::shared_ptr<const cg::KeptGraph> &gChild) {
    EnumRes E;
    E.verdict = "skip-dual";
    const int64_t u = ub.load();
    if (atRoot && rootAltDone) { E.verdict = "alt"; return E; }
    if (!o.node_gfix || u <= 0 || cr.cap.size() != n) return E;
    if (sigmaOf(u, res.fixedSlack) != 0) { E.verdict = "skip-sigma"; return E; }
    const size_t m = prs.size(), nc = cutsN.size();
    if (cr.feas_y.size() != n + m + nc || !std::isfinite(cr.feas_lb)) return E;
    const int64_t T = u - 1 - res.fixedBins;
    E.beta = static_cast<double>(T) - cr.feas_lb;
    if (E.beta > o.enum_beta_max) { E.verdict = "skip-beta"; return E; }
    std::vector<int64_t> cap(n);
    for (size_t i = 0; i < n; ++i) cap[i] = std::max<int64_t>(0, std::min(cr.cap[i], res.cap[i]));
    double rowPlus = 0;
    for (size_t r = 0; r < m; ++r) {
      const PairRow &p = prs[r];
      if (p.k > 0 && p.sense == 'L' && p.rhs <= 1e-9) cap[static_cast<size_t>(p.i)] = std::min<int64_t>(cap[static_cast<size_t>(p.i)], p.k - 1);
      rowPlus += std::max(0.0, cr.feas_y[n + r]);
    }
    for (size_t c = 0; c < nc; ++c)   // a cut term is -|γ| floor(u·a_S) >= -|γ| floor(u·cap_S)
      rowPlus += std::fabs(std::min(0.0, cr.feas_y[n + m + c])) * static_cast<double>(cg::srFloor(cutsN[c], cap));
    const double t0 = nowSec();
    std::vector<double> y(cr.feas_y.begin(), cr.feas_y.begin() + static_cast<long>(n));
    int64_t removed = 0;
    auto H = std::make_shared<cg::KeptGraph>(filterGraphReal(in, *gN, y, E.beta, rowPlus, cap, &removed));
    E.tK = nowSec() - t0;
    E.size = H->itemArcs;
    E.sizes = "g:" + std::to_string(gN->itemArcs) + ";gfix:" + std::to_string(H->itemArcs);
    {
      std::lock_guard<std::mutex> lk(statMu);
      ++R.node_gfix;
      R.node_gfix_removed += removed;
      R.t_gf_graph += E.tK;
    }
    if (H->empty() || !graphCoverage(*H, res.rhs, cap, T, true)) {
      E.verdict = H->empty() ? "gfix-empty" : "gfix-coverage";
      E.closed = true;
      std::lock_guard<std::mutex> lk(statMu);
      ++R.node_gfix_closed;
      return E;
    }
    gChild = H;
    E.verdict = "gfix";
    if ((o.mip || o.gip == "gcheck") && H->itemArcs <= o.gf_ip_max && remaining() > 0) {   // the graph IP on the reduced graph (σ = 0)
      const double t1 = nowSec();
      GfResult G = graphIp(H, res.rhs, cap, T, std::max(0.05, std::min(o.gf_ip_time_node, unitLeft())), "node-" + std::to_string(nd.id));
      E.tIp = nowSec() - t1;
      {
        std::lock_guard<std::mutex> lk(statMu);
        ++R.node_gip;
        R.t_gf_ip += E.tIp;
        if (G.verdict == "limit" || G.verdict == "limit-inc") ++R.gf_ip_limit;
      }
      if (!G.bins.empty()) {
        std::vector<int64_t> r = res.rhs;
        for (const auto &b : G.bins)
          for (size_t i = 0; i < n; ++i) r[i] -= b[i];
        Bins full = expand(nd.fixed);
        for (auto &b : trim(G.bins, r)) full.push_back(std::move(b));
        if (tryIncumbent(full, "graph-node")) { std::lock_guard<std::mutex> lk(statMu); ++R.gf_improvements; }
      }
      if (G.verdict == "gc-infeasible") {   // certified by the engine (bound / Farkas on H)
        E.verdict = "gc-infeasible";
        E.closed = true;
        std::lock_guard<std::mutex> lk(statMu);
        ++R.node_gip_closed;
      } else if (G.verdict == "infeasible" || G.verdict == "coverage" || G.verdict == "optimal" || G.verdict == "empty") {
        E.verdict = "gip-" + G.verdict;
        E.closed = true;
        std::lock_guard<std::mutex> lk(statMu);
        ++R.node_gip_closed;
      }
    }
    return E;
  }

  // the graph members of a node (σ-graph, the node's Farley-scaled duals, the cut member) and the graph finish settings;
  // false (E.verdict set) when the node has no usable dual or beta is too large
  bool graphInput(const Residual &res, const std::vector<PairRow> &prs, const cg::CgResult &cr, const CutPhase &CP, bool atRoot, GfInput &I,
                  const std::vector<double> *&fyOut, EnumRes &E) {
    const int64_t u = ub.load();
    const int64_t T = u - 1 - res.fixedBins;
    const int64_t sg0 = sigmaOf(u, res.fixedSlack);
    // the root's full-pattern budget master (slack_mode auto at sigma = 0) has only a full-pattern dual (ColGen.h)
    const bool fullDual = cr.feas_y.empty() && prs.empty() && sg0 == 0 && cr.feas_y_full.size() == n && std::isfinite(cr.feas_lb_full);
    if (!fullDual && (cr.feas_y.size() != n + prs.size() || !std::isfinite(cr.feas_lb))) return false;
    const std::vector<double> &fy = fullDual ? cr.feas_y_full : cr.feas_y;
    const double flb = fullDual ? cr.feas_lb_full : cr.feas_lb;
    E.beta = static_cast<double>(T) - flb;
    if (E.beta > o.enum_beta_max) { E.verdict = "skip-beta"; return false; }
    I.rhs = res.rhs;
    I.cap.resize(n);
    for (size_t i = 0; i < n; ++i) I.cap[i] = std::max<int64_t>(0, std::min(cr.cap[i], res.cap[i]));
    double rowPlus = 0;
    for (size_t r = 0; r < prs.size(); ++r) {
      const PairRow &p = prs[r];
      if (p.k > 0 && p.sense == 'L' && p.rhs <= 1e-9) I.cap[static_cast<size_t>(p.i)] = std::min<int64_t>(I.cap[static_cast<size_t>(p.i)], p.k - 1);
      rowPlus += std::max(0.0, fy[n + r]);
    }
    I.T = T;
    const int64_t sg = sigmaOf(u, res.fixedSlack);
    if (M1 > 0 && sg >= 0 && sg < std::numeric_limits<int64_t>::max() / 8) {
      GfMember s;
      s.name = "sigma";
      s.load = true;
      s.sigma = sg;
      s.m1 = M1;
      I.members.push_back(s);
      I.equality = sg == 0;
    }
    GfMember m;
    m.name = fullDual ? "rmp-full" : "rmp";
    m.pi.assign(fy.begin(), fy.begin() + static_cast<long>(n));
    m.beta = std::max(0.0, E.beta);
    m.rowPlus = rowPlus;
    I.members.push_back(m);
    // the cut member: the item part of the best Farley-scaled (pi, gamma) point of the cut phase,
    // beta = T - LB_cuts (cut terms <= 0, so every pattern of an exact-coverage improving solution passes)
    if (!CP.pi.empty() && CP.lb > -1e299) {
      GfMember mc;
      mc.name = "cuts";
      mc.pi = CP.pi;
      mc.beta = std::max(0.0, static_cast<double>(T) - CP.lb);
      I.members.push_back(mc);
    }
    I.target = o.gf_target;
    I.time = std::max(0.01, std::min(atRoot ? o.gf_time : o.gf_time_node, remaining()));
    I.ip_time = std::max(0.05, std::min(atRoot ? o.gf_ip_time : o.gf_ip_time_node, remaining()));
    I.ip_max_arcs = o.mip ? o.gf_ip_max : -1;
    I.mem_bytes = static_cast<int64_t>(o.gf_mem_gb * 1073741824.0);
    I.presolve_max_arcs = o.gf_presolve_max;
    I.ip_lp = o.gf_ip_lp;
    fyOut = &fy;
    return true;
  }

  EnumRes graphNode(const Node &nd, const Residual &res, const std::vector<PairRow> &prs, const cg::CgResult &cr, bool atRoot) {
    EnumRes E;
    E.verdict = "skip-dual";
    const int64_t u = ub.load();
    if (u <= 0 || cr.cap.size() != n) return E;
    const int64_t T = u - 1 - res.fixedBins;
    // the cut phase at nodes with the non-IRUP signature ceil LB = UB - 1 (z_RMP within the early-stop tolerance
    // 1e-3 of an integer)
    CutPhase CP;
    // the graph finish only at the root and in sigma = 0 mode; (cert_sigma0): at the root too
    if ((!atRoot || o.cert_sigma0) && sigmaOf(u, res.fixedSlack) != 0) { E.verdict = "skip-sigma"; return E; }
    // the root's tools ran in the alternation
    if (atRoot && rootAltDone) { E.verdict = "alt"; return E; }
    if (o.gf_cuts && (atRoot || o.gf_cuts_nodes) && cr.lb == u - 1 && cr.z_rmp - std::floor(cr.z_rmp + 1e-9) <= 1e-3) {
      CP = cutPhase(res, cr, T, atRoot);
      if (CP.proof) {
        E.verdict = "cuts";
        E.closed = true;
        E.sizes = "cuts:proof";
        return E;
      }
    }
    GfInput I;
    if (!o.mip) I.ip_max_arcs = -1;   // mip = off (cross-checks): no arc-flow IP
    const std::vector<double> *fyp = nullptr;
    if (!graphInput(res, prs, cr, CP, atRoot, I, fyp, E)) return E;
    if (o.fix && (atRoot || o.fix_nodes)) return fixNode(nd, res, cr, atRoot, I, *fyp, E);
    GfResult G = graphFinish(in, I);
    E.sizes = G.sizes();
    E.tK = G.t_graph;
    E.tIp = G.t_ip;
    E.size = G.item_arcs;
    {
      std::lock_guard<std::mutex> lk(statMu);
      ++R.gf_calls;
      R.t_gf_graph += G.t_graph;
      R.t_gf_ip += G.t_ip;
      R.gf_max_arcs = std::max<int64_t>(R.gf_max_arcs, G.item_arcs);
      if (G.status != "ok") ++R.gf_capped;
      if (G.verdict == "ip-size") ++R.gf_ip_size;
      if (G.verdict == "limit" || G.verdict == "limit-inc") ++R.gf_ip_limit;
    }
    if (G.status != "ok") { E.verdict = G.status; return E; }
    if (!G.bins.empty()) {
      std::vector<int64_t> r = res.rhs;
      for (const auto &b : G.bins)
        for (size_t i = 0; i < n; ++i) r[i] -= b[i];
      Bins full = expand(nd.fixed);
      for (auto &b : trim(G.bins, r)) full.push_back(std::move(b));
      if (tryIncumbent(full, "graph")) { std::lock_guard<std::mutex> lk(statMu); ++R.gf_improvements; }
    }
    E.verdict = G.verdict;
    E.closed = G.verdict == "infeasible" || G.verdict == "optimal" || G.verdict == "empty" || G.verdict == "coverage";
    return E;
  }

  // sub-optimal-dual fixing: the members of I, then the fixing rounds (Fixing.h).
  // The node's branching rows are relaxed (item rows only, pattern caps of the node), so every closure is valid for the
  // subtree; the IP's packing is an incumbent.
  // the fixing-round input of a node: support, columns, centre, limits, the round log
  FixRoundsInput fixInput(const Node &nd, const cg::CgResult &cr, bool atRoot, const GfInput &I, const std::vector<double> &fy) {
    FixRoundsInput F;
    F.base = I;
    for (const auto &l : cr.lambda) {
      if (l.second <= 1e-9) continue;
      F.S.push_back(pool.dense(static_cast<size_t>(l.first)));
      F.lambda.push_back(l.second);
    }
    for (int k : cr.lpCols) F.cols.push_back(pool.dense(static_cast<size_t>(k)));
    // the Wentges centre: the node's Farley-scaled duals (dual feasible); not the full-pattern budget dual of the sigma = 0 root
    // (equality rows: components of any sign and size, not dual feasible for the pattern set of (P_S))
    if (&fy == &cr.feas_y) F.centre.assign(fy.begin(), fy.begin() + static_cast<long>(std::min(fy.size(), n)));
    F.weights = o.fix_weights;
    F.eps = o.fix_eps;
    F.margin = o.fix_margin;
    F.rounds = atRoot && o.fix_rounds_root > 0 ? o.fix_rounds_root : o.fix_rounds;
    F.shrink = o.fix_shrink;
    F.target = o.gf_target;
    F.fix_time = atRoot ? o.fix_time : o.fix_time_node;
    F.lp_time = atRoot ? o.fix_lp_time : o.fix_lp_time_node;
    F.lp_max_arcs = o.fix_lp_max;
    F.ip_time = atRoot ? o.gf_ip_time : o.gf_ip_time_node;
    F.targeted = o.fix_targeted;
    F.targeted_arcs = o.fix_targeted_arcs;
    F.deadline = cg::steadyNow() + std::max(0.01, atRoot && o.fix_budget > 0 ? std::min(o.fix_budget, remaining()) : remaining());
    const cg::CgOptions &co = o.cg;
    F.po.cert_bits = co.cert_bits;
    F.po.eps = co.eps;
    F.po.split = co.pricing == "split" || co.pricing == "kbest";
    F.po.harvest = co.harvest;
    F.po.harvest_cap = co.harvest_cap;
    F.po.pair_bb_cap = co.pair_bb_cap;
    F.po.K = co.K;
    F.po.K_exact = co.K_exact;
    const long nid = nd.id;
    const int dep = nd.depth;
    F.log = [this, nid, dep](const FixRoundLog &L) {
      if (!fixCsv) return;
      std::lock_guard<std::mutex> lk(csvMu);
      std::fprintf(fixCsv, "%s,%ld,%d,%d,%s,%lld,%lld,%.10g,%.12f,%.6g,%.6g,%.6g,%zu,%s,%ld,%.4f,%.4f,%.4f,%.4f,%s\n", in.name.c_str(), nid, dep,
                   L.round, L.kind.c_str(), (long long) L.arcs_before, (long long) L.arcs_after, L.obj, L.dpi, L.beta, L.rc_max, L.rc_mean,
                   L.s_size, L.lp_status.c_str(), L.lp_iters, L.t_fixlp, L.t_graph, L.t_lp, L.t_ip, L.verdict.c_str());
      std::fflush(fixCsv);
    };
    F.forEachCandidate = [this](const std::function<void(const std::vector<int32_t> &)> &sink) {
      for (size_t k = 0; k < pool.size(); ++k) sink(pool.dense(k));
    };
    return F;
  }
  EnumRes fixNode(const Node &nd, const Residual &res, const cg::CgResult &cr, bool atRoot, const GfInput &I, const std::vector<double> &fy,
                  EnumRes E) {
    FixRoundsInput F = fixInput(nd, cr, atRoot, I, fy);
    FixRoundsResult X = fixRounds(in, F);
    E.sizes = X.sizes;
    E.tK = X.t_graph + X.t_fixlp + X.t_lp;
    E.tIp = X.t_ip;
    E.size = X.arcs_final;
    E.verdict = X.verdict == "closed" ? "closed-" + X.closed_by : X.verdict;
    E.closed = X.closed;
    if (!X.bins.empty()) {
      std::vector<int64_t> r = res.rhs;
      for (const auto &b : X.bins)
        for (size_t i = 0; i < n; ++i) r[i] -= b[i];
      Bins full = expand(nd.fixed);
      for (auto &b : trim(X.bins, r)) full.push_back(std::move(b));
      if (tryIncumbent(full, "fixing")) { std::lock_guard<std::mutex> lk(statMu); ++R.gf_improvements; }
    }
    fixStats(X, atRoot, E.verdict);
    return E;
  }
  // arc counts of: the σ member's kept item arcs from a sizes string ("full:N;sigma:M;...")
  static int64_t sizeOf(const std::string &sizes, const std::string &member) {
    const std::string key = member + ":";
    size_t p = 0;
    while ((p = sizes.find(key, p)) != std::string::npos) {
      if (p == 0 || sizes[p - 1] == ';') return std::atoll(sizes.c_str() + p + key.size());
      p += key.size();
    }
    return -1;
  }
  int64_t fullItemArcs() const {   // item arcs of the full knapsack graph over the root caps (graphknap's fresh graph)
    int64_t t = 0;
    for (size_t i = 0; i < n; ++i) {
      const int64_t m = std::min(in.d[i], in.c / in.w[i]);
      for (int64_t k = 1; k <= m; ++k) t += in.c - k * in.w[i] + 1;
    }
    return t;
  }
  void fixStats(const FixRoundsResult &X, bool atRoot, const std::string &verdict) {
    {
      std::lock_guard<std::mutex> lk(statMu);
      ++R.gf_calls;
      ++R.fix_calls;
      R.fix_rounds_total += X.rounds;
      R.t_gf_graph += X.t_graph;
      R.t_gf_ip += X.t_ip;
      R.t_fix_lp += X.t_fixlp;
      R.t_fix_graph += X.t_graph;
      R.t_fix_arclp += X.t_lp;
      R.t_fix_ip += X.t_ip;
      R.gf_max_arcs = std::max<int64_t>(R.gf_max_arcs, X.arcs_members);
      if (X.closed_by == "empty") ++R.fix_closed_empty;
      else if (X.closed_by == "coverage") ++R.fix_closed_coverage;
      else if (X.closed_by == "lp-infeasible") ++R.fix_closed_lp;
      else if (X.closed_by == "ip-infeasible") ++R.fix_ip_infeasible;
      else if (X.closed_by == "ip-optimal") ++R.fix_ip_optimal;
      if (X.verdict == "ip-packing" && !X.closed) ++R.fix_ip_packing;
      if (X.verdict == "ip-limit") { ++R.fix_ip_limit; ++R.gf_ip_limit; }
      if (X.verdict == "too-large") ++R.fix_too_large;
      if (X.verdict == "infeasible-dual") ++R.fix_infeasible_dual;
      if (X.verdict == "error" || X.verdict == "cap" || X.verdict == "limit") { ++R.fix_errors; ++R.gf_capped; }
      if (atRoot) {
        R.fix_root_verdict = verdict;
        R.g_arcs_full = fullItemArcs();
        R.g_arcs_sigma = sizeOf(X.sizes, "sigma");
        R.g_arcs_members = X.arcs_members;
        R.g_arcs_final = X.arcs_final;
        R.fix_root_rounds = X.rounds;
        R.fix_root_arcs_members = X.arcs_members;
        R.fix_root_arcs_final = X.arcs_final;
        R.fix_root_t_lp = X.t_fixlp;
        R.fix_root_t_graph = X.t_graph;
        R.fix_root_t_arclp = X.t_lp;
        R.fix_root_t_ip = X.t_ip;
      }
    }
  }

  // the root before CG: sigma = M1 (UB - 1) - W = 0 -> an improving solution is a perfect packing
  // (Theorem 6); Π = {w / M1} (σ-mode, exact integers), equality rows; infeasible -> UB optimal; a feasible flow is a
  // packing with UB - 1 = W / M1 bins, optimal by ceil(z0). Returns true when the instance is decided.
  bool graphRoot() {
    const int64_t u = ub.load();
    const int64_t lb0 = std::max<int64_t>({D.l1, D.l2, M1 > 0 ? static_cast<int64_t>((in.totalWeight() + M1 - 1) / M1) : 0});
    if (u <= 0 || M1 <= 0) { R.gf_root_verdict = "skip-ub"; return false; }
    if (lb0 >= u) { R.gf_root_verdict = "skip-bound"; return false; }
    const i128 s = (i128) M1 * (u - 1) - (i128) in.totalWeight();
    R.gf_root_sigma = s > (i128) INT64_MAX ? INT64_MAX : static_cast<int64_t>(s);
    if (s != 0) { R.gf_root_verdict = "skip-sigma"; return false; }
    GfInput I;
    if (!o.mip) I.ip_max_arcs = -1;   // mip = off (cross-checks): no arc-flow IP
    I.rhs.assign(in.d.begin(), in.d.end());
    I.cap.resize(n);
    for (size_t i = 0; i < n; ++i) I.cap[i] = std::min(in.d[i], in.c / in.w[i]);
    I.T = u - 1;
    I.equality = true;
    GfMember m;
    m.name = "sigma";
    m.load = true;
    m.sigma = 0;
    m.m1 = M1;
    I.members.push_back(m);
    I.target = o.gf_target;
    I.time = std::max(0.01, std::min(o.gf_time, remaining()));
    I.ip_time = std::max(0.05, std::min(o.gf_root_ip_time, remaining()));
    I.ip_max_arcs = o.mip ? o.gf_root_ip_max : -1;
    I.mem_bytes = static_cast<int64_t>(o.gf_mem_gb * 1073741824.0);
    I.presolve_max_arcs = o.gf_presolve_max;
    I.ip_lp = o.gf_ip_lp;
    GfResult G = graphFinish(in, I);
    R.gf_root_verdict = G.status != "ok" ? G.status : G.verdict;
    R.gf_root_sizes = G.sizes();
    R.gf_root_arcs = G.item_arcs;
    R.gf_root_vertices = G.vertices;
    R.gf_root_carcs = G.carcs;
    R.gf_root_t_graph = G.t_graph;
    R.gf_root_t_ip = G.t_ip;
    R.t_gf_graph += G.t_graph;
    R.t_gf_ip += G.t_ip;
    if (G.status != "ok") return false;
    if (!G.bins.empty()) {
      std::vector<int64_t> r(in.d.begin(), in.d.end());
      for (const auto &b : G.bins)
        for (size_t i = 0; i < n; ++i) r[i] -= b[i];
      if (tryIncumbent(trim(G.bins, r), "graph-root")) ++R.gf_improvements;
    }
    return (G.verdict == "infeasible" && !o.gip_check) || G.verdict == "empty" || G.verdict == "coverage" || (ub.load() > 0 && lb0 >= ub.load());
  }

  // ------------------------------------------------------------ the root alternation
  // At a sigma = 0 root (T = UB - 1 = ceil(LB)): the primal search (cover and dives, the arc-flow IP on the kept graph when it
  // has <= gf_ip_max arcs) and the proof search (the full-pattern master, cut rounds, the graph members, fixing rounds) run
  // in alternating slices of `slice` seconds, the primal side first; each side is resumable (its state is kept between
  // slices) and a slice runs whole units (one cut round, one fixing round, ...) until its time is used. The alternation
  // ends when a side decides the root, when both sides are exhausted, when neither made progress in two consecutive pairs
  // of slices, at root_share (option) or at the time limit.
  struct Alt {
    bool coverDone = false;
    int64_t ipArcs = -1;                  // kept item arcs at the last primal IP
    int stage = 0;                        // proof: 0 full-pattern master, 1 cut rounds, 2 graph members, 3 fixing rounds, 4 done
    RootCutsResult CR;
    std::unique_ptr<CutRounds> cuts;
    CutPhase CP;
    FixRoundsInput F;
    FixRoundsState FS;
    bool closed = false, timeout = false;
    int64_t sliceArcs = 0;                // kept item arcs when the proof slice started (progress: >= fix_shrink of them removed)
    // (space = graph): stages 2 build G, 3 LP over G, 4 fixing LP on G, 5 arc tests, 6 cuts on G, 7 done
    std::shared_ptr<const cg::KeptGraph> G;
    std::vector<int64_t> gcap;            // the root's pattern caps
    cg::CgResult glp;                     // the last LP over G (restricted master)
    bool haveGlp = false;
    const cg::KeptGraph *glpGraph = nullptr;   // the graph the last LP was solved on
    int64_t roundArcs = 0;                // item arcs at the start of the fixing round
    std::vector<std::vector<int32_t>> fixCols;
    GraphCert lastFix;                    // the round's certified fixing dual
    int64_t ipArcsG = -1;
    // (ZG): retries of a build / fixing LP stopped by the slice; the pending arc tests (resumable); the IP's budget
    int buildTries = 0, fixTries = 0;
    std::vector<std::tuple<int, int64_t, int>> arcKeys;
    double ipBudget = 0;
    // the DFS dive (primal side)
    struct Frame {
      std::vector<std::pair<int, int32_t>> fixed;
      std::vector<int> cand;
      size_t next = 0;
      int backtracks = 0;
      std::vector<int> lpCols;
      std::vector<double> centre;
    };
    std::vector<Frame> dfs;
    const cg::KeptGraph *dfsGraph = nullptr;
    bool dfsDone = false;
    long dfsMaxDepth = 0;
    int cutStall = 0;
    std::vector<int> root2Cols;           // the full-pattern master's LP columns (J0: the common start of the space comparison)
    std::vector<int> glpResume;           // the columns of an LP over G stopped by its safeguard (resumed by the next unit)
    std::vector<double> glpResumeDuals;
    bool glpPending = false;
  };

  // one unit of the primal side; did = false when the side has nothing to do now
  bool primalUnit(Alt &A, Node &rn, Residual &res, cg::CgResult &root, bool &did) {
    did = true;
    if (!o.alt_primal) { did = false; return false; }
    if (!A.coverDone) {   // the root primal side: cover + dives on the root LP
      A.coverDone = true;
      const double t0 = nowSec();
      primal(rn, res, root, o.dive_nodes_root, true, &rootGuide, &rootTc, &rootTd);
      (void) t0;   // t_root_dives is accumulated in primal() (root calls, dives only)
      return true;
    }
    if (gSpace()) return primalUnitG(A, did);
    if (o.mip && A.FS.started && A.FS.arcs > 0 && A.FS.arcs <= o.gf_ip_max && A.FS.arcs != A.ipArcs &&
        (!A.FS.finished || A.FS.R.verdict == "too-large")) {   // the arc-flow IP on the kept graph (forked)
      A.ipArcs = A.FS.arcs;
      const double t0 = nowSec();
      FixRoundsResult X = fixRoundsIp(in, A.F, A.FS, std::min(o.gf_ip_time_primal, std::max(0.05, remaining())));
      R.t_root_ip += nowSec() - t0;
      R.t_gf_ip += X.t_ip;
      R.t_fix_ip += X.t_ip;
      if (X.verdict == "ip-limit") { ++R.fix_ip_limit; ++R.gf_ip_limit; }
      if (!X.bins.empty()) {
        std::vector<int64_t> r = res.rhs;
        for (const auto &b : X.bins)
          for (size_t i = 0; i < n; ++i) r[i] -= b[i];
        if (tryIncumbent(trim(X.bins, r), "graph-ip")) { ++R.gf_improvements; ++R.fix_ip_packing; }
      }
      if (X.closed && X.closed_by != "ip-optimal" && !(o.gip_check && X.closed_by == "ip-infeasible")) {   // no improving solution over the kept graph
        A.closed = true;
        R.root_closed_by = X.closed_by == "coverage" ? "graph-coverage" : "graph-ip";
        R.root_cert = X.closed_by == "ip-infeasible" ? "mip" : "integer";
        if (X.closed_by == "ip-infeasible") ++R.fix_ip_infeasible;
        else ++R.fix_closed_coverage;
      }
      return true;
    }
    did = false;
    return false;
  }

  // ---------------------------------------------------------------- the primal side on G
  bool primalUnitG(Alt &A, bool &did) {
    did = true;
    const int64_t u = ub.load();
    if (o.mip && A.G && A.G->itemArcs > 0 && A.G->itemArcs <= o.gf_ip_max && A.G->itemArcs != A.ipArcsG) {   // the arc-flow IP on G (forked)
      A.ipArcsG = A.G->itemArcs;
      const double t0 = nowSec();
      std::vector<int64_t> rhs(in.d.begin(), in.d.end());
      GfResult G = arcFlowGraph(in, *A.G, rhs, A.gcap, u - 1, true, "ip", std::max(0.05, std::min(o.gf_ip_time_primal, remaining())), o.gf_presolve_max);
      confirmGip(G, A.G, rhs, A.gcap, u - 1, o.gf_ip_time_primal);
      R.t_root_ip += nowSec() - t0;
      R.t_gf_ip += G.t_ip;
      if (G.verdict == "limit" || G.verdict == "limit-inc") { ++R.fix_ip_limit; ++R.gf_ip_limit; }
      if (!G.bins.empty()) {
        std::vector<int64_t> r = rhs;
        for (const auto &b : G.bins)
          for (size_t i = 0; i < n; ++i) r[i] -= b[i];
        if (tryIncumbent(trim(G.bins, r), "graph-ip")) { ++R.gf_improvements; ++R.fix_ip_packing; }
      }
      if (G.verdict == "gc-infeasible") {   // confirmed by the engine's certified search
        A.closed = true;
        R.root_closed_by = "graph-gcheck";
        R.root_cert = "gcheck";
      }
      if (G.verdict == "infeasible" || G.verdict == "coverage" || G.verdict == "empty") {
        A.closed = true;
        R.root_closed_by = "graph-ip";
        R.root_cert = G.verdict == "infeasible" ? "mip" : "integer";
        ++R.fix_ip_infeasible;
      }
      return true;
    }
    if (o.dfs_dive && A.G && A.haveGlp && !A.dfsDone) return dfsStep(A);
    did = false;
    return false;
  }

  // one node of the depth-first relax-and-fix dive on G: fix one copy of the column of largest λ (ties: the dive score D),
  // re-solve the residual restricted master over G; backtrack when its LP bound reaches UB or it is infeasible (at most
  // dfs_backtracks per level); restarted when G changes
  bool dfsStep(Alt &A) {
    const double t0 = nowSec();
    auto candOf = [&](const cg::CgResult &cr) {
      std::vector<std::pair<double, int>> c;
      for (const auto &l : cr.lambda)
        if (l.second > kFrac) c.emplace_back(-(l.second + 1e-9 * score(pool[static_cast<size_t>(l.first)], l.second)), l.first);
      std::stable_sort(c.begin(), c.end());
      std::vector<int> out;
      for (const auto &x : c) out.push_back(x.second);
      return out;
    };
    if (A.dfsGraph != A.G.get() || A.dfs.empty()) {   // (re)start from the current LP over G
      if (A.dfsGraph == A.G.get() && A.dfs.empty() && A.dfsGraph) { A.dfsDone = true; R.t_dfs += nowSec() - t0; return false; }
      if (A.dfsGraph) ++R.dfs_restarts;
      A.dfs.clear();
      A.dfsGraph = A.G.get();
      Alt::Frame f;
      f.cand = candOf(A.glp);
      f.lpCols = A.glp.lpCols;
      f.centre.assign(A.glp.duals.begin(), A.glp.duals.begin() + static_cast<long>(std::min(n, A.glp.duals.size())));
      A.dfs.push_back(std::move(f));
    }
    Alt::Frame &top = A.dfs.back();
    if (top.next >= top.cand.size() || top.backtracks > o.dfs_backtracks) {
      A.dfs.pop_back();
      if (!A.dfs.empty()) ++A.dfs.back().backtracks;
      R.t_dfs += nowSec() - t0;
      return false;
    }
    const int k = top.cand[top.next++];
    Alt::Frame child;
    child.fixed = top.fixed;
    child.fixed.emplace_back(k, 1);
    const int depth = static_cast<int>(A.dfs.size());
    ++R.dfs_nodes;
    Residual res = residual(child.fixed, A.gcap);
    bool progress = false;
    auto backtrack = [&] { ++A.dfs.back().backtracks; ++R.dfs_backtracks; };
    if (!res.feasible) { backtrack(); R.t_dfs += nowSec() - t0; return false; }
    if (res.remaining == 0) {
      tryIncumbent(expand(child.fixed), "dfs");
      R.t_dfs += nowSec() - t0;
      return true;
    }
    const int64_t u = ub.load();
    NodeSpec sp;
    sp.rhs = res.rhs;
    sp.cap = res.cap;
    sp.ub = u;
    sp.m1 = M1;
    sp.fixedBins = res.fixedBins;
    sp.sigma = sigmaOf(u, res.fixedSlack);
    sp.graph = A.G;
    sp.exchanges = false;
    sp.cols = top.lpCols;
    sp.centre = top.centre;
    if (sp.sigma < 0) { backtrack(); R.t_dfs += nowSec() - t0; return false; }
    cg::CgOptions co = nodeCg();
    co.abort = &altAbort;
    const cg::CgResult cr = cg::runColGen(in, D, co, pool, &sp);
    {
      std::lock_guard<std::mutex> lk(statMu);
      R.cg_iters_total += cr.iters;
      R.cols_total += cr.cols_added;
      R.primal_iters += cr.iters;
      addPricingStats(cr);
    }
    if (cr.status == "timeout") { R.t_dfs += nowSec() - t0; return false; }
    if ((ub.load() > 0 && cr.lb >= ub.load()) || cr.lp_infeasible || cr.art_left || cr.lambda.empty()) { backtrack(); R.t_dfs += nowSec() - t0; return false; }
    bool integral = true;
    for (const auto &l : cr.lambda) integral &= std::fabs(l.second - std::round(l.second)) <= kFrac;
    if (integral) {
      Bins s2 = expand(child.fixed);
      for (const auto &l : cr.lambda)
        for (long t = 0; t < std::lround(l.second); ++t) s2.push_back(pool.dense(static_cast<size_t>(l.first)));
      tryIncumbent(s2, "dfs-integral");
      R.t_dfs += nowSec() - t0;
      return true;
    }
    child.cand = candOf(cr);
    child.lpCols = cr.lpCols;
    child.centre.assign(cr.duals.begin(), cr.duals.begin() + static_cast<long>(std::min(n, cr.duals.size())));
    A.dfs.push_back(std::move(child));
    if (depth > A.dfsMaxDepth) { A.dfsMaxDepth = depth; progress = true; }
    R.dfs_max_depth = std::max<long>(R.dfs_max_depth, depth);
    R.t_dfs += nowSec() - t0;
    return progress;
  }

  // ---------------------------------------------------------------- the proof side on G
  // the restricted master over G at the root: z_G > T (certified Farley bound) or no feasible LP proves the root
  bool solveGlp(Alt &A, int64_t T) {
    NodeSpec sp;
    sp.rhs.assign(in.d.begin(), in.d.end());
    sp.cap = A.gcap;
    sp.ub = ub.load();
    sp.m1 = M1;
    sp.fixedBins = 0;
    sp.sigma = sigmaOf(sp.ub);
    sp.graph = A.G;
    sp.exchanges = false;
    sp.cuts = residualCuts(rootCutRows, sp.rhs);
    if (A.haveGlp || !A.glpResume.empty()) {
      sp.cols = A.glpResume.empty() ? A.glp.lpCols : A.glpResume;
      sp.centre = A.glpResume.empty() ? A.glp.duals : A.glpResumeDuals;
      sp.centre.resize(n + sp.cuts.size(), 0.0);
    }
    const double t0 = nowSec();
    cg::CgOptions co = nodeCg();
    co.early_stop = false;   // the bound over G decides
    co.abort = &altAbort;
    co.time_limit = std::max(0.01, std::min(o.fix_lp_time, unitLeft()));   // the safeguard of the arc-flow LP, resumable
    co.lp_deadline = sliced();   // the LP solves end with the slice
    cg::CgResult cr = cg::runColGen(in, D, co, pool, &sp);
    R.t_g_lp += nowSec() - t0;
    if (cr.status == "timeout" && remaining() > 0.01 && !altAbort.load()) {   // the safeguard / the slice: resume from these columns
      A.glpResume = cr.lpCols;
      A.glpResumeDuals = cr.duals;
      ++R.g_lp_safeguard;
      {
        std::lock_guard<std::mutex> lk(statMu);
        R.cg_iters_total += cr.iters;
        addPricingStats(cr);
      }
      A.glpPending = true;
      return false;
    }
    A.glpResume.clear();
    A.glpResumeDuals.clear();
    A.glpPending = false;
    A.glp = std::move(cr);
    A.haveGlp = true;
    A.glpGraph = A.G.get();
    ++R.g_lp_solves;
    R.g_lp_iters += A.glp.iters;
    {
      std::lock_guard<std::mutex> lk(statMu);
      R.cg_iters_total += A.glp.iters;
      R.cols_total += A.glp.cols_added;
      addPricingStats(A.glp);
    }
    R.g_lp_z = A.glp.z_rmp;
    if (A.glp.status == "timeout") { A.timeout = true; return false; }
    if (lpVerdict(A.glp, {}, "graph-lp-integral") == 1 && ub.load() > 0 && R.lb_root >= ub.load()) {
      A.closed = true;
      R.root_closed_by = "graph-lp-integral";
      R.root_cert = "packing";
      return true;
    }
    if (A.glp.lp_infeasible || A.glp.lb > T || (ub.load() > 0 && A.glp.lb >= ub.load())) {
      A.closed = true;
      R.root_closed_by = A.glp.lp_infeasible ? "graph-lp-infeasible" : "graph-lp";
      R.root_cert = A.glp.lp_infeasible ? "farkas" : "bound";
      return true;
    }
    return false;
  }

  // (ZG): the pending exact arc tests, one after the other while the slice lasts (a test stopped by the slice is
  // repeated in the next one); stage 6 when the list is empty
  template <class Install>
  bool arcTestsRun(Alt &A, int64_t T, const std::vector<int64_t> &rhs, Install &install) {
    const double t0 = nowSec();
    int64_t removed = 0;
    while (!A.arcKeys.empty() && !A.closed && unitLeft() > 0.01) {
      const std::tuple<int, int64_t, int> key = A.arcKeys.back();
      A.arcKeys.pop_back();
      int32_t e = -1;
      for (size_t q = 0; q < A.G->arcs.size(); ++q) {
        const auto &x = A.G->arcs[q];
        if (x.type == std::get<0>(key) && x.k == std::get<2>(key) && A.G->load[static_cast<size_t>(x.tail)] == std::get<1>(key)) { e = static_cast<int32_t>(q); break; }
      }
      if (e < 0) continue;   // already removed
      ++R.g_arc_tested;
      std::vector<double> y;
      if (o.arc_test_lp == "cg") {
        // the dual form of: the LP over G with one unit of flow through e; z_e > T <=> θ*_e > 0, and its item
        // duals π satisfy max_{a ∋ e} π·a <= 1 - σ_e with d̄·π + σ_e = z_e, so θ(π) >= z_e - T (certified below)
        NodeSpec sp;
        sp.rhs = rhs;
        sp.cap = A.gcap;
        sp.ub = ub.load();
        sp.m1 = M1;
        sp.sigma = sigmaOf(sp.ub);
        sp.graph = A.G;
        sp.exchanges = false;
        sp.force_arc = e;
        sp.cols = A.glp.lpCols;
        cg::CgOptions co = nodeCg();
        co.early_stop = false;
        co.time_limit = std::max(0.01, std::min(o.arc_test_time, unitLeft()));
        co.lp_deadline = sliced();
        co.abort = &altAbort;
        const cg::CgResult cr = cg::runColGen(in, D, co, pool, &sp);
        {
          std::lock_guard<std::mutex> lk(statMu);
          addPricingStats(cr);
          R.cg_iters_total += cr.iters;
        }
        if (cr.status == "timeout" && sliced() && remaining() > 0.01) { A.arcKeys.push_back(key); break; }   // resumed next slice
        if (cr.status == "timeout" || cr.duals.size() < n) continue;
        if (lpVerdict(cr, {}, "arc-test-integral") == 1 && ub.load() > 0 && R.lb_root >= ub.load()) { A.closed = true; break; }
        // the duals only select a candidate; the exact integer test below (certifyGraph) decides
        if (!(cr.farley > static_cast<double>(T) + 1e-9) && !cr.lp_infeasible && !cr.art_left) continue;
        y.assign(cr.duals.begin(), cr.duals.begin() + static_cast<long>(n));
      } else {
        ArcTestResult X = arcTest(*A.G, rhs, A.gcap, T, {e}, cg::steadyNow() + std::max(0.01, std::min(o.arc_test_time, unitLeft())),
                                  std::max(0.05, std::min(o.arc_test_time, unitLeft())), o.arc_test_lp == "ipm");
        if (X.certs.empty()) continue;
        y = X.certs[0].piF;
      }
      GraphCert C = certifyGraph(*A.G, A.gcap, rhs, y, T);
      if (!C.ok) continue;
      std::vector<int64_t> Fv, Bv;
      cg::graphLongest(*A.G, C.p, A.gcap, &Fv, &Bv);
      const auto &x = A.G->arcs[static_cast<size_t>(e)];
      const int64_t f = Fv[static_cast<size_t>(x.tail)], b = Bv[static_cast<size_t>(x.head)];
      if (f != cg::kGraphNeg && b != cg::kGraphNeg && f + static_cast<int64_t>(x.k) * C.p[static_cast<size_t>(x.type)] + b >= C.thr) continue;
      ++R.g_arc_removed;
      removed += install(filterGraph(*A.G, C.p, A.gcap, C.thr));
    }
    if (A.arcKeys.empty()) A.stage = 6;
    R.g_arc_removed_arcs += removed;
    R.t_g_arc += nowSec() - t0;
    return removed > 0 || !A.arcKeys.empty();
  }

  bool proofUnitG(Alt &A, Node &rn, Residual &res, cg::CgResult &root, int64_t T, bool &did) {
    did = true;
    if (A.stage == 2) {   // G = σ-graph ∩ G(full-pattern master's dual) [∩ the cut member] (graphknap), extracted
      GfInput I;
      if (!o.mip) I.ip_max_arcs = -1;   // mip = off (cross-checks): no arc-flow IP
      EnumRes E;
      const std::vector<double> *fy = nullptr;
      if (!o.fix && o.zg == "off") { A.stage = 9; return true; }   // ZG: the proof side is its fixing (Z has fix = off)
      bool sigmaOnly = false;
      if (!graphInput(res, {}, root, A.CP, true, I, fy, E)) {
        // no usable dual member (beta > enum_beta_max or no dual): the σ-graph alone is a valid G (Theorem 6)
        sigmaOnly = true;
        I = GfInput();
        I.rhs = res.rhs;
        I.cap.resize(n);
        for (size_t i = 0; i < n; ++i) I.cap[i] = std::max<int64_t>(0, std::min(root.cap.size() == n ? root.cap[i] : res.cap[i], res.cap[i]));
        I.T = T;
        GfMember sm;
        sm.name = "sigma";
        sm.load = true;
        sm.sigma = 0;
        sm.m1 = M1;
        I.members.push_back(sm);
        I.equality = true;
        I.target = o.gf_target;
        I.time = std::max(0.01, std::min(o.gf_time, remaining()));
        I.mem_bytes = static_cast<int64_t>(o.gf_mem_gb * 1073741824.0);
      }
      I.stage = "none";
      I.run_ip = false;
      I.force_members = true;
      if (o.zg != "off") I.time = std::max(0.01, std::min(o.gf_time, unitLeft()));
      const double t0 = nowSec();
      GfResult G0 = graphFinish(in, I);
      R.g_arcs_full = fullItemArcs();
      R.g_arcs_sigma = sizeOf(G0.sizes(), "sigma");
      R.gf_root_sizes = G0.sizes();
      A.gcap = I.cap;
      if (G0.status != "ok" && o.zg != "off" && G0.status == "limit" && ++A.buildTries < 4 && remaining() > 0.01) {   // the slice ended
        R.t_root_build += nowSec() - t0;
        return true;
      }
      if (G0.status != "ok") { R.t_root_build += nowSec() - t0; A.stage = 9; R.fix_root_verdict = G0.status == "limit" ? "limit" : G0.status; return true; }
      if (o.zg != "off") {   // the gate
        R.zg_gate_arcs = G0.item_arcs;
        if (static_cast<double>(G0.item_arcs) > o.proof_gate) { R.t_root_build += nowSec() - t0; R.zg_gate = "over"; A.stage = 9; return true; }
        R.zg_gate = "on";
      }
      auto K = std::make_shared<cg::KeptGraph>();
      const bool ok = G0.item_arcs == 0 || extractGraph(in, I.cap, I.mem_bytes, std::max(0.01, std::min(I.time, o.zg != "off" ? std::max(1.0, unitLeft()) : remaining())), *K);
      R.t_root_build += nowSec() - t0;
      R.g_arcs_members = G0.item_arcs;
      R.g_arcs_final = G0.item_arcs;
      if (!ok) { A.stage = 9; R.fix_root_verdict = "extract"; return true; }
      if (G0.item_arcs == 0) K->itemArcs = 0;
      if (sigmaOnly) R.fix_root_verdict = "sigma-only";
      A.G = K;
      rootG = K;
      if (o.graph_hook) o.graph_hook(*K, T);
      A.roundArcs = K->itemArcs;
      std::vector<int64_t> rhs(in.d.begin(), in.d.end());
      if (K->empty() || !graphCoverage(*K, rhs, A.gcap, T, true)) {
        A.closed = true;
        R.root_closed_by = K->empty() ? "graph-empty" : "graph-coverage";
        R.root_cert = "integer";
        R.fix_root_verdict = "closed-" + std::string(K->empty() ? "empty" : "coverage");
        return true;
      }
      A.stage = 3;
      return true;
    }
    if (A.stage == 3) {   // the LP over G (resumed while its safeguard stops it)
      if (solveGlp(A, T) || A.timeout) return true;
      if (A.glpPending) return true;   // work towards the bound over G: counted as progress
      A.stage = 4;
      return true;
    }
    std::vector<int64_t> rhs(in.d.begin(), in.d.end());
    auto install = [&](cg::KeptGraph H) {   // a smaller valid graph; the closures
      const int64_t before = A.G->itemArcs;
#ifndef NDEBUG
      // (debug builds): no G-feasible dual removes an arc with flow >= 1 in an LP solution of value <= T over G
      if (A.haveGlp && A.glpGraph == A.G.get() && A.glp.z_rmp <= static_cast<double>(T) + 1e-9 && !A.glp.lp_infeasible) {
        std::vector<std::vector<int32_t>> P;
        std::vector<double> w;
        for (const auto &l : A.glp.lambda) if (l.second > 1e-9) { P.push_back(pool.dense(static_cast<size_t>(l.first))); w.push_back(l.second); }
        const std::vector<double> fl = arcFlows(*A.G, P, w);
        std::set<std::tuple<int, int64_t, int>> keep;
        for (const auto &x : H.arcs) if (x.type >= 0) keep.insert({x.type, H.load[static_cast<size_t>(x.tail)], x.k});
        for (size_t e = 0; e < fl.size(); ++e) {
          const auto &x = A.G->arcs[e];
          if (x.type >= 0 && fl[e] >= 1 - 1e-7 && !keep.count({x.type, A.G->load[static_cast<size_t>(x.tail)], x.k})) {
            std::fprintf(stderr, "FATAL bp %s: Cor. 6.12' violated: an arc with flow %.9f removed (type %d, k %d)\n", in.name.c_str(), fl[e], x.type, x.k);
            std::abort();
          }
        }
      }
#endif
      auto K = std::make_shared<cg::KeptGraph>(std::move(H));
      A.G = K;
      rootG = K;
      if (o.graph_hook) o.graph_hook(*K, T);
      R.g_arcs_final = K->itemArcs;
      if (K->empty() || !graphCoverage(*K, rhs, A.gcap, T, true)) {
        A.closed = true;
        R.root_closed_by = K->empty() ? "graph-empty" : "graph-coverage";
        R.root_cert = "integer";
        R.fix_root_verdict = "closed-" + std::string(K->empty() ? "empty" : "coverage");
      }
      return before - K->itemArcs;
    };
    if (A.stage == 4) {   // the G-relative fixing LP (D_S) on the LP's support, uniform weights
      GFixLpInput F;
      F.rhs = rhs;
      F.cap = A.gcap;
      F.T = T;
      F.eps = o.fix_eps;
      F.margin = o.fix_margin;
      for (const auto &l : A.glp.lambda) {
        if (l.second <= 1e-9) continue;
        F.S.push_back(pool.dense(static_cast<size_t>(l.first)));
        F.g.push_back(o.fix_weights == "uniform" ? 1.0 : l.second);
      }
      F.cols = &A.fixCols;
      F.compact = o.fixlp == "compact";
      F.deadline = cg::steadyNow() + std::max(0.01, std::min(o.fix_time, unitLeft()));
      F.po.eps = o.cg.eps;
      F.po.pair_bb_cap = o.cg.pair_bb_cap;
      const double t0 = nowSec();
      GFixLpResult X = fixingLpGraph(in, A.G, F);
      if ((X.status == "limit" || X.stopped) && sliced() && remaining() > 0.01 && ++A.fixTries < 6) {   // the slice ended; resume (A.fixCols)
        R.t_g_fix += nowSec() - t0;
        R.t_fix_lp += X.t;
        return true;
      }
      A.fixTries = 0;
      ++R.g_fix_rounds;
      ++R.fix_rounds_total;
      R.fix_root_rounds = static_cast<int>(R.g_fix_rounds);
      int64_t removed = 0;
      if (X.status == "infeasible-dual" || X.status == "error" || !X.cert.ok) {
        ++R.g_fix_infeasible;
        if (X.status == "infeasible-dual") ++R.fix_infeasible_dual;
      } else {
        removed = install(filterGraph(*A.G, X.cert.p, A.gcap, X.cert.thr));
        R.g_fix_removed += removed;
      }
      R.t_g_fix += nowSec() - t0;
      R.t_fix_lp += X.t;
      if (fixCsv) {
        std::lock_guard<std::mutex> lk(csvMu);
        std::fprintf(fixCsv, "%s,0,0,%ld,gfix-%s,%lld,%lld,%.10g,%.12Lf,%.6g,%.6g,%.6g,%zu,%s,%ld,%.4f,0,0,0,%s\n", in.name.c_str(), R.g_fix_rounds,
                     o.fixlp.c_str(), (long long) (A.G->itemArcs + removed), (long long) A.G->itemArcs, X.obj, X.cert.dpi, X.cert.beta, X.rc_max, X.rc_mean,
                     F.S.size(), X.status.c_str(), X.iters, X.t, A.closed ? "closed" : "-");
        std::fflush(fixCsv);
      }
      A.stage = o.arc_tests > 0 ? 5 : 6;
      return removed > 0;
    }
    if (A.stage == 5) {   // exact arc tests on the item arcs of largest fractional flow in (0, 1)
      if (static_cast<long>(A.G->arcs.size()) > o.arc_test_max) { A.stage = 6; return false; }
      if (!A.arcKeys.empty()) return arcTestsRun(A, T, rhs, install);   // resumed after a slice
      A.stage = 6;
      std::vector<std::vector<int32_t>> P;
      std::vector<double> w;
      for (const auto &l : A.glp.lambda)
        if (l.second > 1e-9) { P.push_back(pool.dense(static_cast<size_t>(l.first))); w.push_back(l.second); }
      const std::vector<double> f = arcFlows(*A.G, P, w);
      std::vector<std::pair<double, int32_t>> cand;
      for (size_t e = 0; e < f.size(); ++e)
        if (A.G->arcs[e].type >= 0 && f[e] > 1e-9 && f[e] < 1 - 1e-9) cand.emplace_back(-f[e], static_cast<int32_t>(e));
      std::stable_sort(cand.begin(), cand.end());
      if (static_cast<int>(cand.size()) > o.arc_tests) cand.resize(static_cast<size_t>(o.arc_tests));
      if (cand.empty()) return false;
      // the arcs by key (type, tail load, k): the indices change when G shrinks
      std::vector<std::tuple<int, int64_t, int>> keys;
      for (const auto &c : cand) {
        const auto &x = A.G->arcs[static_cast<size_t>(c.second)];
        keys.emplace_back(x.type, A.G->load[static_cast<size_t>(x.tail)], x.k);
      }
      if (o.zg != "off") {   // the tests are a resumable list (one per call while the slice lasts)
        A.arcKeys.assign(keys.rbegin(), keys.rend());
        A.stage = 5;
        return arcTestsRun(A, T, rhs, install);
      }
      const double t0 = nowSec();
      int64_t removed = 0;
      for (const auto &key : keys) {
        if (A.closed || remaining() <= 0) break;
        int32_t e = -1;
        for (size_t q = 0; q < A.G->arcs.size(); ++q) {
          const auto &x = A.G->arcs[q];
          if (x.type == std::get<0>(key) && x.k == std::get<2>(key) && A.G->load[static_cast<size_t>(x.tail)] == std::get<1>(key)) { e = static_cast<int32_t>(q); break; }
        }
        if (e < 0) continue;   // already removed
        ++R.g_arc_tested;
        std::vector<double> y;
        if (o.arc_test_lp == "cg") {
          // the dual form of: the LP over G with one unit of flow through e; z_e > T <=> θ*_e > 0, and its item
          // duals π satisfy max_{a ∋ e} π·a <= 1 - σ_e with d̄·π + σ_e = z_e, so θ(π) >= z_e - T (certified below)
          NodeSpec sp;
          sp.rhs = rhs;
          sp.cap = A.gcap;
          sp.ub = ub.load();
          sp.m1 = M1;
          sp.sigma = sigmaOf(sp.ub);
          sp.graph = A.G;
          sp.exchanges = false;
          sp.force_arc = e;
          sp.cols = A.glp.lpCols;
          cg::CgOptions co = nodeCg();
          co.early_stop = false;
          co.time_limit = std::max(0.01, std::min(o.arc_test_time, remaining()));
          co.abort = &altAbort;
          const cg::CgResult cr = cg::runColGen(in, D, co, pool, &sp);
          {
            std::lock_guard<std::mutex> lk(statMu);
            addPricingStats(cr);
            R.cg_iters_total += cr.iters;
          }
          if (cr.status == "timeout" || cr.duals.size() < n) continue;
          if (lpVerdict(cr, {}, "arc-test-integral") == 1 && ub.load() > 0 && R.lb_root >= ub.load()) { A.closed = true; break; }
          // the duals only select a candidate; the exact integer test below (certifyGraph) decides
          if (!(cr.farley > static_cast<double>(T) + 1e-9) && !cr.lp_infeasible && !cr.art_left) continue;
          y.assign(cr.duals.begin(), cr.duals.begin() + static_cast<long>(n));
        } else {
          ArcTestResult X = arcTest(*A.G, rhs, A.gcap, T, {e}, cg::steadyNow() + std::max(0.01, std::min(o.arc_test_time, remaining())),
                                    std::max(0.05, std::min(o.arc_test_time, remaining())), o.arc_test_lp == "ipm");
          if (X.certs.empty()) continue;
          y = X.certs[0].piF;
        }
        GraphCert C = certifyGraph(*A.G, A.gcap, rhs, y, T);
        if (!C.ok) continue;
        std::vector<int64_t> Fv, Bv;
        cg::graphLongest(*A.G, C.p, A.gcap, &Fv, &Bv);
        const auto &x = A.G->arcs[static_cast<size_t>(e)];
        const int64_t f = Fv[static_cast<size_t>(x.tail)], b = Bv[static_cast<size_t>(x.head)];
        if (f != cg::kGraphNeg && b != cg::kGraphNeg && f + static_cast<int64_t>(x.k) * C.p[static_cast<size_t>(x.type)] + b >= C.thr) continue;
        ++R.g_arc_removed;
        removed += install(filterGraph(*A.G, C.p, A.gcap, C.thr));
      }
      R.g_arc_removed_arcs += removed;
      R.t_g_arc += nowSec() - t0;
      return removed > 0;
    }
    if (A.stage == 6) {   // the end of a fixing round: another round when G shrank by >= fix_shrink, else the final LP
      if (A.roundArcs > 0 && static_cast<double>(A.roundArcs - A.G->itemArcs) >= o.fix_shrink * static_cast<double>(A.roundArcs)) {
        A.roundArcs = A.G->itemArcs;
        A.stage = 3;
      } else {
        A.stage = 7;
      }
      return proofUnitG(A, rn, res, root, T, did);
    }
    if (A.stage == 7) {   // the LP over the final graph (the tree's root LP)
      if (A.glpGraph != A.G.get()) {
        solveGlp(A, T);
        if (!A.glpPending) A.stage = 8;
        return true;
      }
      A.stage = 8;
      return proofUnitG(A, rn, res, root, T, did);
    }
    if (A.stage == 8) {   // subset-row cut rounds on G
      if (o.cuts == "root" || o.cuts == "tree") return cutUnitG(A, T, did);
      A.stage = 9;
    }
    did = false;
    return false;
  }

  // one subset-row cut round on G at the root: separation from the LP over G (complete enumeration of the
  // fractional support's triples), at most cut_per_round new cuts (idle cuts — zero dual, positive slack — dropped), the LP
  // over G with all cuts priced by the cut-aware DAG pricer; its certified bound > T proves the root. Ends
  // with no violated triple or after two rounds whose LP rise is < cut_stall_tol (the stall rule; no time cap)
  bool cutUnitG(Alt &A, int64_t T, bool &did) {
    did = true;
    if (!A.haveGlp || A.glp.lambda.empty() || R.gc_rounds >= o.cut_root_rounds) { A.stage = 9; did = false; return false; }
    const double t0 = nowSec();
    std::vector<int64_t> rhs(in.d.begin(), in.d.end());
    std::vector<std::pair<std::vector<int32_t>, double>> sol;
    for (const auto &l : A.glp.lambda) if (l.second > 1e-9) sol.emplace_back(pool.dense(static_cast<size_t>(l.first)), l.second);
    std::vector<cg::SrRow> cur = rootCutRows ? *rootCutRows : std::vector<cg::SrRow>();
    SepStats ss;
    std::vector<SepCut> sep = separateTriples(sol, rhs, o.cut_per_round, cur, cg::steadyNow() + std::max(0.01, std::min(o.cut_round_time, remaining())), 1e-6, &ss);
    if (sep.empty()) {
      R.gc_status = ss.timeout ? "sep-timeout" : "no-violation";
      A.stage = 9;
      R.t_gc += nowSec() - t0;
      return false;
    }
    if (R.gc_z_first < 0) R.gc_z_first = A.glp.z_rmp;
    // idle cuts out: dual 0 and positive slack in the last LP (rows n .. n + |cur| - 1 at the root: no pair rows)
    std::vector<cg::SrRow> keep;
    if (A.glp.duals.size() == n + cur.size()) {
      for (size_t k = 0; k < cur.size(); ++k) {
        double act = 0;
        for (const auto &x : sol) act += x.second * static_cast<double>(cg::srCoef(cur[k], x.first));
        const bool idle = std::fabs(A.glp.duals[n + k]) < 1e-9 && act < cur[k].rhs - 1e-6;
        if (!idle) keep.push_back(cur[k]);
      }
    } else {
      keep = cur;
    }
    for (const auto &c : sep) keep.push_back(c.cut);
    rootCutRows = std::make_shared<const std::vector<cg::SrRow>>(std::move(keep));
    const double z0 = A.glp.z_rmp;
    ++R.gc_rounds;
    R.gc_added += static_cast<long>(sep.size());
    R.gc_active = static_cast<long>(rootCutRows->size());
    const bool closed = solveGlp(A, T);
    R.gc_z_last = A.glp.z_rmp;
    R.t_gc += nowSec() - t0;
    if (closed) { R.root_closed_by = "cuts-graph"; R.gc_status = "proof"; return true; }
    if (A.timeout) return true;
    A.cutStall = A.glp.z_rmp - z0 < o.cut_stall_tol ? A.cutStall + 1 : 0;
    if (A.cutStall >= 2) { R.gc_status = "stall"; A.stage = 9; }
    else R.gc_status = "run";
    return true;
  }

  // one unit of the proof side
  bool proofUnit(Alt &A, Node &rn, Residual &res, cg::CgResult &root, int T, bool &did) {
    did = true;
    const int64_t u = ub.load();
    if (A.stage == 0) {   // the full-pattern budget master (Theorem 6; slack_mode auto)
      cg::InitData D2 = D;
      D2.ub = u;
      for (size_t k = 0; k < pool.size(); ++k)   // the full patterns found so far seed the budget master
        if (pool[k].load == M1) D2.patterns.emplace_back(0u, pool.dense(k));
      cg::CgOptions rc2 = o.cg;
      rc2.slack_budget = true;
      rc2.slack_mode = "full";
      rc2.time_limit = std::max(0.01, remaining());
      rc2.threads = T;
      rc2.deterministic = o.deterministic;
      const double t2 = nowSec();
      cg::CgResult root2 = cg::runColGen(in, D2, rc2, pool, nullptr);
      farkasStats(root2);
      R.t_root_full = nowSec() - t2;
      R.slack_auto = 1;
      {
        std::lock_guard<std::mutex> lk(statMu);
        R.cg_iters_total += root2.iters;
        R.cols_total += root2.cols_added;
        R.exact_calls_total += root2.exact_calls;
      }
      if (altParallel) pendingFull = true;   // applied after the two root searches join (the primal side reads o.cg)
      else o.cg.slack_mode = "full";
      A.stage = 1;
      if (root2.status == "timeout") { A.timeout = true; return true; }
      R.lb_root = std::max(R.lb_root, root2.lb);
      if (ub.load() > 0 && R.lb_root >= ub.load()) { A.closed = true; R.root_closed_by = "full-pattern"; R.root_cert = "bound"; return true; }
      // the full-pattern master infeasible -> no perfect packing, UB optimal (Theorem 6-(f)); integral -> packing
      {
        if (o.log >= 1)
          std::fprintf(stderr, "bp %s full-pattern master: status %s z %.9f farley %.9f lb %lld slack %.3g lp_infeasible %d iters %ld nu %.3g\n", in.name.c_str(),
                       root2.status.c_str(), root2.z_rmp, root2.farley, (long long) root2.lb, root2.slack, root2.lp_infeasible ? 1 : 0, root2.iters, root2.nu_bar);
        const int v = lpVerdict(root2, {}, "full-pattern-integral");
        if (v == 2) { A.closed = true; R.root_closed_by = "full-pattern-infeasible"; R.root_cert = "farkas"; return true; }
        if (ub.load() > 0 && R.lb_root >= ub.load()) { A.closed = true; R.root_closed_by = "full-pattern-integral"; R.root_cert = "packing"; return true; }
      }
      A.root2Cols = root2.lpCols;
      root = root2;
      rn.lb = R.lb_root;
      rn.capOv = capOverrides(root.cap, res);
      rootExch = root.lpExch;
      if (!altParallel) rootGuide.clear();   // the primal side writes it concurrently (cleared after the join)
      return true;
    }
    if (A.stage == 1) {   // cut rounds, one round per unit
      if (!A.cuts) {
        if (!o.gf_cuts || o.cuts != "cap" || !(root.lb == u - 1 && root.z_rmp - std::floor(root.z_rmp + 1e-9) <= 1e-3)) {
          A.stage = 2;
          return proofUnit(A, rn, res, root, T, did);
        }
        std::vector<int> Pc(root.lpCols.begin(), root.lpCols.end());
        for (const auto &l : root.lambda) Pc.push_back(l.first);
        std::sort(Pc.begin(), Pc.end());
        Pc.erase(std::unique(Pc.begin(), Pc.end()), Pc.end());
        std::vector<std::vector<int32_t>> cols;
        for (int k : Pc) {
          auto a = pool.dense(static_cast<size_t>(k));
          bool ok = true;
          for (size_t i = 0; i < n; ++i) ok &= a[i] <= in.d[i];
          if (ok) cols.push_back(std::move(a));
        }
        A.CR = RootCutsResult();
        A.CR.ub = u;
        A.CR.lb_cuts = -1e300;
        A.CR.z_cuts = root.z_rmp;
        RootCutsOptions co;
        co.cut_time = 0;
        A.cuts = std::make_unique<CutRounds>(in, std::move(cols), co, A.CR);
      }
      const double z0 = A.CR.z_cuts;
      const long c0 = A.CR.cuts_added;
      const double t0 = nowSec();
      const bool more = A.cuts->step(nowSec() + std::max(0.01, std::min(o.cut_round_time, remaining())));
      R.t_root_cuts += nowSec() - t0;
      if (!A.CR.int_bins.empty()) {   // an integral cut-LP solution
        std::vector<int64_t> r(in.d.begin(), in.d.end());
        for (const auto &b : A.CR.int_bins)
          for (size_t i = 0; i < n; ++i) r[i] -= b[i];
        Bins tb = trim(A.CR.int_bins, r);
        if (validSolution(in, tb)) tryIncumbent(tb, "cuts-lp-integral");
        A.CR.int_bins.clear();
        if (ub.load() > 0 && R.lb_root >= ub.load()) return true;
      }
      R.t_gf_cuts = R.t_root_cuts;
      R.gf_cuts_lb = A.CR.lb_cert > -1e299L ? static_cast<double>(A.CR.lb_cert) : A.CR.lb_cuts;
      R.gf_cuts_added = A.CR.cuts_added;
      R.gf_cuts_rounds = A.CR.rounds;
      R.gf_cuts_status = A.CR.stalled ? A.CR.status + "-stall" : A.CR.status.empty() ? "run" : A.CR.status;
      if (!more) {
        if (A.CR.proof_cert) { A.closed = true; R.root_closed_by = "cuts"; R.root_cert = "bound"; return true; }
        if (!A.CR.pi_best.empty()) { A.CP.pi = A.CR.pi_best; A.CP.lb = A.CR.lb_cuts; }
        A.cuts.reset();
        A.stage = 2;
      }
      return A.CR.z_cuts > z0 + 1e-10 || A.CR.cuts_added > c0;
    }
    if (A.stage >= 2 && gSpace()) return proofUnitG(A, rn, res, root, u - 1, did);
    if (A.stage == 2) {   // the graph members (σ-graph, the full-pattern master's dual, the cut member)
      GfInput I;
      if (!o.mip) I.ip_max_arcs = -1;   // mip = off (cross-checks): no arc-flow IP
      EnumRes E;
      const std::vector<double> *fy = nullptr;
      if (!o.fix || !graphInput(res, {}, root, A.CP, true, I, fy, E)) { A.stage = 4; return true; }
      A.F = fixInput(rn, root, true, I, *fy);
      A.F.deadline = cg::steadyNow() + std::max(0.01, remaining());
      const double t0 = nowSec();
      fixRoundsRun(in, A.F, A.FS, 0, false);
      R.t_root_build += nowSec() - t0;
      A.stage = A.FS.finished ? 4 : 3;
      if (A.FS.R.closed && !mipClosureOff(certOfVerdict("closed-" + A.FS.R.closed_by))) { A.closed = true; R.root_closed_by = "graph-" + A.FS.R.closed_by; R.root_cert = certOfVerdict("closed-" + A.FS.R.closed_by); }
      return true;
    }
    if (A.stage == 3) {   // one unit of the fixing rounds (the IP is the primal side's)
      const int64_t before = A.sliceArcs;
      const double t0 = nowSec();
      fixRoundsRun(in, A.F, A.FS, 1, false);
      R.t_root_fix += nowSec() - t0;
      if (!A.FS.R.bins.empty()) {   // an integral arc-flow LP solution
        std::vector<int64_t> r(in.d.begin(), in.d.end());
        for (const auto &b : A.FS.R.bins)
          for (size_t i = 0; i < n; ++i) r[i] -= b[i];
        Bins tb = trim(A.FS.R.bins, r);
        if (validSolution(in, tb)) tryIncumbent(tb, "arcflow-lp-integral");
        A.FS.R.bins.clear();
      }
      if (A.FS.finished) {
        A.stage = 4;
        if (A.FS.R.closed && !mipClosureOff(certOfVerdict("closed-" + A.FS.R.closed_by))) { A.closed = true; R.root_closed_by = "graph-" + A.FS.R.closed_by; R.root_cert = certOfVerdict("closed-" + A.FS.R.closed_by); }
        if (A.FS.R.verdict == "limit" && remaining() <= 0) A.timeout = true;
      }
      return A.FS.arcs < before && static_cast<double>(before - A.FS.arcs) >= o.fix_shrink * static_cast<double>(before);
    }
    did = false;
    return false;
  }

  // ------------------------------------------------------------ J0: the pricer microbenchmark on the root's G
  void j0Bench(Alt &A, int64_t T) {
    o.time_limit = elapsed() + 600;   // the bench's own budget after the root phase (a diagnostic mode)
    FILE *f = std::fopen(o.j0_csv.c_str(), "w");
    if (!f) return;
    std::fprintf(f, "instance,class,n,c,status,ncuts,g_item_arcs,g_arcs,g_vertices,g_lp_z,alt_end,root_closed_by,dual_points,"
                    "dag_ms,dag_calls,knap_ms,knap_calls,knapwin_ms,knapwin_calls,cutcap_ms,cutcap_calls,cutcap_capped,cutwidth_max,"
                    "cutwidth_mean,exact_bits,bb_nodes,cut_cg_iters,cut_cg_s,z_cuts,ip_s,ip_verdict,arctest_s,arctest_theta,arctest_compact_s,arctest_compact_theta,t_root_s,"
                    "lp_graph_ms_per_iter,lp_graph_iters,lp_graph_z,lp_graph_dag_calls,lp_graph_heur_calls,lp_graph_heur_hits,lp_full_ms_per_iter,lp_full_iters,lp_full_z\n");
    auto head = [&](const std::string &st, int nc) {
      std::fprintf(f, "%s,\"%s\",%zu,%lld,%s,%d,%lld,%zu,%d,%.9f,%s,%s", in.name.c_str(), in.cls.c_str(), n, (long long) in.c, st.c_str(), nc,
                   A.G ? (long long) A.G->itemArcs : -1LL, A.G ? A.G->arcs.size() : 0, A.G ? A.G->nv() : 0, A.haveGlp ? A.glp.z_rmp : -1.0,
                   R.alt_end.c_str(), R.root_closed_by.empty() ? "-" : R.root_closed_by.c_str());
    };
    if (!A.G || !A.haveGlp || A.G->empty()) {
      head(A.closed ? "closed" : "no-graph", 0);
      std::fprintf(f, ",0,,,,,,,,,,,,,,,,,,,,,,,%.3f,,,,,,,,,\n", elapsed());
      std::fclose(f);
      return;
    }
    const cg::KeptGraph &G = *A.G;
    std::vector<int64_t> rhs(in.d.begin(), in.d.end());
    // dual points: the LP over G's final duals and mixes with the full-pattern dual w / M1 (the same points for every pricer)
    std::vector<std::vector<double>> pts;
    std::vector<double> y0(A.glp.duals.begin(), A.glp.duals.begin() + static_cast<long>(std::min(n, A.glp.duals.size())));
    y0.resize(n, 0.0);
    for (double a : {0.0, 0.25, 0.5, 0.75}) {
      std::vector<double> q(n);
      for (size_t i = 0; i < n; ++i) q[i] = std::max(0.0, (1 - a) * y0[i] + a * static_cast<double>(in.w[i]) / static_cast<double>(M1));
      pts.push_back(q);
    }
    cg::PricerOptions po;
    po.split = true;
    po.harvest = true;
    po.harvest_cap = o.cg.harvest_cap;
    po.cert_bits = o.cg.cert_bits;
    po.eps = o.cg.eps;
    po.pair_bb_cap = o.cg.pair_bb_cap;
    po.K = o.cg.K;
    po.K_exact = o.cg.K_exact;
    const int reps = std::max(1, o.j0_reps);
    auto timeit = [&](const std::function<void(const std::vector<double> &)> &fn, long &calls) {
      const double t0 = nowSec();
      calls = 0;
      for (int r = 0; r < reps; ++r)
        for (const auto &q : pts) { fn(q); ++calls; }
      return 1000.0 * (nowSec() - t0) / static_cast<double>(std::max(1L, calls));
    };
    // IP and arc test on G (once)
    double ipS = -1, atS = -1, atTheta = 0, atcS = -1, atcTheta = 0;
    std::string ipV = "-";
    const bool bigG = G.arcs.size() > 1000000;   // no IP / compact LP above 1e6 arcs (J0 OOMs at 5e6 under 13 GB)
    if (!bigG) {
      const double t0 = nowSec();
      GfResult X = arcFlowGraph(in, G, rhs, A.gcap, T, true, "ip", o.j0_ip_time, o.gf_presolve_max);
      ipS = nowSec() - t0;
      ipV = X.verdict;
    } else {
      ipV = "skip-size";
    }
    {
      std::vector<std::vector<int32_t>> P;
      std::vector<double> w;
      for (const auto &l : A.glp.lambda) if (l.second > 1e-9) { P.push_back(pool.dense(static_cast<size_t>(l.first))); w.push_back(l.second); }
      const std::vector<double> fl = arcFlows(G, P, w);
      int32_t best = -1;
      for (size_t e = 0; e < fl.size(); ++e)
        if (G.arcs[e].type >= 0 && fl[e] > 1e-9 && fl[e] < 1 - 1e-9 && (best < 0 || fl[e] > fl[static_cast<size_t>(best)])) best = static_cast<int32_t>(e);
      if (best >= 0) {
        {   // the dual form (default): the LP over G with one unit through the arc, by CG with the DAG pricer
          NodeSpec sp;
          sp.rhs = rhs;
          sp.cap = A.gcap;
          sp.ub = ub.load();
          sp.m1 = M1;
          sp.sigma = sigmaOf(sp.ub);
          sp.graph = A.G;
          sp.exchanges = false;
          sp.force_arc = best;
          sp.cols = A.glp.lpCols;
          cg::CgOptions co = nodeCg();
          co.early_stop = false;
          co.time_limit = 120;
          const double t0 = nowSec();
          const cg::CgResult cr = cg::runColGen(in, D, co, pool, &sp);
          atS = nowSec() - t0;
          atTheta = cr.z_rmp - static_cast<double>(T);
        }
        if (!bigG) {
          ArcTestResult X2 = arcTest(G, rhs, A.gcap, T, {best}, cg::steadyNow() + 60, 60, true);   // the compact LP (IPM), 60 s
          atcS = X2.t;
          atcTheta = X2.theta.empty() ? -1e300 : X2.theta[0];
        }
      }
    }
    // (3): the LP over the root's patterns from the same start (the full-pattern master's columns), priced over G
    // (knapsack-first + the exact DAG pass) and in the full space (the knapsack node pricer, full-pattern window): pricing
    // time per CG iteration
    double spG = -1, spF = -1, zG = -1, zF = -1;
    long itG = 0, itF = 0;
    long long dagG = 0, heurG = 0, hitG = 0;
    for (int sg = 0; sg < 2; ++sg) {
      NodeSpec sp;
      sp.rhs = rhs;
      sp.cap = A.gcap;
      sp.ub = ub.load();
      sp.m1 = M1;
      sp.sigma = sigmaOf(sp.ub);
      sp.exchanges = false;
      sp.cols = A.root2Cols;
      if (sg == 0) sp.graph = A.G;
      cg::CgOptions co = nodeCg();
      co.early_stop = false;
      co.slack_mode = "full";
      co.time_limit = 300;
      const cg::CgResult cr = cg::runColGen(in, D, co, pool, &sp);
      const double ms = cr.iters > 0 ? 1000.0 * cr.t_pricing / static_cast<double>(cr.iters) : -1;
      if (sg == 0) { spG = ms; itG = cr.iters; zG = cr.z_rmp; dagG = cr.graph_calls; heurG = cr.graph_heur_calls; hitG = cr.graph_heur_hits; }
      else { spF = ms; itF = cr.iters; zF = cr.z_rmp; }
    }
    std::vector<std::pair<std::vector<int32_t>, double>> sol;
    for (const auto &l : A.glp.lambda) if (l.second > 1e-9) sol.emplace_back(pool.dense(static_cast<size_t>(l.first)), l.second);
    std::vector<SepCut> sep = separateTriples(sol, rhs, 30, {}, cg::steadyNow() + 60);
    for (int nc : {0, 10, 30}) {
      if (nc > 0 && static_cast<int>(sep.size()) < nc && nc != 10) break;
      std::vector<cg::SrRow> cuts;
      for (int k = 0; k < nc && k < static_cast<int>(sep.size()); ++k) cuts.push_back(sep[static_cast<size_t>(k)].cut);
      std::vector<std::vector<double>> ptsSave = pts;
      long cgIters = 0;
      double cgS = 0, zc = A.glp.z_rmp;
      std::vector<double> gam;
      if (!cuts.empty()) {   // the LP over G with the cuts: its duals over [items | cuts] become the dual points
        NodeSpec sp;
        sp.rhs = rhs;
        sp.cap = A.gcap;
        sp.ub = ub.load();
        sp.m1 = M1;
        sp.sigma = sigmaOf(sp.ub);
        sp.graph = A.G;
        sp.exchanges = false;
        sp.cuts = cuts;
        sp.cols = A.glp.lpCols;
        cg::CgOptions co = nodeCg();
        co.early_stop = false;
        const double t0 = nowSec();
        const cg::CgResult cr = cg::runColGen(in, D, co, pool, &sp);
        cgS = nowSec() - t0;
        cgIters = cr.iters;
        zc = cr.z_rmp;
        if (cr.duals.size() == n + cuts.size()) {
          for (auto &q : pts) for (size_t i = 0; i < n; ++i) q[i] = std::max(0.0, cr.duals[i]);
          gam.assign(cr.duals.begin() + static_cast<long>(n), cr.duals.end());
        }
      }
      // the DAG pricer (with the cut duals); the knapsack pricers at the same item duals (no cuts); the capacity cut pricer
      cg::GraphPricer GP(in, A.G, po, A.gcap, {}, {}, rhs, cuts, o.cg.graph_harvest, o.cg.graph_bits);
      long dagCalls = 0, kCalls = 0, kwCalls = 0, ccCalls = 0, ccCapped = 0;
      std::vector<cg::Candidate> out;
      const double dagMs = timeit([&](const std::vector<double> &q) {
        std::vector<double> qq = q;
        for (double g : gam) qq.push_back(std::min(0.0, g));
        qq.resize(n + cuts.size(), 0.0);
        out.clear();
        GP.exact(qq, qq, out);
      }, dagCalls);
      double kMs = -1, kwMs = -1, ccMs = -1;
      if (nc == 0) {
        cg::Pricer P(in, po);
        kMs = timeit([&](const std::vector<double> &q) { out.clear(); P.exact(q, q, out); }, kCalls);
        cg::NodePricer NP(in, po, A.gcap, {}, {}, rhs, M1, "fknap");
        kwMs = timeit([&](const std::vector<double> &q) { out.clear(); NP.exact(q, q, out, false); }, kwCalls);
      } else {
        std::vector<SrCut> rc;
        for (const auto &c : cuts) rc.push_back({c.S, static_cast<int64_t>(c.rhs)});
        std::vector<int64_t> qq(cuts.size());
        for (size_t k = 0; k < cuts.size(); ++k) qq[k] = static_cast<int64_t>(std::ceil(std::ldexp(k < gam.size() ? std::min(0.0, gam[k]) : 0.0, 30)));
        ccMs = timeit([&](const std::vector<double> &q) {
          std::vector<int64_t> p(n);
          for (size_t i = 0; i < n; ++i) p[i] = static_cast<int64_t>(std::floor(std::ldexp(std::max(0.0, q[i]), 30)));
          std::vector<int32_t> best;
          int64_t v, up;
          if (!cutPrice(in, A.gcap, p, rc, qq, 20000000, best, v, up)) ++ccCapped;
        }, ccCalls);
      }
      const cg::GraphPricerStats &gs = GP.stats();
      head("ok", static_cast<int>(cuts.size()));
      std::fprintf(f, ",%zu,%.4f,%ld,%.4f,%ld,%.4f,%ld,%.4f,%ld,%ld,%d,%.3f,%d,%lld,%ld,%.3f,%.9f,%.3f,%s,%.3f,%.6g,%.3f,%.6g,%.3f\n", pts.size(), dagMs,
                   dagCalls, kMs, kCalls, kwMs, kwCalls, ccMs, ccCalls, ccCapped, gs.max_cutwidth,
                   gs.calls ? gs.sum_mean_cutwidth / static_cast<double>(gs.calls) : 0.0, gs.max_exact_bits, gs.bb_nodes, cgIters, cgS, zc, ipS, ipV.c_str(), atS,
                   atTheta, atcS, atcTheta, elapsed());
      std::fseek(f, -1, SEEK_CUR);   // replace the newline: the space comparison columns
      std::fprintf(f, ",%.4f,%ld,%.9f,%lld,%lld,%lld,%.4f,%ld,%.9f\n", spG, itG, zG, dagG, heurG, hitG, spF, itF, zF);
      std::fflush(f);
      pts = ptsSave;
      if (remaining() <= 0) break;
    }
    std::fclose(f);
  }

  // ---------------------------------------------------------------- the two root searches on two threads
  // The primal side (cover + dives, then the IP on G and the DFS dive on the published G) and the proof side (the units of
  // the alternation) run concurrently; the proof side publishes each new graph and LP over G (altMu), the primal side takes
  // them between units. Both stop when the root is decided; after the proof side has finished, the primal side continues
  // while it makes progress (at most 2 slices without progress); then the tree runs with the requested workers.
  int alternateParallel(Node &rn, Residual &res, cg::CgResult &root, int T) {
    Alt AQ, AP;   // the proof side's state and the primal side's view
    const double ta = nowSec();
    altParallel = true;
    altAbort.store(false);
    std::atomic<bool> proofDone{false}, primalDone{false}, closed{false};
    std::atomic<int64_t> lbAlt{R.lb_root};
    struct Pub { std::shared_ptr<const cg::KeptGraph> G; cg::CgResult glp; bool have = false; std::vector<int64_t> gcap; long ver = 0; } pub;
    auto decided = [&] { return closed.load() || (ub.load() > 0 && lbAlt.load() >= ub.load()); };
    cg::CgResult root0 = root;   // the primal side's root LP (the proof side may replace `root` by the full-pattern master)
    Node rnP = rn;
    Residual resP = res;
    std::thread prim([&] {
      long seen = 0;
      double lastProgress = nowSec();
      while (!decided() && remaining() > 0 && !altAbort.load()) {
        {
          std::lock_guard<std::mutex> lk(altMu);
          if (pub.ver != seen) { seen = pub.ver; AP.G = pub.G; AP.glp = pub.glp; AP.haveGlp = pub.have; AP.gcap = pub.gcap; }
        }
        bool did = true;
        const double t0 = nowSec();
        const bool p = primalUnit(AP, rnP, resP, root0, did);
        {
          std::lock_guard<std::mutex> lk(statMu);
          R.t_alt_primal += nowSec() - t0;
          if (did) ++R.alt_units_primal;
        }
        if (AP.closed) { closed.store(true); break; }
        if (p) lastProgress = nowSec();
        if (!did) {
          if (proofDone.load()) break;   // nothing to do and no new graph will come
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          continue;
        }
        if (proofDone.load() && nowSec() - lastProgress > 2 * o.slice) break;
      }
      primalDone.store(true);
    });
    // the proof side on this thread
    while (!decided() && remaining() > 0 && !AQ.timeout) {
      bool did = true;
      const double t0 = nowSec();
      proofUnit(AQ, rn, res, root, T, did);
      R.t_alt_proof += nowSec() - t0;
      if (did) ++R.alt_units_proof;
      lbAlt.store(R.lb_root);
      {
        std::lock_guard<std::mutex> lk(altMu);
        if (AQ.G != pub.G || (AQ.haveGlp && (!pub.have || AQ.glpGraph != pub.G.get() || AQ.glp.iters != pub.glp.iters))) {
          pub.G = AQ.G;
          pub.glp = AQ.glp;
          pub.have = AQ.haveGlp && AQ.glpGraph == AQ.G.get();
          pub.gcap = AQ.gcap;
          ++pub.ver;
        }
      }
      if (AQ.closed) { closed.store(true); break; }
      if (!did) break;   // exhausted
    }
    proofDone.store(true);
    if (decided() || AQ.timeout) altAbort.store(true);
    prim.join();
    if (R.slack_auto) rootGuide.clear();   // the root LP is the full-pattern master's (or G's) now
    altAbort.store(false);
    altParallel = false;
    if (pendingFull) { o.cg.slack_mode = "full"; pendingFull = false; }
    R.t_alt = nowSec() - ta;
    R.alt_end = closed.load() || AP.closed ? "proof" : decided() ? "primal" : AQ.timeout || remaining() <= 0 ? "timeout" : "exhausted";
    if (AP.closed && R.root_closed_by.empty()) R.root_closed_by = "graph-ip";
    if (gSpace() && AQ.G && AQ.haveGlp && !decided() && !AQ.timeout) {   // the tree starts from the LP over G
      root = AQ.glp;
      R.lb_root = std::max(R.lb_root, std::min(root.lb, ub.load()));
      rn.lb = R.lb_root;
      rn.g = AQ.G;
      rn.cuts = rootCutRows;
      rn.capOv = capOverrides(root.cap, res);
      rootExch = root.lpExch;
      rootGuide.clear();
      R.fix_root_verdict = R.fix_root_verdict.empty() ? "open" : R.fix_root_verdict;
      R.fix_root_arcs_members = R.g_arcs_members;
      R.fix_root_arcs_final = AQ.G->itemArcs;
    }
    if (AQ.FS.started) {
      const FixRoundsResult &X = AQ.FS.R;
      fixStats(X, true, X.verdict == "closed" ? "closed-" + X.closed_by : AQ.FS.finished ? X.verdict : "open");
    }
    rootAltDone = true;
    if (decided()) return 1;
    return AQ.timeout || remaining() <= 0 ? -1 : 0;
  }

  // 1: the root is decided, 0: the tree follows, -1: the time limit
  int alternate(Node &rn, Residual &res, cg::CgResult &root, int T) {
    Alt A;
    const double ta = nowSec();
    const double share = o.root_share > 0 ? o.root_share * remaining() : 1e300;
    auto decided = [&] { return A.closed || (ub.load() > 0 && R.lb_root >= ub.load()); };
    int idlePairs = 0;
    double sliceLen = o.slice_growth ? o.slice0 : o.slice;   // s0, 2 s0, 4 s0,... capped
    while (true) {
      if (remaining() <= 0 || A.timeout) { R.alt_end = "timeout"; break; }
      bool prog = false, idle[2] = {true, true};
      for (int side = 0; side < 2 && !decided() && !A.timeout && remaining() > 0; ++side) {
        const double ts = nowSec(), tEnd = ts + sliceLen;
        A.sliceArcs = A.FS.arcs;
        do {
          bool did = true;
          const bool p = side == 0 ? primalUnit(A, rn, res, root, did) : proofUnit(A, rn, res, root, T, did);
          if (o.log >= 1)
            std::fprintf(stderr, "bp %s alt %s unit stage %d did %d progress %d arcs %lld ub %lld t %.2f\n", in.name.c_str(), side == 0 ? "primal" : "proof",
                         A.stage, did ? 1 : 0, p ? 1 : 0, (long long) A.FS.arcs, (long long) ub.load(), elapsed());
          if (!did) break;
          idle[side] = false;
          prog |= p;
          ++(side == 0 ? R.alt_units_primal : R.alt_units_proof);
        } while (nowSec() < tEnd && !decided() && !A.timeout && remaining() > 0);
        if (!idle[side]) {
          ++(side == 0 ? R.alt_slices_primal : R.alt_slices_proof);
          (side == 0 ? R.t_alt_primal : R.t_alt_proof) += nowSec() - ts;
        }
      }
      if (decided()) { R.alt_end = A.closed ? "proof" : "primal"; break; }
      if (A.timeout || remaining() <= 0) { R.alt_end = "timeout"; break; }
      if (idle[0] && idle[1]) { R.alt_end = "exhausted"; break; }
      idlePairs = prog ? 0 : idlePairs + 1;
      if (idlePairs >= 2) { R.alt_end = "stalled"; break; }
      if (nowSec() - ta > share) { R.alt_end = "share"; break; }
      if (o.slice_growth) sliceLen = std::min(o.slice_cap, 2 * sliceLen);
    }
    R.t_alt = nowSec() - ta;
    if (A.G && A.haveGlp) {   // z_G - T and the item arcs with fractional flow at the end of the root phase
      R.diag_zg_root_gap = A.glp.z_rmp - static_cast<double>(ub.load() - 1);
      std::vector<std::vector<int32_t>> P;
      std::vector<double> w;
      for (const auto &l : A.glp.lambda) if (l.second > 1e-9) { P.push_back(pool.dense(static_cast<size_t>(l.first))); w.push_back(l.second); }
      if (A.glpGraph == A.G.get()) {
        const std::vector<double> fl = arcFlows(*A.G, P, w);
        R.diag_frac_arcs = 0;
        for (size_t e = 0; e < fl.size(); ++e) R.diag_frac_arcs += A.G->arcs[e].type >= 0 && fl[e] > 1e-9 && std::fabs(fl[e] - std::round(fl[e])) > 1e-9;
      }
    } else if (R.slack_auto) {
      R.diag_zg_root_gap = root.z_rmp - static_cast<double>(ub.load() - 1);
    }
    if (gSpace() && A.G && A.haveGlp && !A.closed && !A.timeout) {   // the tree starts from the LP over G
      root = A.glp;
      R.lb_root = std::max(R.lb_root, std::min(root.lb, ub.load()));
      rn.lb = R.lb_root;
      rn.g = A.G;
      rn.cuts = rootCutRows;
      rn.capOv = capOverrides(root.cap, res);
      rootExch = root.lpExch;
      rootGuide.clear();
      R.fix_root_verdict = R.fix_root_verdict.empty() ? "open" : R.fix_root_verdict;
      R.fix_root_arcs_members = R.g_arcs_members;
      R.fix_root_arcs_final = A.G->itemArcs;
    }
    if (A.FS.started) {
      const FixRoundsResult &X = A.FS.R;
      fixStats(X, true, X.verdict == "closed" ? "closed-" + X.closed_by : A.FS.finished ? X.verdict : "open");
    }
    rootAltDone = true;
    if (!o.j0_csv.empty()) { j0Bench(A, ub.load() - 1); return 2; }
    if (decided()) return 1;
    return A.timeout || remaining() <= 0 ? -1 : 0;
  }

  // CG times of the tree nodes so far (the decision stop's time safeguard: 10 x their median; none before the first)
  std::vector<double> nodeCgTimes;
  // (safeguard = v19): 10 x the median over all tree nodes so far, floor decision_floor s, decision_first s before the
  // first node has finished
  double decisionCap() {
    std::lock_guard<std::mutex> lk(statMu);
    if (o.safeguard == "v20") return 0;   // no wall-clock cap (decisionIters)
    const bool v19 = o.safeguard == "v19";
    if (nodeCgTimes.empty()) return v19 ? o.decision_first : 0;
    std::vector<double> t = nodeCgTimes;
    std::nth_element(t.begin(), t.begin() + static_cast<long>(t.size() / 2), t.end());
    return v19 ? std::max(o.decision_floor, 10.0 * t[t.size() / 2]) : 10.0 * std::max(0.01, t[t.size() / 2]);
  }

  // (safeguard = v20): the decision stop's iteration cap, max(decision_floor_it, 10 x the median CG iterations of the tree
  // nodes so far), decision_first_it before the first node (deterministic: no wall clock); 0 for the other safeguards
  std::vector<long> nodeCgIters;
  long decisionIters() {
    if (o.safeguard != "v20") return 0;
    std::lock_guard<std::mutex> lk(statMu);
    if (nodeCgIters.empty()) return o.decision_first_it;
    std::vector<long> t = nodeCgIters;
    std::nth_element(t.begin(), t.begin() + static_cast<long>(t.size() / 2), t.end());
    return std::max(o.decision_floor_it, 10 * t[t.size() / 2]);
  }

  // ------------------------------------------------------------ node graphs and arc masks on G_σ
  // the node's pricing graph: G_σ restricted to its mask, compacted when the mask keeps <= sigma_compact of the arcs
  std::shared_ptr<const cg::KeptGraph> sigmaNodeGraph(const Node &nd) {
    tlProf.sg_arcs = static_cast<int64_t>(sigmaG->arcs.size());
    if (!nd.smask) return sigmaG;
    const double t0s = nowSec();
    const size_t E = sigmaG->arcs.size();
    size_t kept = 0;
    for (uint64_t w : *nd.smask) kept += static_cast<size_t>(__builtin_popcountll(w));
    if (static_cast<double>(kept) > o.sigma_compact * static_cast<double>(E)) return sigmaG;
    std::vector<char> keep(E, 0);
    for (size_t e = 0; e < E; ++e) keep[e] = cg::maskHas(*nd.smask, e) ? 1 : 0;
    auto H = std::make_shared<cg::KeptGraph>(sigmaG->filter(keep));
    tlProf.sg_arcs = static_cast<int64_t>(H->arcs.size());
    tlProf.sg_compact = 1;
    tlProf.t_sg_filter = nowSec() - t0s;
    std::lock_guard<std::mutex> lk(statMu);
    ++R.sg_compacted;
    R.t_sg_filter += tlProf.t_sg_filter;
    return H;
  }
  // the arcs a DAG pass at a node with this mask reads (its compacted graph, or G_σ when the mask keeps more than
  // sigma_compact of the arcs or there is none)
  int64_t sigmaPassArcs(const std::vector<uint64_t> *mask) const {
    const int64_t E = static_cast<int64_t>(sigmaG->arcs.size());
    if (!mask) return E;
    int64_t kept = 0;
    for (uint64_t w : *mask) kept += __builtin_popcountll(w);
    return static_cast<double>(kept) > o.sigma_compact * static_cast<double>(E) ? E : kept;
  }
  // G_σ restricted to a mask (compacted when it keeps <= sigma_compact of the arcs); filter time to *tf
  std::shared_ptr<const cg::KeptGraph> compactSigma(const std::vector<uint64_t> *mask, double *tf) {
    if (!mask || sigmaPassArcs(mask) == static_cast<int64_t>(sigmaG->arcs.size())) return sigmaG;
    const double t0s = nowSec();
    const size_t E = sigmaG->arcs.size();
    std::vector<char> keep(E, 0);
    for (size_t e = 0; e < E; ++e) keep[e] = cg::maskHas(*mask, e) ? 1 : 0;
    auto H = std::make_shared<cg::KeptGraph>(sigmaG->filter(keep));
    const double dt = nowSec() - t0s;
    if (tf) *tf = dt;
    std::lock_guard<std::mutex> lk(statMu);
    ++R.sg_compacted;
    R.t_sg_filter += dt;
    return H;
  }
  // (which pricer at a node): t_arc, t_cell from one DAG pass over G_σ and one window DP at the
  // root duals (or the fixed pricer_tarc / pricer_tcell)
  double tArc = 0, tCell = 0;
  void calibratePricers(const std::vector<double> &duals) {
    std::vector<double> q(n, 0.0);
    for (size_t i = 0; i < n; ++i) q[i] = i < duals.size() ? std::max(0.0, duals[i]) : static_cast<double>(in.w[i]) / static_cast<double>(M1);
    tArc = o.pricer_tarc;
    if (tArc <= 0) {
      std::vector<int64_t> cap(n), rhs(in.d.begin(), in.d.end());
      for (size_t i = 0; i < n; ++i) cap[i] = std::max<int64_t>(0, std::min({rootCap.size() == n ? rootCap[i] : in.d[i], in.d[i], in.c / in.w[i]}));
      cg::PricerOptions po;
      po.cert_bits = o.cg.cert_bits;
      cg::GraphPricer gp(in, sigmaG, po, cap, {}, {}, rhs, {}, 1, o.sigma_bits);
      double best = 1e300;
      for (int rep = 0; rep < 2; ++rep) {   // the faster of two passes (the first one also touches the graph's memory)
        std::vector<cg::Candidate> out;
        const double t0s = nowSec();
        gp.exact(q, q, out);
        best = std::min(best, nowSec() - t0s);
      }
      tArc = std::max(1e-15, best / static_cast<double>(std::max<size_t>(1, sigmaG->arcs.size())));
    }
    tCell = o.pricer_tcell;
    if (tCell <= 0) {
      std::vector<int64_t> p(n), x;
      for (size_t i = 0; i < n; ++i) p[i] = static_cast<int64_t>(std::floor(std::ldexp(q[i], o.cg.cert_bits)));
      int64_t z = 0;
      double best = 1e300;
      for (int rep = 0; rep < 2; ++rep) {
        const double t0s = nowSec();
        cg::integerDpWindow(in, p, M1, M1, x, z, 0);
        best = std::min(best, nowSec() - t0s);
      }
      tCell = std::max(1e-15, best / (static_cast<double>(n) * static_cast<double>(in.c)));
    }
    R.pricer_tarc = tArc;
    R.pricer_tcell = tCell;
    if (o.log >= 1)
      std::fprintf(stderr, "bp %s: pricer auto, t_arc %.3g s (DAG pass %.4f s), t_cell %.3g s (window DP %.4f s)\n", in.name.c_str(), tArc,
                   tArc * static_cast<double>(sigmaG->arcs.size()), tCell, tCell * static_cast<double>(n) * static_cast<double>(in.c));
  }
  // the mean number of window-DP runs per pricing call of the window-priced σ = 0 CGs so far (1 before any call)
  double meanWindowRuns() {
    std::lock_guard<std::mutex> lk(statMu);
    return R.win_calls > 0 ? static_cast<double>(R.win_dp_runs) / static_cast<double>(R.win_calls) : 1.0;
  }
  // true: the DAG pass is predicted cheaper than one window pricing call (prof: the node profile to fill)
  bool predictSigma(int64_t arcs, NodeProf *prof) {
    const double r = meanWindowRuns();
    const double ps = tArc * static_cast<double>(arcs), pw = tCell * static_cast<double>(n) * static_cast<double>(in.c) * r;
    if (prof) { prof->pred_sigma = ps; prof->pred_window = pw; prof->r_win = r; }
    return ps < pw;
  }
  // masks of queued nodes are dropped (worst bound, then newest, first) until the live masks fit mask_cap_gb
  std::atomic<int64_t> maskBytes{0};
  void evictMasks(int64_t capB, int64_t need) {
    std::lock_guard<std::mutex> lk(qMu);
    std::vector<size_t> ord(heap.size());
    for (size_t k = 0; k < ord.size(); ++k) ord[k] = k;
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return heap[a].lb != heap[b].lb ? heap[a].lb > heap[b].lb : heap[a].id > heap[b].id; });
    for (size_t k : ord) {
      if (maskBytes.load() + need <= capB) break;
      if (!heap[k].smask) continue;
      heap[k].smask.reset();
      std::lock_guard<std::mutex> lk2(statMu);
      ++R.mask_evicted;
    }
  }
  std::shared_ptr<const std::vector<uint64_t>> storeMask(std::vector<uint64_t> &&m) {
    const int64_t b = static_cast<int64_t>(m.size() * sizeof(uint64_t));
    const int64_t capB = static_cast<int64_t>(o.mask_cap_gb * 1073741824.0);
    if (maskBytes.load() + b > capB) evictMasks(capB, b);
    if (maskBytes.load() + b > capB) { std::lock_guard<std::mutex> lk(statMu); ++R.mask_dropped; return nullptr; }
    maskBytes += b;
    {
      std::lock_guard<std::mutex> lk(statMu);
      R.mask_peak_mb = std::max(R.mask_peak_mb, static_cast<double>(maskBytes.load()) / 1048576.0);
    }
    auto *p = new std::vector<uint64_t>(std::move(m));
    return std::shared_ptr<const std::vector<uint64_t>>(p, [this, b](const std::vector<uint64_t> *q) { maskBytes -= b; delete q; });
  }

  // ------------------------------------------------------------ the node probe
  // The node's CG ended with z_RMP > T: continue it on a private column pool (the search is not changed), pricing exactly over
  // G_σ at 52 bits every iteration (bound_every 1, no heuristic), Farley and Lagrangian bounds, no early / gap stop, until a
  // certified prune (status pruned: ceil(LB - 1e-9) > T), z_RMP <= T (target), a converged LP or the caps. Its time is shifted
  // out of the run's clock.
  void probeNode(const Residual &res, const std::vector<PairRow> &prs, const std::vector<cg::BoundedCol> &bnd,
                 const std::vector<cg::SrRow> &cutsN, const cg::CgResult &cr, int64_t u) {
    const double tp0 = nowSec();
    ColumnPool pp(in);
    NodeSpec sp;
    sp.rhs = res.rhs;
    sp.cap = res.cap;
    sp.pairs = prs;
    sp.bounded = bnd;
    sp.ub = u;
    sp.m1 = M1;
    sp.fixedBins = res.fixedBins;
    sp.sigma = sigmaOf(u, res.fixedSlack);
    sp.exchanges = false;
    sp.graph = sigmaG;
    sp.sigma_graph = true;
    sp.cuts = cutsN;
    sp.tree_node = true;
    for (int k : cr.lpCols) sp.cols.push_back(pp.insert(pool.dense(static_cast<size_t>(k))).first);
    sp.exch = cr.lpExch;
    if (cutsN.empty()) { sp.basisCols = cr.basisCols; sp.basisRows = cr.basisRows; }
    sp.centre = cr.duals;
    sp.centre.resize(n + prs.size() + cutsN.size(), 0.0);
    cg::CgOptions co = nodeCg();
    co.node_stop = "probe";
    co.early_stop = false;
    co.gap_tol = 0;
    co.bound_every = 1;
    co.graph_heur = false;
    co.graph_bits = o.sigma_bits;
    co.itemfix = false;
    co.max_iters = o.probe_iters;
    co.time_limit = o.probe_time;
    co.log = 0;
    cg::CgResult P = cg::runColGen(in, D, co, pp, &sp);
    const double T = static_cast<double>(u - 1 - res.fixedBins);
    const char *st = P.status == "pruned" ? "prunable" : P.status == "target" ? "below" : P.status == "limit" ? "iters" : P.status == "timeout" ? "time"
                     : (P.status == "optimal" || P.status == "resolution" || P.status == "certified") ? "converged" : "other";
    tlProf.probe = P.status == "pruned" && P.lp_infeasible ? "prunable-farkas" : st;
    tlProf.probe_iters = P.iters;
    tlProf.probe_t = P.t_total;
    tlProf.probe_t_dag = P.t_pr_graph;
    tlProf.probe_z = P.z_rmp - T;
    tlProf.probe_lb = std::isfinite(P.farley) ? P.farley - T : std::numeric_limits<double>::quiet_NaN();
    tlProf.probe_nu = P.nu_bar;
    tlProf.probe_bits = P.graph_scale_bits;
    if (o.node_hook) {
      BpOptions::NodeCheck C;
      C.what = std::string("probe-") + tlProf.probe;
      C.rhs = res.rhs;
      C.cap = res.cap;
      C.rows = prs;
      C.bounded = bnd;
      C.T = u - 1 - res.fixedBins;
      C.m1 = M1;
      C.z = P.z_rmp;
      C.lb = P.farley;
      o.node_hook(C);
    }
    const double dt = nowSec() - tp0;
    {
      std::lock_guard<std::mutex> lk(statMu);
      ++R.probe_nodes;
      const std::string ss = st;
      ++(ss == "prunable" ? R.probe_prunable : ss == "below" ? R.probe_below : ss == "converged" ? R.probe_converged : ss == "iters" ? R.probe_iters_cap
         : ss == "time" ? R.probe_time_cap : R.probe_other);
      R.t_probe += dt;
    }
    // the probe's time is not counted against the tree: the run's clock and the current slice deadlines move by dt
    t0 += dt;
    probeT += dt;
    if (sliceEnd < 1e299) sliceEnd += dt;
    if (primalEnd < 1e299) primalEnd += dt;
  }

  // ------------------------------------------------------------ pricer timing at σ = 0 tree nodes (pricer_bench)
  // At the first pricer_bench_nodes σ = 0 tree nodes without bounded columns, at the node CG's final duals π (q = y = π): one call of
  // the type-split pricer, of the window pricer and of the DAG pass over G_σ (GraphPricer,
  // the /19 σ pricer; G_σ built once, its build time in the row), each timed; nuBar of all three (the split and the DAG pass are
  // exact at 52 bits and must agree to 1e-12; the window pricer is a 30-bit bound >= them). One CSV row per node.
  std::mutex benchMu;
  long benchDone = 0;
  double benchSgBuild = -1;
  void pricerBench(const Node &nd, const Residual &res, const std::vector<PairRow> &prs, const std::vector<cg::SrRow> &cutsN, const cg::CgResult &cr) {
    std::lock_guard<std::mutex> lk(benchMu);
    if (benchDone >= o.pricer_bench_nodes || cr.duals.size() < n + prs.size() + cutsN.size()) return;
    ++benchDone;
    if (!sigmaG && benchSgBuild < 0) {
      const double tb = nowSec();
      buildSigmaGraph();
      benchSgBuild = nowSec() - tb;
    }
    std::vector<double> y(cr.duals.begin(), cr.duals.begin() + static_cast<long>(n + prs.size() + cutsN.size()));
    cg::PricerOptions po;
    po.cert_bits = o.cg.cert_bits;
    po.harvest = o.cg.harvest;
    std::vector<cg::Candidate> out;
    cg::SplitPricer SP(in, po, res.cap, prs, res.rhs, cutsN, M1, o.cg.split_k, o.cg.split_nodes);
    double t0b = nowSec();
    const cg::ExactInfo Xs = SP.exact(y, y, out);
    const double ts = nowSec() - t0b;
    double tw = -1, nw = std::numeric_limits<double>::quiet_NaN();
    long long wdp = -1;
    if (cutsN.empty()) {   // the window pricer has no cut terms
      std::vector<double> yp(y.begin(), y.begin() + static_cast<long>(n + prs.size()));
      cg::NodePricer NP(in, po, res.cap, prs, {}, res.rhs, M1, o.cg.polluted);
      out.clear();
      t0b = nowSec();
      const cg::ExactInfo Xw = NP.exact(yp, yp, out, false);
      tw = nowSec() - t0b;
      nw = Xw.ok ? Xw.nuBar : nw;
      wdp = NP.stats().window_dp;
    }
    double tg = -1, ng = std::numeric_limits<double>::quiet_NaN();
    if (sigmaG) {
      cg::GraphPricer GP(in, sigmaG, po, res.cap, prs, {}, res.rhs, cutsN, 1, o.sigma_bits);
      GP.setDpBudget(o.cg.dp_budget);
      out.clear();
      t0b = nowSec();
      const cg::ExactInfo Xg = GP.exact(y, y, out);
      tg = nowSec() - t0b;
      ng = Xg.ok ? Xg.nuBar : ng;
    }
    const bool agree = !(std::isfinite(ng) && Xs.ok) || std::fabs(Xs.nuBar - ng) <= 1e-12 * std::max(1.0, std::fabs(ng));
    FILE *f = std::fopen(o.pricer_bench.c_str(), benchDone == 1 ? "w" : "a");
    if (!f) return;
    if (benchDone == 1)
      std::fprintf(f, "instance,node_id,depth,n,c,M1,K,rows,cuts,t_split_s,t_split_dp_s,t_split_enum_s,split_nodes,t_window_s,window_dp_runs,t_dag_s,"
                      "sg_arcs,t_sg_build_s,nu_split,nu_window,nu_dag,agree\n");
    std::fprintf(f, "%s,%ld,%d,%zu,%lld,%lld,%d,%zu,%zu,%.6f,%.6f,%.6f,%lld,%.6f,%lld,%.6f,%lld,%.4f,%.15g,%.15g,%.15g,%d\n", in.name.c_str(), nd.id,
                 nd.depth, n, (long long) in.c, (long long) M1, SP.lastK(), prs.size(), cutsN.size(), ts, SP.stats().t_dp, SP.stats().t_enum,
                 SP.stats().nodes, tw, wdp, tg, sigmaG ? (long long) sigmaG->arcs.size() : -1LL, benchSgBuild, Xs.nuBar, nw, ng, agree ? 1 : 0);
    std::fclose(f);
    if (!agree) {
      std::fprintf(stderr, "FATAL bp %s: pricer bench node %ld: split nuBar %.17g vs DAG pass %.17g\n", in.name.c_str(), nd.id, Xs.nuBar, ng);
      std::abort();
    }
  }

  // ------------------------------------------------------------ subset-row cut rounds priced by the type-split pricer
  // Rounds of: separation of the at most cut_per_round most violated subset-row cuts on triples of the fractional support's types
  // (complete enumeration, GraphSearch.h separateTriples), idle cuts (dual 0, slack > 1e-6 in the last LP) dropped, then column
  // generation with the cuts in decision mode (precision mode included): it stops on a certified prune
  // (52-bit type-split pricing, LB = d·π + r·γ by the budget identity with cuts), at z_RMP <= T (target: the cuts did not
  // lift the LP above T) or by the safeguard (decision_time: decisionCap() at nodes, none at the root). The cuts are valid for every
  // exact-coverage solution, i.e. for every improving solution at σ = 0 (Theorem 6). Root (stall = true): the stall rule — two
  // consecutive rounds whose LP value rises by < cut_stall_tol (a round ending at target has the value T; the root LP is T) —, no
  // round limit; nodes: at most maxRounds rounds.
  struct CutLoop {
    bool proved = false, have = false;
    std::string cert = "bound", outcome = "-";
    int rounds = 0, added = 0, active = 0;
    double lift = std::numeric_limits<double>::quiet_NaN();   // certified LB - T after the last round (residual)
    cg::CgResult cr;                                            // the last round's CG (have)
    std::shared_ptr<const std::vector<cg::SrRow>> cuts;         // the cuts of that LP (types, rhs on the full demands)
  };
  // deadline > 0 ends the loop at that time (the root's budget: a round's CG stops there, outcome "budget"); stallRounds > 0
  // replaces the stall rule by: z_RMP <= T (round outcome target) for stallRounds consecutive rounds; separation by o.cut_sizes (3 | 345);
  // every round is logged (cutsLog: cuts.csv) with the node id
  // N1: deadlineLift > 0 replaces `deadline` while the previous round lifted the certified LB (cut_loop = budget); cleanup: a cut
  // with a zero dual in two consecutive rounds leaves the LP for a pool whose violated cuts re-enter at each separation (else engine-ablation's
  // rule); complete45 > 0: the complete 4 / 5-set pass of separateRank1 with that work cap
  CutLoop splitCutLoop(const Residual &res, const std::vector<PairRow> &prs, const cg::CgResult &start,
                       const std::shared_ptr<const std::vector<cg::SrRow>> &cuts0, int64_t lbNode, bool stall, int maxRounds, double sgTime,
                       long sgIters, double deadline = 0, int stallRounds = 0, long nodeId = 0, double deadlineLift = 0, bool cleanup = false,
                       long long complete45 = 0) {
    CutLoop X;
    std::vector<int> zc;                    // N1: consecutive zero-dual rounds per cut of `types`
    std::vector<cg::SrRow> cutPool;         // N1: cuts out of the LP, re-separated each round
    bool lifted = false;                    // N1: the previous round lifted the certified LB
    double lbPrev = std::isfinite(start.farley) ? start.farley : -1e300;
    int targetRun = 0;
    std::vector<cg::SrRow> types = cuts0 ? *cuts0 : std::vector<cg::SrRow>();
    const cg::CgResult *cur = &start;
    size_t curCuts = types.size();   // the cuts of cur's LP are types[0 .. curCuts) (start: the node's own cuts)
    int st = 0;
    const int64_t u0 = ub.load();
    const double T = static_cast<double>(u0 - 1 - res.fixedBins);
    double zPrev = T;
    while ((maxRounds <= 0 || X.rounds < maxRounds) && remaining() > 0) {
      const double dl = deadlineLift > 0 && lifted ? deadlineLift : deadline;   // N1
      if (dl > 0 && nowSec() >= dl) { X.outcome = "budget"; break; }
      const double tr0 = nowSec();
      std::vector<std::pair<std::vector<int32_t>, double>> sol;
      for (const auto &l : cur->lambda) if (l.second > 1e-9) sol.emplace_back(pool.dense(static_cast<size_t>(l.first)), l.second);
      // idle cuts of cur's LP out: zero dual and slack > 1e-6
      std::vector<cg::SrRow> keep;
      std::vector<int> zcKeep;
      CutLogX lx;
      const size_t base = n + prs.size();
      zc.resize(types.size(), 0);
      for (size_t k = 0; k < types.size(); ++k) {
        if (k < curCuts && cur->duals.size() >= base + curCuts) {
          if (cleanup) {
            zc[k] = std::fabs(cur->duals[base + k]) < 1e-12 ? zc[k] + 1 : 0;
            if (zc[k] >= 2) { cutPool.push_back(types[k]); ++lx.dropped; continue; }
          } else {
            double act = 0;
            for (const auto &x : sol) act += x.second * static_cast<double>(cg::srCoef(types[k], x.first));
            const int64_t r = cg::srFloor(types[k], res.rhs);
            if (std::fabs(cur->duals[base + k]) < 1e-12 && act < static_cast<double>(r) - 1e-6) continue;
          }
        }
        keep.push_back(types[k]);
        zcKeep.push_back(zc[k]);
      }
      if (cleanup) {   // the pool's violated cuts re-enter
        std::vector<cg::SrRow> stay;
        for (auto &c : cutPool) {
          double act = 0;
          for (const auto &x : sol) act += x.second * static_cast<double>(cg::srCoef(c, x.first));
          if (act > static_cast<double>(cg::srFloor(c, res.rhs)) + 1e-6) { keep.push_back(c); zcKeep.push_back(0); ++lx.readded; }
          else stay.push_back(std::move(c));
        }
        cutPool.swap(stay);
        lx.pool = static_cast<long>(cutPool.size());
      }
      SepStats ss;
      const double sepEnd = dl > 0 ? std::min(remaining(), dl - nowSec()) : remaining();
      std::vector<cg::SrRow> existing = keep;
      if (cleanup) existing.insert(existing.end(), cutPool.begin(), cutPool.end());
      std::vector<SepCut> sep = separateRank1(sol, res.rhs, o.cut_per_round, existing, cg::steadyNow() + std::max(0.01, sepEnd), o.cut_sizes, 1e-6, &ss,
                                              12, complete45);
      lx.capped = ss.capped45 ? 1 : 0;
      lx.work = ss.work45;
      lx.budget = dl == deadlineLift && deadlineLift > 0 ? o.cut_root_budget_lift : o.cut_root_budget;
      if (ss.capped45) { std::lock_guard<std::mutex> lk(statMu); ++sepCapped; }
      int bySize[3] = {0, 0, 0};
      for (const auto &c : sep) ++bySize[std::min<size_t>(2, c.cut.S.size() - 3)];
      {
        std::lock_guard<std::mutex> lk(statMu);
        for (int k = 0; k < 3; ++k) (nodeId == 0 ? R.cut_root_sep : R.cut_node_sep)[k] += bySize[k];
        R.t_cut_sep += ss.t;
      }
      if (sep.empty() && lx.readded == 0) {
        X.outcome = "no-violation";
        cutsLog(nodeId, X.rounds + 1, bySize, static_cast<long>(keep.size()), NAN, NAN, ss.t, nowSec() - tr0, "no-violation", lx);
        break;
      }
      for (const auto &c : sep) { keep.push_back(c.cut); zcKeep.push_back(0); }
      types = std::move(keep);
      zc = std::move(zcKeep);
      auto tp = std::make_shared<const std::vector<cg::SrRow>>(types);
      NodeSpec sp;
      sp.rhs = res.rhs;
      sp.cap = res.cap;
      sp.pairs = prs;
      sp.ub = ub.load();
      sp.m1 = M1;
      sp.fixedBins = res.fixedBins;
      sp.sigma = sigmaOf(sp.ub, res.fixedSlack);
      sp.exchanges = false;
      sp.split = true;
      sp.tree_node = true;   // decision mode
      sp.cuts = residualCuts(tp, res.rhs);
      sp.cols = cur->lpCols;
      sp.centre.assign(cur->duals.begin(), cur->duals.begin() + static_cast<long>(std::min(cur->duals.size(), base)));
      sp.centre.resize(base + sp.cuts.size(), 0.0);
      cg::CgOptions co = nodeCg();
      co.node_stop = "decision";
      co.target_below = "off";   // the strict-below rule and the minimum pricing act at tree nodes, not in cut rounds
      co.target_min_price = 0;
      co.decision_time = sgTime;
      co.decision_iters = sgIters;
      if (dl > 0) co.time_limit = std::max(0.01, std::min(co.time_limit, dl - nowSec()));
      cg::CgResult nx = cg::runColGen(in, D, co, pool, &sp);
      {
        std::lock_guard<std::mutex> lk(statMu);
        R.cg_iters_total += nx.iters;
        R.tree_iters += nx.iters;
        R.cols_total += nx.cols_added;
        addSplitStats(nx);
        addPricingStats(nx);
      }
      ++X.rounds;
      X.added += static_cast<int>(sep.size());
      decCheck(nx, T);
      if (nodeId == 0 && std::isfinite(nx.farley)) { std::lock_guard<std::mutex> lk(statMu); cutRootLbMax = std::max(cutRootLbMax, nx.farley); }
      if (nodeId == 0 && !nx.lambda.empty()) {
        const bool conv = nx.status == "target" || nx.status == "resolution" || nx.status == "optimal";
        const double zr = conv ? nx.z_rmp : nx.farley;
        if (std::isfinite(zr)) { std::lock_guard<std::mutex> lk(statMu); cutRootZ.push_back(zr + static_cast<double>(res.fixedBins)); }
      }
      const bool budgetOut = nx.status == "timeout" && dl > 0 && nowSec() >= dl - 1e-3 && remaining() > 0;
      cutsLog(nodeId, X.rounds, bySize, static_cast<long>(types.size()), nx.z_rmp, std::isfinite(nx.farley) ? nx.farley - T : NAN, ss.t, nowSec() - tr0,
              budgetOut ? "budget" : nx.status, lx);
      if (std::isfinite(nx.farley)) { lifted = nx.farley > lbPrev + 1e-9; lbPrev = std::max(lbPrev, nx.farley); } else lifted = false;   // N1
      if (nx.status == "timeout") { X.outcome = budgetOut ? "budget" : "timeout"; break; }
      if (std::isfinite(nx.farley)) X.lift = nx.farley - T;
      const int64_t u = ub.load();
      if (nx.lp_infeasible || (u > 0 && std::max(lbNode, nx.lb) >= u)) {
        X.proved = true;
        X.cert = nx.lp_infeasible ? "farkas" : "bound";
        X.outcome = "proof";
        X.cr = std::move(nx);
        X.have = true;
        X.cuts = tp;
        X.active = static_cast<int>(types.size());
        break;
      }
      if (nx.lambda.empty()) { X.outcome = "no-lp"; break; }
      X.cr = std::move(nx);
      X.have = true;
      X.cuts = tp;
      X.active = static_cast<int>(types.size());
      cur = &X.cr;
      curCuts = types.size();
      X.outcome = cur->status;
      const double zEnd = cur->status == "target" ? T : cur->z_rmp;
      if (stall && stallRounds > 0) {   // z_RMP <= T for stallRounds consecutive rounds
        targetRun = cur->status == "target" ? targetRun + 1 : 0;
        if (targetRun >= stallRounds) { X.outcome = "stall"; break; }
      } else if (stall) {
        st = zEnd - zPrev < o.cut_stall_tol ? st + 1 : 0;
        if (st >= 2) { X.outcome = "stall"; break; }
      }
      zPrev = zEnd;
      bool integral = true;
      for (const auto &l : cur->lambda) integral &= std::fabs(l.second - std::round(l.second)) <= kFrac;
      if (integral) { X.outcome = "integral"; break; }
    }
    return X;
  }

  // ------------------------------------------------------------ process one tree node
  // returns the children (first = plunge)
  std::vector<Node> process(Node nd, const cg::CgResult *pre) {
    // the node's wall time (diagnostics)
    struct NodeClock {
      Solver &S;
      double t0;
      ~NodeClock() { std::lock_guard<std::mutex> lk(S.statMu); S.R.diag_node_t_total += nowSec() - t0; }
    } nodeClock{*this, nowSec()};
    tlProf = NodeProf();
    tlProf.t0 = nodeClock.t0;
    tlProf.cuts = nd.cuts ? static_cast<int>(nd.cuts->size()) : 0;
    std::vector<Node> kids;
    { std::lock_guard<std::mutex> lk(statMu); ++R.nodes; R.max_depth = std::max<long>(R.max_depth, nd.depth); if (nd.fsize > 0) ++R.polluted_nodes; }
    int64_t u = ub.load();
    if (u > 0 && nd.lb >= u) { if (nd.lbWrong) ++closuresWrong; nodeRow(nd, nullptr, nd.lb, "pruned"); std::lock_guard<std::mutex> lk(statMu); ++R.pruned_nodes; ++R.cert_bound; return kids; }
    Residual res = residual(nd.fixed, capDense(nd));
    if (!res.feasible) { nodeRow(nd, nullptr, nd.lb, "infeasible"); std::lock_guard<std::mutex> lk(statMu); ++R.pruned_nodes; ++R.cert_integer; return kids; }
    if (res.remaining == 0) {
      tryIncumbent(expand(nd.fixed), "fixed");
      nodeRow(nd, nullptr, nd.lb, "integral");
      std::lock_guard<std::mutex> lk(statMu);
      ++R.integral_nodes;
      ++R.cert_packing;
      return kids;
    }
    if (M1 > 0 && u > 0 && sigmaOf(u, res.fixedSlack) < 0) {   // Theorem 6: the fixed slack exceeds the budget
      nodeRow(nd, nullptr, nd.lb, "pruned");
      std::lock_guard<std::mutex> lk(statMu);
      ++R.pruned_nodes;
      ++R.cert_integer;
      return kids;
    }
    // (xred = root+nodes): X0, X3, X4 at a σ = 0 node; X0 prunes (an item without a completion: no perfect packing in the node's
    // space), X4 / X3-bins become fixed columns of the node (and of its subtree)
    if (o.xred == "root+nodes" && M1 > 0 && u > 0 && o.cg.slack_mode == "full" && sigmaOf(u, res.fixedSlack) == 0) {
      const int xr = nodeXred(nd, res, u);
      if (xr == 2) { nodeRow(nd, nullptr, nd.lb, "xred"); std::lock_guard<std::mutex> lk(statMu); ++R.pruned_nodes; return kids; }
      if (xr == 1) {
        res = residual(nd.fixed, capDense(nd));
        if (!res.feasible) { nodeRow(nd, nullptr, nd.lb, "infeasible"); std::lock_guard<std::mutex> lk(statMu); ++R.pruned_nodes; ++R.cert_integer; return kids; }
        if (res.remaining == 0) {
          tryIncumbent(expand(nd.fixed), "xred-node");
          nodeRow(nd, nullptr, nd.lb, "integral");
          std::lock_guard<std::mutex> lk(statMu);
          ++R.integral_nodes;
          ++R.cert_packing;
          return kids;
        }
        if (sigmaOf(u, res.fixedSlack) < 0) { nodeRow(nd, nullptr, nd.lb, "pruned"); std::lock_guard<std::mutex> lk(statMu); ++R.pruned_nodes; ++R.cert_integer; return kids; }
      }
    }
    // residual pair rows and column bounds
    std::vector<PairRow> prs = nodePairs(nd);
    for (const auto &p : prs)
      if (p.sense == 'L' && p.rhs < -kFrac) { nodeRow(nd, nullptr, nd.lb, "infeasible"); std::lock_guard<std::mutex> lk(statMu); ++R.pruned_nodes; ++R.cert_integer; return kids; }
    std::vector<cg::BoundedCol> bnd;
    for (const auto &b : nd.bounds) {
      const double r = b.second - fixedCopies(nd, b.first);
      if (r < -kFrac) { nodeRow(nd, nullptr, nd.lb, "infeasible"); std::lock_guard<std::mutex> lk(statMu); ++R.pruned_nodes; ++R.cert_integer; return kids; }
      bnd.push_back({pool.dense(static_cast<size_t>(b.first)), std::max(0.0, r)});
    }
    // the node prices over its kept graph (the plunged child's reduced graph, else the root's)
    const std::shared_ptr<const cg::KeptGraph> tg = treeGraph();
    const bool onG = (gSpace() || o.zg != "off") && (nd.g || tg);
    const std::shared_ptr<const cg::KeptGraph> gN = onG ? (nd.g ? nd.g : tg) : nullptr;
    std::vector<cg::SrRow> cutsN = residualCuts(nd.cuts, res.rhs);
    // σ pricing at σ = 0 nodes (node_pricer = sigma): one 52-bit DAG pass over G_σ restricted to the node's mask
    // node_pricer = auto, the DAG pass when its predicted cost is below one window pricing call's
    const bool s0N = sigmaG && !onG && u > 0 && sigmaOf(u, res.fixedSlack) == 0;
    const bool autoN = o.node_pricer == "auto" && s0N;
    int64_t autoArcs = 0;
    if (autoN) autoArcs = sigmaPassArcs(nd.smask.get());
    const bool sigmaN = s0N && (o.node_pricer == "sigma" || (autoN && predictSigma(autoArcs, &tlProf)));
    const std::shared_ptr<const cg::KeptGraph> gS = sigmaN ? sigmaNodeGraph(nd) : nullptr;
    struct SgGuard { ~SgGuard() { tlSigmaG.reset(); tlSgAuto = SigmaAuto(); } } sgGuard;
    if (!autoN) tlSigmaG = gS;
    if (autoN) {
      tlSgAuto.on = true;
      tlSgAuto.mask = nd.smask;
      tlSgAuto.arcs = autoArcs;
      tlSgAuto.graph = gS;
    }
    // node_pricer = split, the type-split pricer at every σ = 0 node of the full-pattern tree (no G_σ, no masks; nodes with
    // bounded columns keep the window pricer)
    const bool splitN = o.node_pricer == "split" && !onG && u > 0 && M1 > 0 && o.cg.slack_mode == "full" && sigmaOf(u, res.fixedSlack) == 0;
    tlProf.pricer = splitN ? (bnd.empty() ? "split" : "window") : sigmaN ? "sigma" : s0N ? "window" : "-";
    // cut rows are priced only on a kept graph or by the type-split pricer; elsewhere (bounded columns) the node drops them
    // (fewer rows: a relaxation, valid), its children keep them
    if (!onG && !(splitN && bnd.empty())) cutsN.clear();
    tlProf.cuts = static_cast<int>(cutsN.size());
    const bool decN = o.cg.node_stop == "decision" && nd.lb >= u - 1;   // T = ceil(LB_node)
    if (sigmaN || autoN) {
      std::lock_guard<std::mutex> lk(statMu);
      if (sigmaN) ++R.sg_nodes;
      if (autoN) ++(sigmaN ? R.auto_sigma_nodes : R.auto_window_nodes);
    }
    if (autoN && o.log >= 2)
      std::fprintf(stderr, "bp node %ld: pricer %s (DAG %.4g s over %lld arcs vs window %.4g s, r %.3g)\n", nd.id, sigmaN ? "sigma" : "window", tlProf.pred_sigma,
                   (long long) autoArcs, tlProf.pred_window, tlProf.r_win);
    std::shared_ptr<const cg::KeptGraph> gChild;   // the node's reduced graph for its plunged child
    cg::CgResult crLocal;
    const cg::CgResult *cr = pre;
    if (!cr) {
      NodeSpec sp;
      sp.rhs = res.rhs;
      sp.cap = res.cap;
      sp.pairs = prs;
      sp.bounded = bnd;
      sp.ub = u;
      sp.m1 = M1;
      sp.fixedBins = res.fixedBins;
      sp.sigma = sigmaOf(u, res.fixedSlack);
      sp.exchanges = o.exch_tree != "root" && prs.empty() && bnd.empty();
      if (onG) { sp.graph = gN; sp.exchanges = false; }
      if (sigmaN) { sp.graph = gS; sp.sigma_graph = true; sp.exchanges = false; }
      sp.split = splitN;
      sp.cuts = cutsN;
      sp.tree_node = !pre;   // node_stop applies to this CG
      if (nd.warm) {
        sp.cols = nd.warm->cols;
        sp.exch = nd.warm->exch;
        sp.basisCols = nd.warm->bc;
        sp.basisRows = nd.warm->br;
        sp.centre = nd.warm->duals;
        sp.centre.resize(n + prs.size(), 0.0);
      } else if (nd.warmc) {
        const double tr = nowSec();
        rebuild(nd, *nd.warmc, res, prs, bnd, sp);
        tlProf.rebuild = nowSec() - tr;
        std::lock_guard<std::mutex> lk(statMu);
        ++R.rebuilt_nodes;
      }
      if (!cutsN.empty()) {   // cut rows: no basis warm start; the centre over [items | pairs | cuts]
        sp.basisCols.clear();
        sp.basisRows.clear();
        sp.centre.resize(n + prs.size() + cutsN.size(), 0.0);
      }
      // (centre_fix): the centre by row identity from the parent's final duals and rows; the resizes above put the parent's
      // first cut dual into the slot of the new branching row and shifted the cut duals by one when the parent had cut rows
      if (o.cg.centre_fix && nd.warm) sp.centre = childCentre(n, nd.warm->duals, nd.warm->rows, nd.warm->cuts, prs, cutsN);
      else if (o.cg.centre_fix && nd.warmc)
        sp.centre = childCentre(n, std::vector<double>(nd.warmc->duals.begin(), nd.warmc->duals.end()), nd.warmc->rows, nd.warmc->cuts, prs, cutsN);
      const double tc = nowSec();
      cg::CgOptions co = nodeCg();
      if (sigmaN) co.graph_bits = o.sigma_bits;
      // the decision stop at nodes with T = ceil(LB_node) (else the target stop); the 52-bit certification pass over G_σ
      // when the node is window-priced; the safeguard's time cap is 10 x the median CG time of the tree nodes so far
      if (o.cg.node_stop == "decision") co.node_stop = decN ? "decision" : "target";
      if (decN) {
        co.graph_bits = o.sigma_bits;
        co.decision_time = decisionCap();
        co.decision_iters = decisionIters();
        if (!sigmaN && sigmaG && sigmaOf(u, res.fixedSlack) == 0) sp.cert_graph = sigmaG;
      }
      crLocal = cg::runColGen(in, D, co, pool, &sp);
      {
        std::lock_guard<std::mutex> lk(statMu);
        nodeCgTimes.push_back(crLocal.t_total);
        nodeCgIters.push_back(crLocal.iters);
        if (splitN) { ++(bnd.empty() ? R.split_tree_nodes : R.split_fallback); addSplitStats(crLocal); }
        if (s0N && !sigmaN && o.cg.slack_mode == "full") { R.win_dp_runs += crLocal.window_dp; R.win_calls += crLocal.exact_calls; }   // r
        if (crLocal.below_T) { ++R.below_T_nodes; R.below_T_iters += crLocal.below_T_iters; }
        if (crLocal.tmp_deferred) {
          ++R.tmp_nodes;
          if (crLocal.tmp_cols > 0 || crLocal.status != "target") ++R.tmp_changed;
        }
        if (decN) {
          ++R.dec_nodes;
          const std::string &st = crLocal.status;
          ++(st == "pruned" ? R.dec_pruned : st == "target" ? R.dec_target : st == "safeguard" ? R.dec_safeguard : st == "resolution" ? R.dec_resolution : R.dec_other);
          const std::string &why = crLocal.safeguard_why;
          if (st == "safeguard") ++(why == "tight" ? R.dec_sg_tight : why == "time" ? R.dec_sg_time : why == "iters" ? R.dec_sg_iters : R.dec_sg_stall);
          if (crLocal.prec) {
            ++R.prec_nodes;
            ++(st == "pruned" ? R.prec_pruned : st == "target" ? R.prec_target : st == "safeguard" ? R.prec_safeguard : st == "resolution" ? R.prec_resolution : R.prec_other);
            R.prec_iters += crLocal.prec_iters;
            R.prec_lp += crLocal.prec_lp;
          }
        }
        R.cert52_calls += crLocal.cert52_calls;
        R.cert52_cols += crLocal.cert52_cols;
        R.t_cert52 += crLocal.t_cert52;
      }
      if (decN) decCheck(crLocal, static_cast<double>(u - 1 - res.fixedBins));
      if (decN && o.node_hook) {
        BpOptions::NodeCheck C;
        C.what = "decision-" + crLocal.status;
        C.rhs = res.rhs;
        C.cap = res.cap;
        C.rows = prs;
        C.bounded = bnd;
        C.T = u - 1 - res.fixedBins;
        C.m1 = M1;
        C.z = crLocal.z_rmp;
        C.lb = crLocal.farley;
        o.node_hook(C);
      }
      cr = &crLocal;
      std::lock_guard<std::mutex> lk(statMu);
      R.t_tree_cg += nowSec() - tc;
      R.cg_iters_total += cr->iters;
      R.tree_iters += cr->iters;
      R.pair_capped += cr->pair_capped;
      R.cols_total += cr->cols_added;
      R.fknap_calls += cr->fknap_calls;
      R.fknap_max_node = std::max(R.fknap_max_node, cr->fknap_calls);
      R.exact_calls_total += cr->exact_calls;
      R.items_fixed += cr->itemfix_fixed;
      R.cols_fixed += cr->rcfix_marked;
      if (cr->warm == 1) ++R.warm_starts; else ++R.cold_starts;
      if (cr->status == "target") ++R.target_stops;
      addPricingStats(*cr);
      R.diag_node_t_pricing += cr->t_pricing;
      R.diag_node_t_lp += cr->t_lp;
      if (u > 0 && cr->status != "timeout") R.diag_last_gap = cr->z_rmp - static_cast<double>(u - 1 - res.fixedBins);
    }
    if (cr->status == "timeout" && sliced() && remaining() > 0.01) {   // preempted by the slice: back to the queue,
      Node again = nd;                                                  // resumed from its RMP columns
      auto w = std::make_shared<Warm>();
      w->cols = cr->lpCols;
      w->exch = cr->lpExch;
      w->duals = cr->duals;
      w->rows = cr->lpRows;
      w->cuts = cr->lpCuts;
      again.warm = w;
      again.warmc.reset();
      nodeRow(nd, cr, nd.lb, "preempted");
      {
        std::lock_guard<std::mutex> lk(statMu);
        ++R.zg_preempted;
        --R.nodes;
      }
      std::lock_guard<std::mutex> lk(qMu);
      heap.push_back(std::move(again));
      std::push_heap(heap.begin(), heap.end(), NodeCmp());
      return kids;
    }
    if (cr->status == "timeout") {
      nodeRow(nd, cr, nd.lb, "limit");
      std::lock_guard<std::mutex> lk(qMu);
      stopAll = true;
      if (stopWhy.empty()) stopWhy = "timeout";
      activeLbPush(nd.lb);
      return kids;
    }
    if (cr->status.rfind("lp-", 0) == 0 || cr->status == "error") {
      std::fprintf(stderr, "FATAL bp %s: node %ld CG status %s\n", in.name.c_str(), nd.id, cr->status.c_str());
      std::abort();
    }
    const int64_t lb = std::max(nd.lb, cr->lb);
    u = ub.load();
    if (u > 0 && lb >= u) {
      nodeRow(nd, cr, lb, "pruned");
      std::lock_guard<std::mutex> lk(statMu);
      ++R.pruned_nodes;
      ++R.cert_bound;
      if (cr->lb >= u && cr->lb_capped) ++R.closures_capped;   // the certified bound came from a capped split call
      if ((cr->lb >= u && cr->lb_wrongsign) || (cr->lb < u && nd.lbWrong)) ++closuresWrong;
      if (cr->lb >= u && cr->lb_fallback) ++R.closures_fallback;   // from the exact pass after a capped call
      return kids;
    }
    // the converged node LP keeps slack / artificial columns (cost 10 UB): the node master has no solution only with a
    // verified Farkas certificate (bug: an infeasible branching-row system was branched on to depth
    // 292 until lambda was integral with nothing to branch on). test_bp 2 checks this verdict against the explicit LP.
    if (cr->lp_infeasible) {
      nodeRow(nd, cr, lb, "infeasible");
      std::lock_guard<std::mutex> lk(statMu);
      ++R.pruned_nodes;
      ++R.lp_infeasible_nodes;
      ++R.cert_farkas;
      return kids;
    }
    // no solution to branch on (an unsolved LP status) is no proof: the node stays open (unresolved)
    if (cr->lambda.empty()) { unresolved(nd, cr, lb, "no-lp"); return kids; }
    if (cr->art_left) { std::lock_guard<std::mutex> lk(statMu); ++R.art_left_nodes; }
    // integral -> incumbent; the node is closed when the packing meets the node's certified bound
    bool integral = true;
    for (const auto &l : cr->lambda) integral &= std::fabs(l.second - std::round(l.second)) <= kFrac;
    if (integral) {
      if (!cr->art_left) {
        Bins s = expand(nd.fixed);
        for (const auto &l : cr->lambda)
          for (long t = 0; t < std::lround(l.second); ++t) s.push_back(pool.dense(static_cast<size_t>(l.first)));
        tryIncumbent(s, "integral");
      }
      u = ub.load();
      if (!cr->art_left && u > 0 && lb >= u) {
        nodeRow(nd, cr, lb, "integral");
        std::lock_guard<std::mutex> lk(statMu);
        ++R.integral_nodes;
        ++R.cert_packing;
        return kids;
      }
      // a target-stopped RMP solution that is integral improved the incumbent (z_RMP <= T); the node is not decided
      // (its LP did not converge): back to the queue with its RMP and the new, lower target
      if (cr->status == "target" && !cr->art_left && u > 0 && cr->ub > 0 && u < cr->ub) {
        Node again = nd;
        again.lb = lb;
        auto w = std::make_shared<Warm>();
        w->cols = cr->lpCols;
        w->exch = cr->lpExch;
        w->bc = cr->basisCols;
        w->br = cr->basisRows;
        w->duals = cr->duals;
        w->rows = cr->lpRows;
        w->cuts = cr->lpCuts;
        again.warm = w;
        again.warmc.reset();
        nodeRow(nd, cr, lb, "requeued");
        {
          std::lock_guard<std::mutex> lk(statMu);
          ++R.target_requeued;
          --R.nodes;
        }
        std::lock_guard<std::mutex> lk(qMu);
        heap.push_back(std::move(again));
        std::push_heap(heap.begin(), heap.end(), NodeCmp());
        return kids;
      }
      unresolved(nd, cr, lb, cr->art_left ? "artificials" : "integral-gap");   // nothing to branch on, no certificate
      return kids;
    }
    if (!pre && !o.pricer_bench.empty() && splitN && bnd.empty()) pricerBench(nd, res, prs, cutsN, *cr);
    // (split_cuts = tree): at a σ = 0 decision node whose CG ended at target (z_RMP <= T), up to cut_rounds_node rounds of
    // subset-row cuts before branching; a certified bound with cuts above T prunes the node, else its children inherit the cuts
    std::shared_ptr<const std::vector<cg::SrRow>> cutsKids = nd.cuts;
    const bool cgTarget = cr->status == "target";   // the node's own CG ended at target (before its cut rounds)
    cg::CgResult crCut;
    if (!pre && (o.split_cuts == "tree" || o.split_cuts == "nodes") && splitN && bnd.empty() && decN && cr->status == "target" && o.cut_rounds_node > 0 &&
        cutNodesOn) {   // cut_nodes = root-lift
      const double tc0 = nowSec();
      CutLoop X = splitCutLoop(res, prs, *cr, nd.cuts, lb, false, o.cut_rounds_node, decisionCap(), decisionIters(), 0, 0, nd.id);
      tlProf.cut_rounds = X.rounds;
      tlProf.cut_added = X.added;
      tlProf.cut_active = X.have ? X.active : tlProf.cuts;
      tlProf.cut_outcome = X.outcome;
      if (std::isfinite(X.lift)) { char b[32]; std::snprintf(b, sizeof b, "%.6g", X.lift); tlProf.cut_lift = b; }
      {
        std::lock_guard<std::mutex> lk(statMu);
        ++R.cut_node_calls;
        R.cut_node_rounds += X.rounds;
        R.cut_node_added += X.added;
        R.t_cut_node += nowSec() - tc0;
        R.cut_max_active = std::max<long>(R.cut_max_active, X.active);
        if (X.rounds > 0) ++R.cut_node_outcomes[X.outcome];
      }
      if (X.proved) {
        if (o.node_hook) {
          BpOptions::NodeCheck C;
          C.what = "cut-pruned";
          C.rhs = res.rhs;
          C.cap = res.cap;
          C.rows = prs;
          C.bounded = bnd;
          C.T = u - 1 - res.fixedBins;
          C.m1 = M1;
          C.z = X.cr.z_rmp;
          C.lb = X.cr.farley;
          o.node_hook(C);
        }
        nodeRow(nd, &X.cr, std::max(lb, X.cr.lb), "cut_closed");
        std::lock_guard<std::mutex> lk(statMu);
        ++R.cut_node_prunes;
        if (X.cr.lb_capped) ++R.closures_capped;
        if (X.cr.lb_fallback) ++R.closures_fallback;
        if (X.cr.lb_wrongsign) ++closuresWrong;
        ++R.pruned_nodes;
        ++(X.cert == "farkas" ? R.cert_farkas : R.cert_bound);
        return kids;
      }
      if (X.have) {
        crCut = std::move(X.cr);
        cr = &crCut;
        cutsKids = X.cuts;
        bool integral2 = true;
        for (const auto &l : cr->lambda) integral2 &= std::fabs(l.second - std::round(l.second)) <= kFrac;
        if (integral2) {   // a packing (z_RMP <= T: improving) or nothing to branch on
          if (!cr->art_left) {
            Bins s2 = expand(nd.fixed);
            for (const auto &l : cr->lambda)
              for (long t = 0; t < std::lround(l.second); ++t) s2.push_back(pool.dense(static_cast<size_t>(l.first)));
            tryIncumbent(s2, "integral-cuts");
          }
          u = ub.load();
          if (!cr->art_left && u > 0 && std::max(lb, cr->lb) >= u) {
            nodeRow(nd, cr, lb, "integral");
            std::lock_guard<std::mutex> lk(statMu);
            ++R.integral_nodes;
            ++R.cert_packing;
            return kids;
          }
          unresolved(nd, cr, lb, cr->art_left ? "artificials" : "integral-gap");
          return kids;
        }
      }
    }
    // primal side (the root's is done by the caller)
    NodeTimes T;
    if (pre) { T.cover = rootTc; T.dives = rootTd; }
    Bins guide = pre ? rootGuide : Bins{};
    if (!pre) {
      Node view = nd;
      view.lb = lb;
      bool run = false;
      {
        std::lock_guard<std::mutex> lk(statMu);
        run = static_cast<double>(R.primal_iters) <= o.primal_share * static_cast<double>(R.tree_iters);
        if (!run) ++R.primal_skipped;
      }
      tlProf.primal = run ? 1 : 0;
      // dive_nodes_sigma0 = off: no dives at σ = 0 tree nodes (the cover heuristic stays)
      const bool s0dive = M1 > 0 && u > 0 && sigmaOf(u, res.fixedSlack) == 0;
      bool noDive = !o.dive_nodes_sigma0 && s0dive;
      if (noDive) { std::lock_guard<std::mutex> lk(statMu); ++R.dive_sigma0_skipped; }
      // the dive share at σ = 0 tree nodes (deterministic work: the primal side's CG iterations + 20 per cover call since
      // the tree started, against the tree's CG iterations since then)
      if (!noDive && s0dive && run && o.dive_share_sigma0 < 1e8) {
        std::lock_guard<std::mutex> lk(statMu);
        noDive = static_cast<double>(R.primal_iters - primalIters0) > o.dive_share_sigma0 * static_cast<double>(R.tree_iters - treeIters0);
        if (noDive) ++R.dive_share_skipped;
      }
      if (run) primal(view, res, *cr, noDive ? 0 : o.dive_nodes, false, &guide, &T.cover, &T.dives, o.cover_tree);
      u = ub.load();
      if (u > 0 && lb >= u) { nodeRow(nd, cr, lb, "pruned", T); std::lock_guard<std::mutex> lk(statMu); ++R.pruned_nodes; ++R.cert_bound; return kids; }
    }
    // enumeration finish or graph finish
    {
      EnumRes E = onG ? gNode(nd, res, prs, cutsN, *cr, gN, pre != nullptr, gChild)
                      : o.finish == "graph" ? graphNode(nd, res, prs, *cr, pre != nullptr) : enumFinish(nd, res, prs, bnd, *cr);
      T.enumK = E.tK;
      T.enumIp = E.tIp;
      if (!pre) {
        std::lock_guard<std::mutex> lk(statMu);
        R.diag_node_t_fix += E.tK + E.tIp;
        R.diag_node_t_dives += T.cover + T.dives;
      }
      T.enumSize = E.size;
      T.enumVerdict = E.verdict;
      T.sizes = E.sizes;
      if (pre) {
        R.gf_node_root_sizes = E.sizes;
        R.enum_root_verdict = E.verdict;
        R.enum_root_beta = E.beta;
        R.enum_root_size = E.size;
        R.enum_root_t_kernel = E.tK;
        R.enum_root_t_ip = E.tIp;
      }
      u = ub.load();
      if (E.closed && mipClosureOff(certOfVerdict(E.verdict))) E.closed = false;   // a HiGHS verdict is no closure
      const char *ec = E.closed ? certOfVerdict(E.verdict) : "bound";
      if (E.closed && std::string(ec) == "none") {   // a closure without a certificate is a bug
        std::fprintf(stderr, "FATAL bp %s: node %ld closed by verdict %s without a certificate\n", in.name.c_str(), nd.id, E.verdict.c_str());
        std::abort();
      }
      if (E.closed || (u > 0 && lb >= u)) {
        nodeRow(nd, cr, lb, E.closed ? "enum_closed" : "pruned", T);
        std::lock_guard<std::mutex> lk(statMu);
        if (E.closed) ++(o.finish == "graph" ? R.gf_closed : R.enum_closed); else ++R.pruned_nodes;
        if (!E.closed) ++R.cert_bound;
        else if (!std::strcmp(ec, "integer")) ++R.cert_integer;
        else if (!std::strcmp(ec, "gcheck")) ++R.cert_gcheck;
        else if (!std::strcmp(ec, "mip")) { ++R.cert_mip; if (!pre) mipDump(res.rhs, ub.load() - 1 - res.fixedBins, "node-" + std::to_string(nd.id), E.verdict); }
        else ++R.cert_bound;
        if (pre && E.closed) { R.root_closed = true; R.root_closed_by = E.verdict == "cuts" ? "cuts" : "graph-node"; R.root_cert = ec; }
        return kids;
      }
    }
    // (cuts = tree): subset-row rounds on G at sigma = 0 nodes with T = ceil(LB) (lb = UB - 1); the cuts stay with
    // the node's subtree (valid in exact-coverage subtrees)
    cg::CgResult crCuts;
    if (onG && o.cuts == "tree" && !pre && o.cut_node_rounds > 0 && sigmaOf(u, res.fixedSlack) == 0 && lb == ub.load() - 1) {
      const double t0 = nowSec();
      std::vector<cg::SrRow> types = nd.cuts ? *nd.cuts : std::vector<cg::SrRow>();
      const cg::CgResult *cur = cr;
      int rounds = 0, stall = 0;
      bool closedByCuts = false;
      {
        std::lock_guard<std::mutex> lk(statMu);
        ++R.gc_node_calls;
      }
      while (rounds < o.cut_node_rounds && nowSec() - t0 < o.cut_node_time && remaining() > 0) {
        std::vector<std::pair<std::vector<int32_t>, double>> sol;
        for (const auto &l : cur->lambda) if (l.second > 1e-9) sol.emplace_back(pool.dense(static_cast<size_t>(l.first)), l.second);
        std::vector<SepCut> sep = separateTriples(sol, res.rhs, o.cut_per_round, types, cg::steadyNow() + std::max(0.01, o.cut_node_time - (nowSec() - t0)));
        if (sep.empty()) break;
        for (const auto &c : sep) types.push_back(c.cut);
        auto tp = std::make_shared<const std::vector<cg::SrRow>>(types);
        NodeSpec sp2;
        sp2.rhs = res.rhs;
        sp2.cap = res.cap;
        sp2.pairs = prs;
        sp2.bounded = bnd;
        sp2.ub = ub.load();
        sp2.m1 = M1;
        sp2.fixedBins = res.fixedBins;
        sp2.sigma = sigmaOf(sp2.ub, res.fixedSlack);
        sp2.graph = gChild ? gChild : gN;
        sp2.exchanges = false;
        sp2.cuts = residualCuts(tp, res.rhs);
        sp2.cols = cur->lpCols;
        sp2.centre = cur->duals;
        sp2.centre.resize(n + prs.size() + sp2.cuts.size(), 0.0);
        cg::CgOptions co = nodeCg();
        co.time_limit = std::max(0.01, std::min(remaining(), o.cut_node_time - (nowSec() - t0) + 1.0));
        cg::CgResult nx = cg::runColGen(in, D, co, pool, &sp2);
        {
          std::lock_guard<std::mutex> lk(statMu);
          R.cg_iters_total += nx.iters;
          R.tree_iters += nx.iters;
          R.cols_total += nx.cols_added;
          ++R.gc_node_rounds;
          R.gc_added += static_cast<long>(sep.size());
          addPricingStats(nx);
        }
        if (nx.status == "timeout" || nx.lambda.empty()) break;
        ++rounds;
        const double zPrev = cur->z_rmp;
        crCuts = std::move(nx);
        cur = &crCuts;
        cutsKids = tp;
        if (crCuts.lp_infeasible || (ub.load() > 0 && std::max(lb, crCuts.lb) >= ub.load())) { closedByCuts = true; break; }
        stall = crCuts.z_rmp - zPrev < o.cut_stall_tol ? stall + 1 : 0;
        if (stall >= 2) break;
      }
      {
        std::lock_guard<std::mutex> lk(statMu);
        R.t_gc_nodes += nowSec() - t0;
        R.diag_node_t_cuts += nowSec() - t0;
        R.gc_node_proofs += closedByCuts;
      }
      if (closedByCuts) {
        nodeRow(nd, &crCuts, lb, "cut_closed", T);
        std::lock_guard<std::mutex> lk(statMu);
        ++R.pruned_nodes;
        ++(crCuts.lp_infeasible ? R.cert_farkas : R.cert_bound);
        return kids;
      }
      if (rounds > 0) {
        cr = &crCuts;
        bool integral2 = true;
        for (const auto &l : cr->lambda) integral2 &= std::fabs(l.second - std::round(l.second)) <= kFrac;
        if (integral2) {   // closed when the packing meets the node's certified bound
          if (!cr->art_left) {
            Bins s2 = expand(nd.fixed);
            for (const auto &l : cr->lambda)
              for (long t = 0; t < std::lround(l.second); ++t) s2.push_back(pool.dense(static_cast<size_t>(l.first)));
            tryIncumbent(s2, "integral-cuts");
          }
          if (!cr->art_left && ub.load() > 0 && std::max(lb, cr->lb) >= ub.load()) {
            nodeRow(nd, cr, lb, "integral", T);
            std::lock_guard<std::mutex> lk(statMu);
            ++R.integral_nodes;
            ++R.cert_packing;
            return kids;
          }
          unresolved(nd, cr, lb, cr->art_left ? "artificials" : "integral-gap");   // nothing to branch on, no certificate
          return kids;
        }
      }
    }
    if (o.node_limit > 0 && R.nodes >= o.node_limit) {
      std::lock_guard<std::mutex> lk(qMu);
      stopAll = true;
      if (stopWhy.empty()) stopWhy = "nodelimit";
      activeLbPush(lb);
      return kids;
    }
    // node-local reduced-cost arc fixing on G_σ for the children (with the Farley-scaled duals of the node's
    // exact passes, β = T - LB; rows relaxed into the threshold); a type left without a kept arc, or whose
    // kept arcs cannot cover it with T bins, closes the node (no improving solution in its subtree)
    std::shared_ptr<const std::vector<uint64_t>> maskKids = nd.smask;
    bool anyBounded = false;
    for (const auto &b : bnd) anyBounded |= b.ub > 0;
    if ((sigmaN || autoN) && o.node_mask && !anyBounded && cutsN.empty()) {   // window-priced auto nodes too
      const bool full = pre && !cr->feas_y_full.empty();   // the root: the full-pattern budget master's duals (equality rows)
      const std::vector<double> &fy = full ? cr->feas_y_full : cr->feas_y;
      const double flb = full ? cr->feas_lb_full : cr->feas_lb;
      const int64_t uN = ub.load();
      if (uN > 0 && fy.size() >= n + prs.size() && std::isfinite(flb)) {
        const int64_t T = uN - 1 - res.fixedBins;
        const double beta = static_cast<double>(T) - flb;
        std::vector<int64_t> cap(res.cap.begin(), res.cap.end());
        double rowPlus = 0;
        for (size_t r = 0; r < prs.size() && !full; ++r) {
          const PairRow &p = prs[r];
          if (p.k > 0 && p.sense == 'L' && p.rhs <= 1e-9) cap[static_cast<size_t>(p.i)] = std::min<int64_t>(cap[static_cast<size_t>(p.i)], p.k - 1);
          rowPlus += std::max(0.0, fy[n + r]);
        }
        if (beta >= 0) {
          const double t0m = nowSec();
          std::vector<uint64_t> m;
          double lbMag = 0;   // the magnitude of LB's terms (rounding margin of the mask's threshold)
          for (size_t i = 0; i < n; ++i) lbMag += std::fabs(fy[i]) * static_cast<double>(res.rhs[i]);
          for (size_t r = 0; r < prs.size() && !full; ++r) lbMag += std::fabs(fy[n + r]) * std::fabs(prs[r].rhs);
          const int64_t kept = cg::rcArcMask(*sigmaG, nd.smask.get(), fy, rowPlus, beta, cap, in.nMax(), m, lbMag);
          // closures: a type with d̄ > 0 without a kept arc, or T k_max < d̄ (no improving solution in the subtree)
          bool closed = kept == 0;
          if (kept > 0) {
            std::vector<int64_t> kmax(n, 0);
            for (size_t e = 0; e < sigmaG->arcs.size(); ++e) {
              const auto &x = sigmaG->arcs[e];
              if (x.type >= 0 && cg::maskHas(m, e)) kmax[static_cast<size_t>(x.type)] = std::max<int64_t>(kmax[static_cast<size_t>(x.type)], x.k);
            }
            for (size_t i = 0; i < n && !closed; ++i) closed = res.rhs[i] > 0 && kmax[i] * T < res.rhs[i];
          }
          tlProf.mask_kept = kept;
          tlProf.t_mask = nowSec() - t0m;
          {
            std::lock_guard<std::mutex> lk(statMu);
            ++R.mask_calls;
            R.t_mask += tlProf.t_mask;
            if (kept >= 0) R.mask_share_sum += static_cast<double>(kept) / static_cast<double>(std::max<size_t>(1, sigmaG->arcs.size()));
          }
          if (kept >= 0 && closed && !pre) {
            nodeRow(nd, cr, lb, "mask_closed");
            std::lock_guard<std::mutex> lk(statMu);
            ++R.mask_closed;
            ++R.pruned_nodes;
            ++R.cert_integer;
            return kids;
          }
          if (kept > 0) {
            auto sm = storeMask(std::move(m));
            if (sm) maskKids = sm;
          }
        }
      }
    }
    // the node probe (σ = 0 tree, the node is about to be branched with z_RMP > T)
    if (o.node_probe && sigmaG && !pre && ub.load() > 0 && sigmaOf(ub.load(), res.fixedSlack) == 0 &&
        cr->z_rmp > static_cast<double>(ub.load() - 1 - res.fixedBins) + 1e-9)
      probeNode(res, prs, bnd, cutsN, *cr, ub.load());
    // branching
    auto warm = std::make_shared<Warm>();
    warm->cols = cr->lpCols;
    warm->exch = cr->lpExch;
    warm->bc = cr->basisCols;
    warm->br = cr->basisRows;
    warm->duals = cr->duals;
    warm->rows = cr->lpRows;
    warm->cuts = cr->lpCuts;
    Node base = nd;
    base.lb = lb;
    base.lbWrong = cr->lb > nd.lb ? cr->lb_wrongsign : nd.lbWrong;
    base.depth = nd.depth + 1;
    base.capOv = capOverrides(cr->cap, res);
    base.warm = warm;
    base.warmc.reset();
    base.cuts = cutsKids;
    base.smask = maskKids;
    bool branched = false;
    if (o.branching == "pair") {
      // pair rows y_ij and, for types with d > 1, count rows z_ik
      std::map<std::pair<int, int>, double> y, z;
      for (const auto &l : cr->lambda) {
        const auto &E = pool[static_cast<size_t>(l.first)].entries;
        for (size_t a = 0; a < E.size(); ++a) {
          for (size_t b = a + 1; b < E.size(); ++b) y[{E[a].first, E[b].first}] += l.second;
          if (o.count_branching && in.d[static_cast<size_t>(E[a].first)] > 1)
            for (int k = 1; k <= E[a].second; ++k) z[{E[a].first, k}] += l.second;
        }
      }
      auto mostFrac = [](const std::map<std::pair<int, int>, double> &M, std::pair<int, int> &arg, double &val) {
        double best = kFrac;
        arg = {-1, -1};
        for (const auto &e : M) {
          const double f = e.second - std::floor(e.second);
          const double v = std::min(f, 1 - f);
          if (v > best + 1e-12) { best = v; arg = e.first; val = e.second; }
        }
      };
      std::pair<int, int> bp, bz;
      double yb = 0, zb = 0;
      mostFrac(y, bp, yb);
      mostFrac(z, bz, zb);
      // (strong_branch = k): at a σ = 0 decision node ending at target, the k most fractional pairs of unit-demand types are
      // evaluated by their children's decision CG; the pair with the most children pruned (then the largest lift) is branched on and
      // its pruned children are not created (each prune is a certified decision bound or a Farkas certificate)
      char sbPruned[2] = {0, 0};   // the 'L' / 'G' child of the chosen pair was pruned
      if (o.strong_branch > 0 && decN && splitN && bnd.empty() && cgTarget && !cr->art_left && bp.first >= 0 && u > 0) {
        std::vector<std::tuple<double, int, int, double>> cand;   // (-fractionality, i, j, value)
        for (const auto &e : y) {
          const double f = e.second - std::floor(e.second), v = std::min(f, 1 - f);
          if (v <= kFrac || in.d[static_cast<size_t>(e.first.first)] != 1 || in.d[static_cast<size_t>(e.first.second)] != 1) continue;
          cand.emplace_back(-v, e.first.first, e.first.second, e.second);
        }
        std::stable_sort(cand.begin(), cand.end());
        if (static_cast<int>(cand.size()) > o.strong_branch) cand.resize(static_cast<size_t>(o.strong_branch));
        if (cand.size() >= 2) {
          const double ts = nowSec();
          const double Tn = static_cast<double>(u - 1 - res.fixedBins);
          int bestPr = -1;
          double bestLift = -1e300;
          size_t bestK = 0;
          char bestP[2] = {0, 0};
          long cgs = 0;
          for (size_t k = 0; k < cand.size() && remaining() > 0; ++k) {
            const int i = std::get<1>(cand[k]), j = std::get<2>(cand[k]);
            const double val = std::get<3>(cand[k]);
            double fixedPart = 0;
            PairRow row;
            row.i = i;
            row.j = j;
            for (const auto &f : nd.fixed)
              if (hits(pool[static_cast<size_t>(f.first)], row)) fixedPart += f.second;
            char pr[2] = {0, 0};
            int npr = 0;
            double lift = 0;
            for (int side = 0; side < 2; ++side) {
              PairRow r2 = row;
              r2.sense = side == 0 ? 'L' : 'G';
              r2.rhs = side == 0 ? std::floor(fixedPart + val) - fixedPart : std::ceil(fixedPart + val) - fixedPart;
              NodeSpec sp;
              sp.rhs = res.rhs;
              sp.cap = res.cap;
              for (size_t t = 0; t < n && t < cr->cap.size(); ++t) sp.cap[t] = std::min(sp.cap[t], cr->cap[t]);
              sp.pairs = prs;
              sp.pairs.push_back(r2);
              sp.ub = u;
              sp.m1 = M1;
              sp.fixedBins = res.fixedBins;
              sp.sigma = sigmaOf(u, res.fixedSlack);
              sp.exchanges = false;
              sp.split = true;
              sp.tree_node = true;
              sp.cuts = residualCuts(cutsKids, res.rhs);
              sp.cols = cr->lpCols;
              sp.centre.assign(cr->duals.begin(), cr->duals.begin() + static_cast<long>(std::min(cr->duals.size(), n + prs.size())));
              sp.centre.resize(n + prs.size(), 0.0);
              sp.centre.push_back(0.0);
              for (size_t c = 0; c < sp.cuts.size(); ++c) sp.centre.push_back(n + prs.size() + c < cr->duals.size() ? cr->duals[n + prs.size() + c] : 0.0);
              cg::CgOptions co = nodeCg();
              co.node_stop = "decision";
              co.decision_time = decisionCap();
              co.decision_iters = decisionIters();
              cg::CgResult x = cg::runColGen(in, D, co, pool, &sp);
              ++cgs;
              decCheck(x, Tn);
              {
                std::lock_guard<std::mutex> lk(statMu);
                R.cg_iters_total += x.iters;
                R.tree_iters += x.iters;
                R.cols_total += x.cols_added;
                addSplitStats(x);
                addPricingStats(x);
              }
              const bool pruned = x.status == "pruned" || x.lp_infeasible || (u > 0 && x.lb >= u);
              if (pruned) { pr[side] = x.lp_infeasible ? 'f' : 'b'; ++npr; }
              if (pruned && o.node_hook) {   // tests: the pruned child has no solution with <= T bins
                BpOptions::NodeCheck C;
                C.what = "decision-pruned-sb";
                C.rhs = res.rhs;
                C.cap = sp.cap;
                C.rows = sp.pairs;
                C.T = u - 1 - res.fixedBins;
                C.m1 = M1;
                C.z = x.z_rmp;
                C.lb = x.farley;
                o.node_hook(C);
              }
              else if (x.status != "target" && x.status != "timeout") lift += std::max(0.0, x.z_rmp - Tn);
            }
            if (npr > bestPr || (npr == bestPr && lift > bestLift + 1e-12)) { bestPr = npr; bestLift = lift; bestK = k; bestP[0] = pr[0]; bestP[1] = pr[1]; }
          }
          bp = {std::get<1>(cand[bestK]), std::get<2>(cand[bestK])};
          yb = std::get<3>(cand[bestK]);
          sbPruned[0] = bestP[0];
          sbPruned[1] = bestP[1];
          std::lock_guard<std::mutex> lk(statMu);
          ++R.sb_nodes;
          R.sb_cgs += cgs;
          R.t_sb += nowSec() - ts;
        }
      }
      // count branching when every y_ij is integral or when the most fractional pair involves a type with d > 1
      const bool countBr = !sbPruned[0] && !sbPruned[1] && bz.first >= 0 &&
                           (bp.first < 0 || in.d[static_cast<size_t>(bp.first)] > 1 || in.d[static_cast<size_t>(bp.second)] > 1);
      PairRow row;
      double val = 0;
      if (countBr) { row.i = row.j = bz.first; row.k = bz.second; val = zb; }
      else if (bp.first >= 0) { row.i = bp.first; row.j = bp.second; val = yb; }
      if (countBr || bp.first >= 0) {
        double fixedPart = 0;
        for (const auto &f : nd.fixed)
          if (hits(pool[static_cast<size_t>(f.first)], row)) fixedPart += f.second;
        const double tot = fixedPart + val;
        Node L = base, G = base;
        L.id = nextId++;
        G.id = nextId++;
        if (o.log >= 3) std::fprintf(stderr, "bp branch node %ld %s (%d,%d,k %d) val %.6f fixed %.0f\n", nd.id, countBr ? "count" : "pair", row.i, row.j, row.k, val, fixedPart);
        PairRow rl = row, rg = row;
        rl.sense = 'L';
        rl.rhs = std::floor(tot);
        rg.sense = 'G';
        rg.rhs = std::ceil(tot);
        L.pairs.push_back(rl);
        G.pairs.push_back(rg);
        // the child agreeing with this node's dive selection first; without one, with the incumbent
        bool gFirst = false;
        if (!guide.empty()) {
          double yi = fixedPart;
          for (const auto &b : guide) yi += cg::rowHits(row, b);
          gFirst = yi >= std::ceil(tot);
        } else {
          std::lock_guard<std::mutex> lk(incMu);
          if (!R.solution.empty()) {
            double yi = 0;
            for (const auto &b : R.solution) yi += cg::rowHits(row, b);
            gFirst = yi >= std::ceil(tot);
          }
        }
        if (gFirst) { kids.push_back(std::move(G)); kids.push_back(std::move(L)); }
        else { kids.push_back(std::move(L)); kids.push_back(std::move(G)); }
        if (!countBr && (sbPruned[0] || sbPruned[1])) {   // children pruned by strong branching are not created
          std::vector<Node> keep;
          for (auto &k : kids) {
            const char sense = k.pairs.back().sense;
            if (!sbPruned[sense == 'L' ? 0 : 1]) keep.push_back(std::move(k));
          }
          kids.swap(keep);
          std::lock_guard<std::mutex> lk(statMu);
          for (int sd = 0; sd < 2; ++sd)
            if (sbPruned[sd]) { ++R.sb_pruned; ++R.pruned_nodes; ++(sbPruned[sd] == 'f' ? R.cert_farkas : R.cert_bound); }
        }
        branched = true;
        if (kids.empty()) {   // both children pruned: the node is closed
          nodeRow(nd, cr, lb, "sb_closed", T);
          return kids;
        }
        std::lock_guard<std::mutex> lk(statMu);
        if (countBr) ++R.count_branches; else ++R.pair_branches;
      }
    }
    if (!branched) {   // column branch on the fractional column maximizing D, the >= child first
      double best = -1e300;
      int bk = -1;
      double bv = 0;
      for (const auto &l : cr->lambda) {
        const double f = l.second - std::floor(l.second);
        if (f <= kFrac || f >= 1 - kFrac) continue;
        const double sc = (l.second > 0 ? o.theta * std::log(l.second) : -1e300) + pool[static_cast<size_t>(l.first)].rigidity;
        if (sc > best || (sc == best && l.first < bk)) { best = sc; bk = l.first; bv = l.second; }
      }
      if (bk < 0) {
        std::fprintf(stderr, "FATAL bp %s: node %ld fractional but no branching candidate\n", in.name.c_str(), nd.id);
        std::abort();
      }
      Node Gc = base, Lc = base;
      Gc.id = nextId++;
      Lc.id = nextId++;
      Gc.fixed.emplace_back(bk, static_cast<int32_t>(std::ceil(bv)));
      const double tot = fixedCopies(nd, bk) + std::floor(bv);
      bool found = false;
      for (auto &b : Lc.bounds)
        if (b.first == bk) { b.second = std::min(b.second, tot); found = true; }
      if (!found) Lc.bounds.emplace_back(bk, tot);
      Lc.fsize = nd.fsize + 1;
      kids.push_back(std::move(Gc));
      kids.push_back(std::move(Lc));
      std::lock_guard<std::mutex> lk(statMu);
      ++R.column_branches;
    }
    // the plunged child (kids[0]) keeps the node's reduced graph; queued children get the root's (compactKids)
    for (size_t k = 0; k < kids.size(); ++k) kids[k].g = k == 0 ? (gChild ? gChild : nd.g) : nullptr;
    nodeRow(nd, cr, lb, "branched", T);
    if (o.log >= 1)
      std::fprintf(stderr, "bp %s node %ld depth %d lb %lld ub %lld z %.6f iters %ld status %s pairs %zu F %d t %.2f\n", in.name.c_str(), nd.id,
                   nd.depth, (long long) lb, (long long) ub.load(), cr->z_rmp, cr->iters, cr->status.c_str(), nd.pairs.size(), nd.fsize, elapsed());
    return kids;
  }
  void activeLbPush(int64_t lb) { heapLbOpen.push_back(lb); }   // caller holds qMu
  // queued children keep the compact form of their parent's LP; siblings share it
  void compactKids(std::vector<Node> &kids, size_t from) const {
    if (!o.compact_queue) return;
    std::shared_ptr<const WarmC> c;
    const Warm *src = nullptr;
    for (size_t k = from; k < kids.size(); ++k) {
      if (!kids[k].warm) continue;
      if (kids[k].warm.get() != src) { src = kids[k].warm.get(); c = compactOf(*src); }
      kids[k].warmc = c;
      kids[k].warm.reset();
      kids[k].g.reset();   // the node's reduced graph is not stored for queued nodes
    }
  }
  std::vector<int64_t> heapLbOpen;   // bounds of nodes abandoned at a limit

  // the global LB of the tree = min(queued, in process) — caller holds qMu
  void globalLbEvent() {
    int64_t l = INT64_MAX;
    if (!heap.empty()) l = heap.front().lb;
    for (int64_t v : activeLb) l = std::min(l, v);
    for (int64_t v : heapLbOpen) l = std::min(l, v);
    if (l < INT64_MAX) lbEvent(l, "tree");
  }
  // ------------------------------------------------------------ workers
  void worker(int wid) {
    Node cur;
    bool have = false;
    while (true) {
      if (!have) {
        std::unique_lock<std::mutex> lk(qMu);
        qCv.wait(lk, [&] { return stopAll || !heap.empty() || busy == 0; });
        if (stopAll || heap.empty()) { activeLb[static_cast<size_t>(wid)] = INT64_MAX; qCv.notify_all(); return; }
        std::pop_heap(heap.begin(), heap.end(), NodeCmp());
        cur = std::move(heap.back());
        heap.pop_back();
        ++busy;
        have = true;
        activeLb[static_cast<size_t>(wid)] = cur.lb;
        globalLbEvent();   // (caller holds qMu)
      }
      if (remaining() <= 0) {
        std::lock_guard<std::mutex> lk(qMu);
        stopAll = true;
        if (stopWhy.empty()) stopWhy = "timeout";
        heapLbOpen.push_back(cur.lb);
        --busy;
        activeLb[static_cast<size_t>(wid)] = INT64_MAX;
        qCv.notify_all();
        return;
      }
      std::vector<Node> kids = process(std::move(cur), nullptr);
      std::lock_guard<std::mutex> lk(qMu);
      if (kids.empty() || stopAll) {
        for (auto &k : kids) heapLbOpen.push_back(k.lb);
        have = false;
        --busy;
        activeLb[static_cast<size_t>(wid)] = INT64_MAX;
        qCv.notify_all();
        continue;
      }
      cur = std::move(kids[0]);   // plunge
      activeLb[static_cast<size_t>(wid)] = cur.lb;
      compactKids(kids, 1);
      for (size_t k = 1; k < kids.size(); ++k) {
        heap.push_back(std::move(kids[k]));
        std::push_heap(heap.begin(), heap.end(), NodeCmp());
      }
      globalLbEvent();
      R.max_queue = std::max(R.max_queue, static_cast<long>(heap.size()));
      qCv.notify_all();
    }
  }

  // ------------------------------------------------------------ Z + the graph proof side
  // one unit of the proof side: the arc-flow IP whenever |G| <= gf_ip_max at a new size or with more time than before (forked,
  // the unit's time), else the next stage of proofUnitG (build G [gated], LP over G, G-relative fixing, arc tests); G is
  // published for the tree once it has <= space_graph_max arcs
  bool zgProofUnit(Alt &A, Node &rn, Residual &res, cg::CgResult &root, bool &did) {
    did = true;
    if (A.closed || ub.load() <= 0) { did = false; return false; }
    const int64_t T = ub.load() - 1;
    const double ipTime = o.zg == "thread" || o.zg == "ip" ? std::min(o.zg_ip_time, remaining()) : unitLeft();
    if ((o.mip || o.gip == "gcheck") && A.G && A.G->itemArcs > 0 && A.G->itemArcs <= o.gf_ip_max && ipTime > 0.05 &&
        (A.G->itemArcs != A.ipArcsG || ipTime > 1.5 * A.ipBudget)) {
      if (A.G->itemArcs != A.ipArcsG) A.ipBudget = 0;
      A.ipArcsG = A.G->itemArcs;
      A.ipBudget = std::max(A.ipBudget, ipTime);
      const double t0 = nowSec();
      std::vector<int64_t> rhs(in.d.begin(), in.d.end());
      GfResult G = graphIp(A.G, rhs, A.gcap, T, ipTime, "root");
      confirmGip(G, A.G, rhs, A.gcap, T, ipTime);
      R.t_root_ip += nowSec() - t0;
      R.t_gf_ip += G.t_ip;
      if (G.verdict == "limit" || G.verdict == "limit-inc" || G.verdict == "gc-limit") { ++R.fix_ip_limit; ++R.gf_ip_limit; }
      if (G.verdict == "gc-infeasible") {   // certified by the engine's search on G
        A.closed = true;
        R.root_closed_by = "graph-gcheck";
        R.root_cert = "gcheck";
      }
      if (!G.bins.empty()) {
        std::vector<int64_t> r = rhs;
        for (const auto &b : G.bins)
          for (size_t i = 0; i < n; ++i) r[i] -= b[i];
        if (tryIncumbent(trim(G.bins, r), "graph-ip")) { ++R.gf_improvements; ++R.fix_ip_packing; }
      }
      if (G.verdict == "infeasible" || G.verdict == "coverage" || G.verdict == "empty") {
        A.closed = true;
        R.root_closed_by = "graph-ip";
        R.root_cert = G.verdict == "infeasible" ? "mip" : "integer";
        ++R.fix_ip_infeasible;
      }
      if (G.verdict == "limit" || G.verdict == "limit-inc" || G.verdict == "gc-limit") A.ipBudget = ipTime;
      else A.ipBudget = 1e300;   // decided at this size
      return true;
    }
    if (A.stage >= 9) { did = false; return false; }
    const bool p = proofUnitG(A, rn, res, root, T, did);
    if (A.G && !A.closed && o.zg != "ip" && static_cast<double>(A.G->arcs.size()) <= o.cg.space_graph_max) {
      std::lock_guard<std::mutex> lk(gMu);
      if (pubG != A.G) {
        if (!pubG) { R.zg_switch_arcs = static_cast<int64_t>(A.G->arcs.size()); R.zg_switch_t = elapsed(); }
        pubG = A.G;
      }
    }
    return p;
  }

  // one tree node in the single-thread ZG schedule (the worker's plunge order); false when the tree is exhausted or stopped
  bool treeStep(Node &cur, bool &have) {
    if (!have) {
      std::lock_guard<std::mutex> lk(qMu);
      if (stopAll || heap.empty()) return false;
      std::pop_heap(heap.begin(), heap.end(), NodeCmp());
      cur = std::move(heap.back());
      heap.pop_back();
      have = true;
    }
    activeLb[0] = cur.lb;
    if (remaining() <= 0) {
      std::lock_guard<std::mutex> lk(qMu);
      stopAll = true;
      if (stopWhy.empty()) stopWhy = "timeout";
      heapLbOpen.push_back(cur.lb);
      have = false;
      activeLb[0] = INT64_MAX;
      return false;
    }
    std::vector<Node> kids = process(std::move(cur), nullptr);
    std::lock_guard<std::mutex> lk(qMu);
    activeLb[0] = INT64_MAX;
    if (kids.empty() || stopAll) {
      for (auto &k : kids) heapLbOpen.push_back(k.lb);
      have = false;
      return !stopAll;
    }
    cur = std::move(kids[0]);   // plunge
    compactKids(kids, 1);
    for (size_t k = 1; k < kids.size(); ++k) {
      heap.push_back(std::move(kids[k]));
      std::push_heap(heap.begin(), heap.end(), NodeCmp());
    }
    R.max_queue = std::max(R.max_queue, static_cast<long>(heap.size()));
    return true;
  }
  bool treeLeft(bool have) {
    std::lock_guard<std::mutex> lk(qMu);
    return have || (!stopAll && !heap.empty());
  }

  // ZG (slices): the Z tree and the proof side alternate in growing slices; returns true when the proof side closed the root
  bool zgSlices(Node &rn, Residual &res, cg::CgResult &root) {
    Alt A;
    A.stage = 2;
    bool proofOn = M1 > 0 && ub.load() > 0 && sigmaOf(ub.load()) == 0;
    R.zg_gate = proofOn ? "" : "sigma";
    if (!proofOn) { R.zg_end = "tree"; return false; }   // no σ = 0 root: the Z tree unsliced
    {   // the gate is decided before the first slice (the build of G, unsliced); gate off -> the tree unsliced
      const double ts = nowSec();
      bool did = true;
      while (A.stage == 2 && !A.closed && did && remaining() > 0) {
        zgProofUnit(A, rn, res, root, did);
        if (did) ++R.zg_units_proof;
      }
      R.t_zg_proof += nowSec() - ts;
      if (A.closed) { R.zg_end = "proof"; if (R.zg_gate.empty()) R.zg_gate = "on"; return true; }
      if (A.stage >= 9 || !A.G) { R.zg_end = "gate-off"; if (R.zg_gate.empty()) R.zg_gate = "none"; return false; }
    }
    Node cur;
    bool have = false;
    double len = o.slice_growth ? o.slice0 : o.slice;
    auto overrun = [&](double end) { R.slice_overrun_max = std::max(R.slice_overrun_max, nowSec() - end); };
    while (true) {
      if (remaining() <= 0) break;
      {   // the tree's slice: it ends at a node boundary
        const double ts = nowSec(), end = ts + len;
        sliceEnd = 1e300;
        primalEnd = end;   // the dives of the slice's nodes stop at its end
        bool any = false;
        const double pt0 = probeT;   // probe time does not count against the slice
        while (nowSec() < end + (probeT - pt0) && treeStep(cur, have)) any = true;
        primalEnd = 1e300;
        R.tree_overrun_max = std::max(R.tree_overrun_max, nowSec() - end);
        R.t_zg_tree += nowSec() - ts;
        R.zg_slices_tree += any;
      }
      if (!treeLeft(have)) {
        if (have) { std::lock_guard<std::mutex> lk(qMu); heap.push_back(std::move(cur)); have = false; }
        R.zg_end = remaining() <= 0 || stopAll ? "timeout" : "tree";
        break;
      }
      if (proofOn && remaining() > 0) {   // the proof side's slice
        const double ts = nowSec();
        sliceEnd = ts + len;
        bool did = true;
        do {
          const bool pr = zgProofUnit(A, rn, res, root, did);
          if (did) ++R.zg_units_proof;
          if (o.log >= 1)
            std::fprintf(stderr, "bp %s zg proof unit stage %d did %d progress %d arcs %lld glp %d pending %d left %.2f t %.2f\n", in.name.c_str(), A.stage,
                         did ? 1 : 0, pr ? 1 : 0, A.G ? (long long) A.G->itemArcs : -1LL, A.haveGlp ? 1 : 0, A.glpPending ? 1 : 0, sliceEnd - nowSec(), elapsed());
        } while (did && !A.closed && nowSec() < sliceEnd && remaining() > 0);
        overrun(sliceEnd);
        R.t_zg_proof += nowSec() - ts;
        ++R.zg_slices_proof;
        if (A.closed) { R.zg_end = "proof"; break; }
        if (!did) { proofOn = false; R.zg_end = "exhausted"; }
      }
      if (!proofOn) {   // the proof side is done: the tree alone, unsliced
        sliceEnd = 1e300;
        if (have) { std::lock_guard<std::mutex> lk(qMu); heap.push_back(std::move(cur)); std::push_heap(heap.begin(), heap.end(), NodeCmp()); have = false; }
        break;
      }
      if (o.slice_growth) len = std::min(o.slice_cap, 2 * len);
    }
    sliceEnd = 1e300;
    if (have) { std::lock_guard<std::mutex> lk(qMu); heap.push_back(std::move(cur)); std::push_heap(heap.begin(), heap.end(), NodeCmp()); }
    if (R.zg_gate.empty()) R.zg_gate = A.G ? "on" : "not-reached";   // the tree ended before G was built
    if (R.zg_end.empty()) R.zg_end = remaining() <= 0 ? "timeout" : "tree";
    return A.closed;
  }

  // (zg = ip): the proof side is the root graph IP only — G = σ-graph ∩ the root dual's member is built (gated by
  // proof_gate), and when it has <= gf_ip_max item arcs one forked arc-flow IP of zg_ip_time s runs (its closures dumped and re-checked
  // by gcheck); no LP over G, no fixing rounds, no alternation. Returns true when it closed the root; the tree then runs unsliced.
  bool zgIpOnly(Node &rn, Residual &res, cg::CgResult &root) {
    Alt A;
    A.stage = 2;
    const bool on = M1 > 0 && ub.load() > 0 && sigmaOf(ub.load()) == 0;
    R.zg_gate = on ? "" : "sigma";
    if (!on) { R.zg_end = "tree"; return false; }
    const double ts = nowSec();
    bool did = true;
    while (A.stage == 2 && !A.closed && did && remaining() > 0) {
      zgProofUnit(A, rn, res, root, did);
      if (did) ++R.zg_units_proof;
    }
    if (!A.closed && A.G && A.G->itemArcs > 0 && A.G->itemArcs <= o.gf_ip_max && remaining() > 0.05) {
      zgProofUnit(A, rn, res, root, did);
      if (did) ++R.zg_units_proof;
    }
    R.t_zg_proof += nowSec() - ts;
    if (R.zg_gate.empty()) R.zg_gate = A.G ? "on" : "none";
    R.zg_end = A.closed ? "proof" : "ip-only";
    return A.closed;
  }

  // vertex restarts. The converged root RMP (its LP columns, equality rows at σ = 0) is
  // re-solved with costs 1 + 1e-6 u_j (u uniform from a seeded generator), no pricing; a dive with the root dive's budget starts from
  // the new vertex (the root's duals and nuBar for the dive budgets: dual feasible). Up to root_restarts times, until a packing.
  // The vertex is identified by the hash of its support (logged; distinct = not the root's vertex nor an earlier restart's).
  static uint64_t supportHash(const std::vector<std::pair<int, double>> &lam) {
    std::vector<int> s;
    for (const auto &l : lam) if (l.second > 1e-9) s.push_back(l.first);
    std::sort(s.begin(), s.end());
    uint64_t h = 1469598103934665603ULL;
    for (int k : s) { h ^= static_cast<uint64_t>(k) + 0x9E3779B97F4A7C15ULL; h *= 1099511628211ULL; }
    return h;
  }
  // ------------------------------------------------------------ the primal engine at a σ = 0 root with UB = LB + 1
  bool primalEngineOn() const { return M1 > 0 && ub.load() > 0 && sigmaOf(ub.load()) == 0 && R.lb_root == ub.load() - 1; }
  // P1: the restricted-master exact cover over the pool's full columns (forked HiGHS MIP)
  void rmMip() {
    const double ts = nowSec();
    std::vector<int> row(n, -1);
    int nr = 0;
    std::vector<char> sense;
    std::vector<double> rhs;
    for (size_t i = 0; i < n; ++i)
      if (in.d[i] > 0) { row[i] = nr++; sense.push_back('E'); rhs.push_back(static_cast<double>(in.d[i])); }
    std::vector<lp::SparseCol> cols;
    std::vector<double> cost, ubs;
    std::vector<size_t> colOf;
    for (size_t k = 0; k < pool.size(); ++k) {
      if (pool[k].load != M1) continue;
      lp::SparseCol sc;
      int64_t u = INT64_MAX;
      bool ok = true;
      for (const auto &e : pool[k].entries) {
        if (e.second <= 0) continue;
        if (row[static_cast<size_t>(e.first)] < 0 || e.second > in.d[static_cast<size_t>(e.first)]) { ok = false; break; }
        u = std::min<int64_t>(u, in.d[static_cast<size_t>(e.first)] / e.second);
        sc.idx.push_back(row[static_cast<size_t>(e.first)]);
        sc.val.push_back(static_cast<double>(e.second));
      }
      if (!ok || sc.idx.empty() || u <= 0) continue;
      cols.push_back(std::move(sc));
      cost.push_back(0.0);
      ubs.push_back(static_cast<double>(u));
      colOf.push_back(k);
    }
    t22.rm_cols = static_cast<long>(cols.size());
    const double lim = std::min(std::max(o.rm_mip_s, o.rm_mip_frac * remaining()), remaining() - 0.5);
    t22.rm_limit = lim;
    if (cols.empty() || lim <= 0.05) { t22.rm_status = cols.empty() ? "no-cols" : "no-time"; t22.t_rm = nowSec() - ts; return; }
    std::vector<double> x;
    bool killed = false;
    const lp::Status st = forkedMip(nr, sense, rhs, cols, cost, ubs, cols.size() <= 20000, lim, x, killed);
    if (st == lp::Status::Infeasible) t22.rm_status = "infeasible";   // no exact cover in the pool (logged; no proof of anything)
    else if (st != lp::Status::Optimal && st != lp::Status::Limit) t22.rm_status = killed ? "limit" : "error";
    else {
      Bins b;
      std::vector<int64_t> cov(n, 0);
      bool okp = true;
      for (size_t q = 0; q < cols.size() && okp; ++q) {
        const long t = std::lround(x[q]);
        if (std::fabs(x[q] - static_cast<double>(t)) > 1e-6 || t < 0) { okp = false; break; }
        for (long r = 0; r < t; ++r) {
          b.push_back(pool.dense(colOf[q]));
          for (const auto &e : pool[colOf[q]].entries) cov[static_cast<size_t>(e.first)] += e.second;
        }
      }
      for (size_t i = 0; i < n; ++i) okp &= cov[i] == in.d[i];
      okp &= static_cast<int64_t>(b.size()) == ub.load() - 1;
      if (okp && validSolution(in, b)) { t22.rm_status = "packing"; tryIncumbent(b, "rm-mip"); }
      else t22.rm_status = "invalid";
    }
    t22.t_rm = nowSec() - ts;
    if (o.log >= 1) std::fprintf(stderr, "bp %s: rm-mip %s (%ld full columns, %.1f s limit, %.2f s)\n", in.name.c_str(), t22.rm_status.c_str(), t22.rm_cols, lim, t22.t_rm);
  }
  // P2: build the search from the incumbent and the other UB-packings seen
  bool ppsSetup() {
    if (ppsE) return ppsE->ready();
    const double ts = nowSec();
    PpsOptions po;
    po.k_max = o.pps_k;
    po.items_max = o.pps_items;
    po.dfs_nodes = o.pps_dfs_nodes;
    po.shift_cap = o.pps_shift_cap;
    po.recover_every = o.pps_recover_every;
    po.restart_unit = o.pps_restart_unit;
    po.seed = o.cg.seed;
    ppsE = std::make_unique<Pps>(in, M1, po);
    {
      std::lock_guard<std::mutex> lk(incMu);
      ppsE->addSeed(R.solution);
      for (const auto &b : ppsSeeds) ppsE->addSeed(b);
      if (D.ub == ub.load()) for (const auto &b : D.ub_bins) ppsE->addSeed(b);   // the portfolio's other UB-packings
    }
    {   // the pool's full columns guide the re-covers
      std::vector<std::vector<std::pair<int32_t, int32_t>>> pats;
      for (size_t k = 0; k < pool.size(); ++k)
        if (pool[k].load == M1) pats.push_back(pool[k].entries);
      ppsE->setPatterns(std::move(pats));
    }
    t22.pps_ran = 1;
    t22.t_pps_setup = nowSec() - ts;
    return ppsE->ready();
  }
  // a perfect packing of the search -> the incumbent (validated there: the certification rule)
  bool ppsHarvest() {
    if (!ppsE || !ppsE->found()) return false;
    const Bins b = ppsE->packing();
    if (t22.t_pps_found < 0) t22.t_pps_found = elapsed();
    return tryIncumbent(b, "pps");
  }
  // the tree's deterministic work clock (model seconds) since the tree started: LP simplex pivots x rows x kPivotRowSec + pricing calls x
  // types x (M1 + 1) x kCallCellSec (E2 fit over 2 053 CG runs of AI/ANI-201.. 1002: 66 ns per pivot and row, 0.4 ns per call and
  // cell; the first clock, CG iterations x cells x 0.15 ns, gave the tree ~12 x the engine's wall time at 1 002 items)
  static constexpr double kPivotRowSec = 66e-9, kCallCellSec = 0.4e-9;
  double treeWork() {
    long long piv, calls;
    { std::lock_guard<std::mutex> lk(statMu); piv = acc.lp_iters - treePiv0; calls = acc.exact_calls - treeCalls0; }
    return static_cast<double>(piv) * static_cast<double>(n) * kPivotRowSec + static_cast<double>(calls) * static_cast<double>(n) * static_cast<double>(M1 + 1) * kCallCellSec;
  }
  // I1: the engine and the tree in honest slices on the work clocks, growing slice0_work, 2 slice0_work,...
  // (capped at slice_cap_work), the cumulative targets of the two sides equal (an overrun of one side shortens its next slice)
  void interleaveSlices() {
    t22.il_on = 1;
    t22.il_mode = "slices";
    Node cur;
    bool have = false;
    double len = o.slice0_work, tgt = 0;
    const double w0 = treeWork();
    bool engineOn = ppsE && ppsE->ready();
    const int64_t u0 = ub.load();
    while (remaining() > 0) {
      tgt += len;
      if (engineOn && ub.load() >= u0) {
        const double ts = nowSec();
        const bool f = ppsE->run(tgt, cg::steadyNow() + std::max(0.0, remaining()));
        t22.il_t_p += nowSec() - ts;
        ++t22.il_slices_p;
        if (f) {
          if (ppsHarvest()) t22.il_closed_by = 1;
          engineOn = false;
        }
      }
      if (ub.load() > 0 && R.lb_root >= ub.load()) break;   // the engine closed the root
      {
        const double ts = nowSec();
        bool any = false;
        while (treeWork() - w0 < tgt && treeStep(cur, have)) any = true;
        t22.il_t_t += nowSec() - ts;
        t22.il_slices_t += any;
      }
      if (!treeLeft(have)) { if (ub.load() < u0 && t22.il_closed_by == 0) t22.il_closed_by = 2; break; }
      if (o.test_il_stop > 0 && t22.il_slices_t >= o.test_il_stop) break;
      len = std::min(o.slice_cap_work, 2 * len);
    }
    t22.il_work_p = ppsE ? ppsE->work() : 0;
    t22.il_work_t = treeWork() - w0;
    if (have) { std::lock_guard<std::mutex> lk(qMu); heap.push_back(std::move(cur)); std::push_heap(heap.begin(), heap.end(), NodeCmp()); }
    // fix: the loop also ends when the deadline passes right after a tree slice; nodes left
    // without stopAll made run() report "optimal" with UB = L1 + 1. Open nodes at the end are a timeout
    if (treeLeft(false) && !stopAll && !(ub.load() > 0 && R.lb_root >= ub.load())) {
      std::lock_guard<std::mutex> lk(qMu);
      stopAll = true;
      if (stopWhy.empty()) stopWhy = "timeout";
    }
    if (t22.il_closed_by == 0 && !treeLeft(false) && !stopAll) t22.il_closed_by = 2;   // the tree finished (a proof or the packing)
  }
  // I1 with threads >= 2 (not deterministic): the engine on a thread of its own next to T - 1 tree workers
  void interleaveThreads(int T) {
    t22.il_on = 1;
    t22.il_mode = "thread";
    std::atomic<bool> treeDone{false};
    activeLb.assign(static_cast<size_t>(std::max(1, T - 1)), INT64_MAX);
    std::thread pt([&] {
      const double ts = nowSec();
      while (!treeDone.load() && remaining() > 0 && ppsE && ppsE->ready() && !ppsE->found()) {
        ppsE->run(ppsE->work() + 1.0, cg::steadyNow() + std::min(1.0, std::max(0.0, remaining())));
        ++t22.il_slices_p;
      }
      if (ppsE && ppsE->found() && ppsHarvest()) {
        t22.il_closed_by = 1;
        std::lock_guard<std::mutex> lk(qMu);
        qCv.notify_all();
      }
      t22.il_t_p = nowSec() - ts;
    });
    const double ts = nowSec();
    std::vector<std::thread> th;
    for (int w = 0; w < std::max(1, T - 1); ++w) th.emplace_back([this, w] { worker(w); });
    for (auto &t : th) t.join();
    t22.il_t_t = nowSec() - ts;
    treeDone.store(true);
    pt.join();
    t22.il_work_p = ppsE ? ppsE->work() : 0;
    if (t22.il_closed_by == 0 && !stopAll) t22.il_closed_by = 2;
  }

  void rootRestarts(Node &rn, Residual &res, const cg::CgResult &root) {
    const double t0r = nowSec();
    struct RestartFlag { bool &f; explicit RestartFlag(bool &x) : f(x) { f = true; } ~RestartFlag() { f = false; } } rflag(inRestart);
    std::set<uint64_t> seen{supportHash(root.lambda)};
    std::mt19937_64 rng(0x5EEDULL + 1000003ULL * o.cg.seed);
    const int64_t u0 = ub.load();
    for (int k = 1; k <= o.root_restarts && remaining() > 1.0 && ub.load() >= u0 && R.lb_root < ub.load(); ++k) {
      lp::LpOptions lo;
      lo.time_limit = std::max(0.05, std::min(60.0, remaining()));
      auto B = lp::makeBackend(o.cg.lp, lo);
      if (!B) break;
      for (size_t i = 0; i < n; ++i) B->addRow({}, 'E', static_cast<double>(in.d[i]));
      // the RMP's big-M slack columns (cost 10 UB): an early-stopped root RMP may still use them, then the pattern columns alone are
      // infeasible with equality rows (seen on ANI-1002); a slack in the new vertex is ignored by the dive (patterns only)
      for (size_t i = 0; i < n; ++i) B->addColumn({{static_cast<int>(i)}, {1.0}}, 10.0 * static_cast<double>(u0), 1e30);
      std::vector<int> colOf;
      for (int pk : root.lpCols) {
        if (pk < 0) continue;
        const cg::Column &c = pool[static_cast<size_t>(pk)];
        lp::SparseCol sc;
        for (const auto &e : c.entries) { sc.idx.push_back(e.first); sc.val.push_back(e.second); }
        const double uu = static_cast<double>(rng() >> 11) * 0x1.0p-53;
        B->addColumn(sc, 1.0 + 1e-6 * uu, 1e30);
        colOf.push_back(pk);
      }
      if (B->solve(false) != lp::Status::Optimal) {
        if (o.log >= 1) std::fprintf(stderr, "bp %s: restart %d: the perturbed RMP did not solve\n", in.name.c_str(), k);
        continue;
      }
      cg::CgResult cr = root;
      cr.lambda.clear();
      const auto &x = B->primal();
      double slack = 0;
      for (size_t i = 0; i < n; ++i) slack += x[i];
      for (size_t j = 0; j < colOf.size(); ++j)
        if (x[n + j] > 1e-12) cr.lambda.emplace_back(colOf[j], x[n + j]);
      const uint64_t h = supportHash(cr.lambda);
      const bool distinct = seen.insert(h).second;
      bool integral = slack <= 1e-9;
      for (const auto &l : cr.lambda) integral &= std::fabs(l.second - std::round(l.second)) <= kFrac;
      {
        std::lock_guard<std::mutex> lk(statMu);
        ++R.restarts;
        R.restart_distinct += distinct;
      }
      if (integral) {   // an integral vertex of the full-pattern master: a perfect packing
        Bins s;
        for (const auto &l : cr.lambda)
          for (long t = 0; t < std::lround(l.second); ++t) s.push_back(pool.dense(static_cast<size_t>(l.first)));
        tryIncumbent(s, "restart-vertex");
      } else {
        primal(rn, res, cr, o.dive_nodes_root, true, nullptr, nullptr, nullptr, false);
      }
      if (o.log >= 1)
        std::fprintf(stderr, "bp %s: restart %d vertex %016llx (support %zu, %s, slack %.3g) UB %lld t %.2f\n", in.name.c_str(), k, (unsigned long long) h,
                     cr.lambda.size(), distinct ? "new" : "seen", slack, (long long) ub.load(), elapsed());
      if (ub.load() < u0) { R.restart_found = k; break; }
    }
    if (R.restart_found < 0 && ub.load() < u0) R.restart_found = 0;
    R.t_restarts += nowSec() - t0r;
  }

  // ZG2 (thread): the proof side on a second thread while the tree runs; returns true when the proof side closed the root
  bool zgThread(Node &rn, Residual &res, cg::CgResult &root) {
    Alt A;
    A.stage = 2;
    activeLb.assign(2, INT64_MAX);   // thread 2 becomes a second tree worker when the proof side ends
    std::atomic<bool> treeDone{false}, proofClosed{false};
    const bool proofOn = M1 > 0 && ub.load() > 0 && sigmaOf(ub.load()) == 0;
    R.zg_gate = proofOn ? "" : "sigma";
    std::thread pt([&] {
      if (!proofOn) return;
      const double ts = nowSec();
      bool did = true;
      while (!treeDone.load() && remaining() > 0) {
        zgProofUnit(A, rn, res, root, did);
        if (!did) break;
        ++R.zg_units_proof;
        if (A.closed) {
          proofClosed.store(true);
          std::lock_guard<std::mutex> lk(qMu);
          stopAll = true;
          stopWhy = "proof";
          qCv.notify_all();
          break;
        }
      }
      R.t_zg_proof = nowSec() - ts;
      if (!proofClosed.load() && !treeDone.load() && remaining() > 0) {   // the proof side ended: a second worker of the tree
        R.zg_worker2 = 1;
        const double tw = nowSec();
        worker(1);
        R.t_zg_worker2 = nowSec() - tw;
      }
    });
    const double ts = nowSec();
    worker(0);
    R.t_zg_tree = nowSec() - ts;
    treeDone.store(true);
    altAbort.store(true);
    pt.join();
    altAbort.store(false);
    if (R.zg_gate.empty()) R.zg_gate = A.G ? "on" : "not-reached";
    R.zg_end = proofClosed.load() ? "proof" : A.stage >= 9 ? "exhausted" : remaining() <= 0 ? "timeout" : "tree";
    return proofClosed.load();
  }

  // ------------------------------------------------------------ exchange reductions at σ = 0 (Xred.h, XCheck.h)
  struct X23 {
    std::string status = "off";      // off | n/a (σ != 0 at the root) | ran | inner (the solve of a reduced instance)
    XredResult X;
    std::string decided = "-", verdict = "-", xcheck = "-", xcheckWhy, innerClosedBy = "-", innerCert = "-", innerStatus = "-";
    long long dfsNodes = -1;
    int dfsCapped = 0;               // the DFS hit xred_dfs_s / xred_dfs_nodes (the residual then goes to the solver)
    long long sNodes = -1, sMemo = 0, sRules = 0, sBlk = 0, sBlk1 = 0, sBlk2 = 0, sMrv = 0, sBlkCap = 0;
    double tsFix = 0, tsBlk = 0, tsMrv = 0;
    // tools-after-portfolio: the slices (budgets), the late slice's outcome
    double slice0Budget = -1, lateBudget = 0, tLate = 0;
    bool lateArmed = false;
    std::string lateStatus = "-", lateTrace;
    long long lateNodes = -1;
    std::vector<std::vector<XItem>> lateBins;   // xsearch: nodes, memo hits, rules applied inside, depth, time, cap
    int sDepth = 0, sCapped = 0;
    double tSearch = 0;
    std::string sCap = "-";
    double tDfs = 0, tInner = 0, tXcheck = 0;
    long fixedBins = 0, resid = -1, residTypes = -1, innerNodes = -1;
    int64_t Lres = 0;               // L - the presolve's bins
    bool tailDone = false;
    bool xcheckFail = false;        // the in-run xcheck failed (xcheck_gate: the run cannot report optimal)
    // node mode (σ = 0 tree nodes): runs, prunes (X0), nodes with fixings, fixed bins, merges, false zeros / ones, time
    long nodeRuns = 0, nodePrunes = 0, nodeFixNodes = 0, nodeFixedBins = 0, nodeX3 = 0, nodeFalse = 0, nodeCapped = 0;
    double tNodes = 0;
  } x23;
  std::shared_ptr<XredSink> xsink;
  // the backdoor's outcome (bp.csv bd_* columns) and the early portfolio path
  struct X24 {
    bool ran = false;
    BackdoorResult B;
    double budget = -1;
    std::string pfPath = "-";   // pf_sigma0_first: early (FFD / BFD at σ = 0: presolve, slice 0, backdoor first) | full (the usual order)
    double tPfRest = -1;         // the rest of the portfolio after the early path (s)
  } x24;

  static std::string xitemsLine(const std::vector<XItem> &v) {   // "w:typesxM" by class, in the given order
    std::map<std::string, long> cnt;
    std::vector<std::string> order;
    for (const auto &it : v) {
      const std::string k = xitemStr(it);
      if (!cnt.count(k)) order.push_back(k);
      ++cnt[k];
    }
    std::string s;
    for (const auto &k : order) s += " " + k + "x" + std::to_string(cnt[k]);
    return s;
  }
  static std::string xbinLine(const std::vector<XItem> &b) {
    std::string s = "bin";
    for (const auto &it : b) s += " " + xitemStr(it);
    return s + "\n";
  }
  // a bin of items -> the dense pattern over this instance's types
  std::vector<int32_t> xdense(const std::vector<XItem> &b) const {
    std::vector<int32_t> a(n, 0);
    for (const auto &it : b)
      for (int32_t t : it.types) ++a[static_cast<size_t>(t)];
    return a;
  }
  std::vector<XItem> xitemsOf(const std::vector<int64_t> &rhs) const {
    std::vector<XItem> items;
    for (size_t i = 0; i < n; ++i)
      for (int64_t k = 0; k < rhs[i]; ++k) {
        XItem it;
        it.w = in.w[i];
        it.types = {static_cast<int32_t>(i)};
        items.push_back(std::move(it));
      }
    return items;
  }
  // the log's tail (decision, bins, verdict) and the independent check (not in time_s)
  void xredTail(const std::string &decision, const std::string &verdict, const std::vector<std::vector<XItem>> &bins) {
    if (!xsink || x23.tailDone) return;
    x23.tailDone = true;
    std::string s = "decision " + decision + "\n";
    for (const auto &b : bins) s += xbinLine(b);
    s += "verdict " + verdict + "\n";
    xsink->add(s);
    x23.verdict = verdict;
    const double tc = nowSec();
    const XCheckResult C = o.test_xcheck_corrupt ? xcheckText(xsink->text + "bogus line (test_xcheck_corrupt)\n", in) : xcheckText(xsink->text, in);
    x23.tXcheck = nowSec() - tc;
    x23.xcheck = C.pass ? "pass" : "fail";
    x23.xcheckWhy = C.why;
    if (!C.pass) std::fprintf(stderr, "XCHECK FAIL %s: %s\n", in.name.c_str(), C.why.c_str());
    if (!C.pass) x23.xcheckFail = true;   // with xcheck_gate the run is not certified (finish)
    if (!o.xred_log.empty()) {
      if (FILE *f = std::fopen((o.xred_log + "/xred_" + in.name + ".log").c_str(), "w")) {
        std::fwrite(xsink->text.data(), 1, xsink->text.size(), f);
        std::fclose(f);
      }
    }
  }
  void fill23() {
    auto &X = R.x21;
    X["xred"] = o.xred;
    X["xred_status"] = x23.status;
    const XredResult &Q = x23.X;
    const bool ran = x23.status == "ran";
    X["xred_rules_x0"] = ran ? std::to_string(Q.x0) : "";
    X["xred_rules_x1"] = ran ? std::to_string(Q.x1) : "";
    X["xred_rules_x2"] = ran ? std::to_string(Q.x2) : "";
    X["xred_rules_x2q3"] = ran ? std::to_string(Q.x2q3) : "";
    X["xred_rules_x3"] = ran ? std::to_string(Q.x3) : "";
    X["xred_rules_x4"] = ran ? std::to_string(Q.x4) : "";
    X["xred_false_zeros"] = ran ? std::to_string(Q.false_zeros) : "";
    X["xred_false_ones"] = ran ? std::to_string(Q.false_ones) : "";
    X["xred_exact_dps"] = ran ? std::to_string(Q.exact_dps) : "";
    X["xred_fixed_bins"] = ran ? std::to_string(x23.fixedBins) : "";
    X["xred_residual"] = ran ? std::to_string(x23.resid) : "";
    X["xred_residual_types"] = ran ? std::to_string(x23.residTypes) : "";
    X["xred_verdict"] = x23.verdict;
    X["xred_decided_by"] = x23.decided;
    X["xred_dfs_nodes"] = x23.dfsNodes >= 0 ? std::to_string(x23.dfsNodes) : "";
    X["xred_dfs_capped"] = ran ? std::to_string(x23.dfsCapped) : "";
    X["xsearch"] = o.xsearch ? "on" : "off";
    X["xsearch_nodes"] = x23.sNodes >= 0 ? std::to_string(x23.sNodes) : "";
    X["xsearch_memo"] = x23.sNodes >= 0 ? std::to_string(x23.sMemo) : "";
    X["xsearch_rules"] = x23.sNodes >= 0 ? std::to_string(x23.sRules) : "";
    X["xsearch_depth"] = x23.sNodes >= 0 ? std::to_string(x23.sDepth) : "";
    X["xsearch_s"] = x23.sNodes >= 0 ? f6(x23.tSearch) : "";
    X["xsearch_cap"] = x23.sNodes >= 0 ? x23.sCap : "";
    X["xsearch_capped"] = x23.sNodes >= 0 ? std::to_string(x23.sCapped) : "";
    X["xsearch_blocker"] = o.xsearch_blocker ? "on" : "off";
    X["xsearch_slice0_budget"] = x23.slice0Budget >= 0 ? f6(x23.slice0Budget) : "";
    X["xsearch_late_budget"] = x23.slice0Budget >= 0 ? f6(x23.lateBudget) : "";
    X["xsearch_late_status"] = x23.lateStatus;
    X["xsearch_late_nodes"] = x23.lateNodes >= 0 ? std::to_string(x23.lateNodes) : "";
    X["xsearch_late_s"] = x23.lateNodes >= 0 ? f6(x23.tLate) : "";
    X["xsearch_blocker_branches"] = x23.sNodes >= 0 ? std::to_string(x23.sBlk) : "";
    X["xsearch_blocker1"] = x23.sNodes >= 0 ? std::to_string(x23.sBlk1) : "";
    X["xsearch_blocker2"] = x23.sNodes >= 0 ? std::to_string(x23.sBlk2) : "";
    X["xsearch_mrv_branches"] = x23.sNodes >= 0 ? std::to_string(x23.sMrv) : "";
    X["xsearch_blocker_capped"] = x23.sNodes >= 0 ? std::to_string(x23.sBlkCap) : "";
    X["t_xsearch_fix_s"] = x23.sNodes >= 0 ? f6(x23.tsFix) : "";
    X["t_xsearch_blocker_s"] = x23.sNodes >= 0 ? f6(x23.tsBlk) : "";
    X["t_xsearch_mrv_s"] = x23.sNodes >= 0 ? f6(x23.tsMrv) : "";
    X["xred_s"] = ran ? f6(Q.t) : "";
    X["xred_t_dfs_s"] = ran ? f6(x23.tDfs) : "";
    X["xred_work"] = ran ? std::to_string(Q.work) : "";
    X["xred_cap"] = ran ? Q.cap : "";
    X["xred_inner_status"] = x23.innerStatus;
    X["xred_inner_closed_by"] = x23.innerClosedBy;
    X["xred_inner_cert"] = x23.innerCert;
    X["xred_inner_nodes"] = x23.innerNodes >= 0 ? std::to_string(x23.innerNodes) : "";
    X["xred_t_inner_s"] = ran ? f6(x23.tInner) : "";
    X["xcheck"] = x23.xcheck;
    X["xcheck_why"] = x23.xcheckWhy.empty() ? "" : x23.xcheckWhy;
    X["t_xcheck_s"] = x23.xcheck != "-" ? f6(x23.tXcheck) : "";
    std::lock_guard<std::mutex> lk(statMu);
    X["xred_node_runs"] = std::to_string(x23.nodeRuns);
    X["xred_node_prunes"] = std::to_string(x23.nodePrunes);
    X["xred_node_fix_nodes"] = std::to_string(x23.nodeFixNodes);
    X["xred_node_fixed_bins"] = std::to_string(x23.nodeFixedBins);
    X["xred_node_x3"] = std::to_string(x23.nodeX3);
    X["xred_node_false"] = std::to_string(x23.nodeFalse);
    X["xred_node_capped"] = std::to_string(x23.nodeCapped);
    X["t_xred_nodes_s"] = f6(x23.tNodes);
    X["price_k_dive"] = std::to_string(o.price_k_dive);
  }

  // tools-after-portfolio: the late xsearch slice on the root residual (the rest of xsearch_s; a deterministic restart of slice 0's search). Returns 1 found,
  // 2 infeasible (trace kept for the log), 0 capped
  int lateSearch(const std::vector<XItem> &resid, int64_t Lres) {
    XsearchOptions so;
    so.time = std::max(0.01, std::min(x23.lateBudget, remaining()));
    so.nodes = o.xsearch_nodes;
    so.blocker = o.xsearch_blocker;
    so.work = static_cast<long long>(o.xred_work);
    const XsearchResult Sx = xsearch(resid, M1, Lres, so);
    x23.lateArmed = false;
    x23.lateNodes = Sx.nodes;
    x23.tLate = Sx.t;
    x23.lateStatus = Sx.status;
    if (Sx.status == "found") { x23.lateBins = Sx.bins; return 1; }
    if (Sx.status == "infeasible") {
      for (const auto &l : Sx.trace) x23.lateTrace += l + "\n";
      return 2;
    }
    if (xsink) xsink->add("note xsearch capped " + Sx.cap + " nodes " + std::to_string(Sx.nodes) + " t " + f6(Sx.t) + " (late slice)\n");
    return 0;
  }

  // backdoor peeling (Backdoor.h) on the presolve's residual; true: a perfect packing of the residual (its bins in bins, over the
  // residual's items; the caller expands them with the presolve's bins and checks the packing bin by bin)
  static std::string jl(const std::vector<int64_t> &v) { std::string s; for (int64_t x : v) s += (s.empty() ? "" : " ") + std::to_string(x); return s; }
  template <class T> static std::string jlv(const std::vector<T> &v) { std::string s; for (const auto &x : v) s += (s.empty() ? "" : " ") + std::to_string(x); return s; }
  bool backdoorRoot(const std::vector<XItem> &resid, int64_t Lres, std::vector<std::vector<XItem>> &bins) {
    BackdoorOptions bo;
    const double budget = o.bd_s >= 0 ? o.bd_s : std::min(30.0, 0.05 * o.time_limit);
    bo.time = std::max(0.01, std::min(budget, remaining()));
    bo.kernel = o.bd_kernel;
    bo.beam = o.bd_beam;
    bo.maxD = o.bd_maxD;
    bo.maxconf = o.bd_maxconf;
    bo.maxcand = o.bd_maxcand;
    bo.rollout = o.bd_rollout;
    bo.rollout_k = o.bd_rollout_k;
    bo.rollout_depth = o.bd_rollout_depth;
    bo.rollout_singles = o.bd_rollout_singles;
    bo.finish_s = o.bd_finish_s;
    bo.verbose = !o.bd_log.empty();
    x24.ran = true;
    x24.budget = bo.time;
    x24.B = backdoorRun(resid, M1, Lres, bo);
    const BackdoorResult &B = x24.B;
    if (xsink)
      xsink->add("note backdoor " + B.status + " D " + (B.D.empty() ? "-" : jl(B.D)) + " depth " + std::to_string(B.depth) + " ranks " +
                 (B.ranks.empty() ? "-" : jlv(B.ranks)) + " evals " + std::to_string(B.evals) + " nodes " + std::to_string(B.nodes) + " t " + f6(B.t) + "\n");
    if (o.log >= 1)
      std::fprintf(stderr, "bp %s: backdoor %s D {%s} depth %ld ranks {%s} evals %ld nodes %ld rollouts %ld residual %ld %.3f s (budget %.3g s)\n",
                   in.name.c_str(), B.status.c_str(), jl(B.D).c_str(), B.depth, jlv(B.ranks).c_str(), B.evals, B.nodes, B.rollouts, B.resid, B.t, bo.time);
    if (!o.bd_log.empty())
      if (FILE *f = std::fopen((o.bd_log + "/bd_" + in.name + ".txt").c_str(), "w")) {
        std::fprintf(f, "instance %s status %s D %s depth %ld ranks %s scores %s runner_up %s step_bins %s evals %ld nodes %ld rollouts %ld t %.4f\n",
                     in.name.c_str(), B.status.c_str(), jl(B.D).c_str(), B.depth, jlv(B.ranks).c_str(), jlv(B.scores).c_str(), jlv(B.runner_up).c_str(),
                     jlv(B.step_bins).c_str(), B.evals, B.nodes, B.rollouts, B.t);
        for (const auto &l : B.lines) std::fprintf(f, "%s\n", l.c_str());
        std::fprintf(f, "root H,conf,score,rollout,rank\n");
        for (const auto &c : B.root) std::fprintf(f, "root %s,%ld,%ld,%ld,%d\n", jl(c.H).c_str(), c.conf, c.score, c.rollout, c.rank);
        std::fclose(f);
      }
    if (B.status != "found") return false;
    bins = B.bins;
    return true;
  }
  void fill24() {
    auto &X = R.x21;
    X["bd"] = o.bd_only ? "only" : o.bd;
    X["pf_sigma0_first"] = o.pf_sigma0_first ? "on" : "off";
    X["pf_path"] = x24.pfPath;
    X["t_pf_rest_s"] = x24.tPfRest >= 0 ? f6(x24.tPfRest) : "";
    if (!x24.ran) { X["bd_status"] = o.bd == "on" || o.bd_only ? "not-run" : ""; return; }
    const BackdoorResult &B = x24.B;
    X["bd_status"] = B.status;
    X["bd_budget_s"] = f6(x24.budget);
    X["bd_s"] = f6(B.t);
    X["bd_D"] = jl(B.D);
    X["bd_D_size"] = B.status == "found" ? std::to_string(B.D.size()) : "";
    X["bd_depth"] = std::to_string(B.depth);
    X["bd_ranks"] = jlv(B.ranks);
    X["bd_scores"] = jlv(B.scores);
    X["bd_runner_up"] = jlv(B.runner_up);
    X["bd_step_bins"] = jlv(B.step_bins);
    X["bd_evals"] = std::to_string(B.evals);
    X["bd_nodes"] = std::to_string(B.nodes);
    X["bd_rollouts"] = std::to_string(B.rollouts);
    X["bd_rollout_evals"] = std::to_string(B.rollout_evals);
    X["bd_finishes"] = std::to_string(B.finishes);
    X["bd_cache_hits"] = std::to_string(B.cache_hits);
    X["bd_resid"] = std::to_string(B.resid);
    X["bd_xs_nodes"] = std::to_string(B.xs_nodes);
    X["bd_base_bins"] = std::to_string(B.base_bins);
    X["bd_exempt_max"] = std::to_string(B.exempt_max);
    X["bd_false_zeros"] = std::to_string(B.false_zeros);
    X["bd_false_ones"] = std::to_string(B.false_ones);
    X["bd_exact_dps"] = std::to_string(B.exact_dps);
    X["bd_rules_x1"] = std::to_string(B.rules_x1);
    X["bd_rules_x2"] = std::to_string(B.rules_x2);
    X["bd_rules_u"] = std::to_string(B.rules_u);
    X["bd_exempts"] = std::to_string(B.exempts);
    X["bd_rejects"] = std::to_string(B.rejects);
    long best = -1, second = -1, scored = 0;
    for (const auto &c : B.root) {
      if (c.score < 0) continue;
      ++scored;
      if (c.score > best) { second = best; best = c.score; }
      else if (c.score > second) second = c.score;
    }
    X["bd_root_cands"] = std::to_string(B.root.size());
    X["bd_root_scored"] = std::to_string(scored);
    X["bd_root_best"] = std::to_string(best);
    X["bd_root_second"] = std::to_string(second);
    X["bd_t_children_s"] = f6(B.t_children);
    X["bd_t_score_s"] = f6(B.t_score);
    X["bd_t_rollout_s"] = f6(B.t_rollout);
    X["bd_t_finish_s"] = f6(B.t_finish);
  }

  // the root presolve (after the portfolio). Returns true when the run has ended (decided, xred_only, or the reduced instance solved).
  bool xredRoot() {   // tools-after-portfolio's presolve; part A (presolve, slice 0, the backdoor), then part B (the reduced instance)
    const int r = xredRootA();
    if (r != 0) return r == 1;
    return xredRootB();
  }
  // part A: 1 = the run has ended, -1 = nothing to do (σ != 0 / not run: the run goes on), 0 = open (part B follows)
  int xredRootA() {
    const int64_t W = in.totalWeight();
    const bool s0 = M1 > 0 && D.ub > 0 && static_cast<i128>(M1) * (D.ub - 1) == static_cast<i128>(W);
    x23.status = s0 ? "ran" : "n/a";
    if (!s0) {
      if (xsink) xsink->add("xred 1\ninstance " + in.name + "\nroot n/a\n");
      if (o.xred_only || o.bd_only) {   // no presolve; the root's bound closure as in a full run (σ < 0: UB optimal, Theorem 6) — fix of E1's first run
        seedIncumbent();
        R.init = D;
        R.ub_root_portfolio = D.ub;
        R.lb_root = std::max(D.l1, D.l2);
        if (M1 > 0) R.lb_root = std::max<int64_t>(R.lb_root, static_cast<int64_t>((W + M1 - 1) / M1));
        if (ub.load() > 0 && R.lb_root >= ub.load()) {
          R.root_closed = true;
          R.root_closed_by = "bound";
          R.ub_root = ub.load();
          finish("optimal", ub.load());
        } else {
          finish("xred-n/a", R.lb_root);
        }
        return 1;
      }
      return -1;
    }
    seedIncumbent();
    R.init = D;
    R.ub_root_portfolio = D.ub;
    const int64_t L = D.ub - 1;
    const std::vector<XItem> items = xitemsOf(std::vector<int64_t>(in.d.begin(), in.d.end()));
    XredOptions xo;
    xo.work = static_cast<long long>(o.xred_work);
    xo.time = std::max(0.01, std::min(o.xred_s >= 0 ? o.xred_s : std::min(60.0, 0.1 * o.time_limit), remaining()));
    x23.X = xredRun(items, M1, L, xo);
    const XredResult &Q = x23.X;
    if (!xsink) xsink = std::make_shared<XredSink>();
    {
      std::string s = "xred 1\ninstance " + in.name + "\nC " + std::to_string(M1) + " L " + std::to_string(L) + "\nitems" + xitemsLine(items) + "\n";
      for (const auto &l : Q.lines) s += l + "\n";
      s += "end " + Q.cap + " work " + std::to_string(Q.work) + "\nresidual " + std::to_string(Q.residual.size()) + xitemsLine(Q.residual) + "\n";
      xsink->add(s);
    }
    x23.fixedBins = static_cast<long>(Q.fixed.size());
    if (o.xsearch_diag) {   // E1d: the large items (2 w >= M1) at the root; the presolve's triplets and bins holding a large item
      long large = 0, tri = 0, lf = 0;
      for (const auto &it : items) large += 2 * it.w >= M1;
      for (const auto &b : Q.fixed) {
        tri += b.size() == 3;
        for (const auto &x : b) if (2 * x.w >= M1) { ++lf; break; }
      }
      R.x21["xd_large_root"] = std::to_string(large);
      R.x21["xd_pre_tri"] = std::to_string(tri);
      R.x21["xd_pre_large_fixed"] = std::to_string(lf);
    }
    x23.resid = static_cast<long>(Q.residual.size());
    {
      std::set<int64_t> tw;
      for (const auto &it : Q.residual) tw.insert(it.w);
      x23.residTypes = static_cast<long>(tw.size());
    }
    const int64_t Lres = L - static_cast<int64_t>(Q.fixed.size());
    x23.Lres = Lres;
    if (o.log >= 1)
      std::fprintf(stderr, "bp %s: xred x0 %ld x1 %ld x2 %ld+%ld x3 %ld x4 %ld false %ld/%ld residual %zu (%lld bins) cap %s %.3f s\n", in.name.c_str(), Q.x0, Q.x1,
                   Q.x2, Q.x2q3, Q.x3, Q.x4, Q.false_zeros, Q.false_ones, Q.residual.size(), (long long) Lres, Q.cap.c_str(), Q.t);
    R.lb_root = std::max<int64_t>(std::max(D.l1, D.l2), L);
    auto closeNo = [&](const std::string &by) {   // no perfect packing: z* = L + 1 = UB
      R.lb_root = D.ub;
      R.root_closed = true;
      R.root_closed_by = "xred-" + by;
      R.root_cert = "xred";
      R.ub_root = ub.load();
      lbEvent(D.ub, "xred");
      finish("optimal", ub.load());
    };
    auto closeYes = [&](const std::string &by, const std::vector<std::vector<XItem>> &resBins) {   // a perfect packing: z* = L
      Bins b;
      for (const auto &f : Q.fixed) b.push_back(xdense(f));
      for (const auto &f : resBins) b.push_back(xdense(f));
      tryIncumbent(b, "xred");   // validSolution: checked bin by bin (abort if not a packing)
      R.root_closed = true;
      R.root_closed_by = "xred-" + by;
      R.root_cert = "xred";
      R.ub_root = ub.load();
      finish("optimal", ub.load());
    };
    if (Q.verdict == "nopacking") {
      x23.decided = "x0";
      xredTail("x0", "nopacking", {});
      closeNo("x0");
      return 1;
    }
    if (Q.cap == "bad" || Q.cap == "size") {   // not run (cannot happen at σ = 0 below the size cap)
      xredTail("none", "open", {});
      if (o.xred_only || o.bd_only) { finish("xred-open", R.lb_root); return 1; }
      return -1;
    }
    if (Q.residual.empty()) {
      x23.decided = "empty";
      xredTail("empty", "packing", {});
      closeYes("empty", {});
      return 1;
    }
    if (o.bd_only) {   // E1: the backdoor alone (no xsearch)
    } else if (o.xsearch) {   // the complete search with the reductions at every node (any residual size)
      XsearchOptions so;
      const double cap = o.xsearch_s < 0 ? std::min(60.0, 0.1 * o.time_limit) : o.xsearch_s;
      const double s0 = o.xsearch_slice0 > 0 ? std::min(o.xsearch_slice0, cap) : cap;   // tools-after-portfolio: slice 0 (the rest after the root phase)
      x23.slice0Budget = s0;
      x23.lateBudget = cap - s0;
      so.time = std::max(0.01, std::min(s0, remaining()));
      so.nodes = o.xsearch_nodes;
      so.blocker = o.xsearch_blocker;
      so.diag = o.xsearch_diag;
      so.work = static_cast<long long>(o.xred_work);
      const XsearchResult Sx = xsearch(Q.residual, M1, Lres, so);
      x23.sNodes = Sx.nodes;
      x23.sMemo = Sx.memo_hits;
      x23.sDepth = Sx.max_depth;
      x23.sRules = Sx.rules;
      x23.tSearch = Sx.t;
      x23.sCap = Sx.cap;
      x23.sBlk = Sx.blocker_branches;
      x23.sBlk1 = Sx.blocker1;
      x23.sBlk2 = Sx.blocker2;
      x23.sMrv = Sx.mrv_branches;
      x23.sBlkCap = Sx.blocker_work_capped;
      x23.tsFix = Sx.t_fix;
      x23.tsBlk = Sx.t_blocker;
      x23.tsMrv = Sx.t_mrv;
      if (o.xsearch_diag) {   // E1d
        auto &X = R.x21;
        X["xd_depth"] = std::to_string(Sx.d_depth);
        X["xd_end"] = Sx.d_end;
        X["xd_end_detail"] = Sx.d_detail;
        std::string st;
        for (const auto &v : Sx.d_steps) st += (st.empty() ? "" : " ") + v;
        X["xd_steps"] = st;
        X["xd_blocker_steps"] = std::to_string(Sx.d_steps.size());
        X["xd_tri"] = std::to_string(Sx.d_tri);
        X["xd_large_fixed"] = std::to_string(Sx.d_large_fixed);
        X["xd_res_size"] = std::to_string(Sx.d_res_size);
        X["xd_res_large"] = std::to_string(Sx.d_res_large);
        auto v = Sx.d_res_large_counts;
        std::stable_sort(v.begin(), v.end(), [](const std::pair<int64_t, double> &a, const std::pair<int64_t, double> &b) { return a.second < b.second; });
        std::string lc;
        for (const auto &p : v) { char b[64]; std::snprintf(b, sizeof b, "%lld:%.3g", (long long) p.first, p.second); lc += (lc.empty() ? "" : " ") + std::string(b); }
        X["xd_res_large_counts"] = lc;   // every large item left: weight:completions, fewest first
      }
      x23.decided = "xsearch";
      if (Sx.status == "found") {
        xredTail("xsearch found nodes " + std::to_string(Sx.nodes), "packing", Sx.bins);
        closeYes("xsearch", Sx.bins);
        return 1;
      }
      if (Sx.status == "infeasible") {
        std::string tr;
        for (const auto &l : Sx.trace) tr += l + "\n";
        xsink->add(tr);
        xredTail("xsearch infeasible nodes " + std::to_string(Sx.nodes), "nopacking", {});   // certified only if xcheck reproduces it
        closeNo("xsearch");
        return 1;
      }
      if (remaining() <= 0.01) {
        xredTail("xsearch limit nodes " + std::to_string(Sx.nodes), "open", {});
        finish("timeout", R.lb_root);
        return 1;
      }
      x23.decided = "-";
      x23.sCapped = 1;
      xsink->add("note xsearch capped " + Sx.cap + " nodes " + std::to_string(Sx.nodes) + " t " + f6(Sx.t) + (o.xsearch_slice0 > 0 ? " (slice 0)" : "") + "\n");
      if (o.xsearch_slice0 > 0 && x23.lateBudget > 0 && Sx.cap == "time") x23.lateArmed = true;   // the late slice after the root phase
      if (o.log >= 1) std::fprintf(stderr, "bp %s: xsearch capped (%s, %lld nodes, %.2f s)\n", in.name.c_str(), Sx.cap.c_str(), Sx.nodes, Sx.t);
    } else if (static_cast<long>(Q.residual.size()) <= o.xred_kernel) {
      const double cap = o.xred_dfs_s < 0 ? std::min(30.0, 0.05 * o.time_limit) : o.xred_dfs_s;   // 0: no cap
      const double left = std::max(0.01, remaining());
      const XredDecision Dc = xredDecide(Q.residual, M1, Lres, cap > 0 ? std::min(cap, left) : left, o.xred_dfs_nodes);
      x23.dfsNodes = Dc.nodes;
      x23.tDfs = Dc.t;
      x23.decided = "dfs";
      if (Dc.status == "found") {
        xredTail("dfs found nodes " + std::to_string(Dc.nodes), "packing", Dc.bins);
        closeYes("dfs", Dc.bins);
        return 1;
      }
      if (Dc.status == "infeasible") {
        xredTail("dfs infeasible nodes " + std::to_string(Dc.nodes), "nopacking", {});
        closeNo("dfs");
        return 1;
      }
      if (remaining() <= 0.01) {   // the run's own limit
        xredTail("dfs limit nodes " + std::to_string(Dc.nodes), "open", {});
        finish("timeout", R.lb_root);
        return 1;
      }
      // the cap fired: the residual stays undecided; the solver runs on the reduced instance as for |R| > xred_kernel (below)
      x23.dfsCapped = 1;
      x23.decided = "-";
      xsink->add("note dfs capped nodes " + std::to_string(Dc.nodes) + " t " + f6(Dc.t) + "\n");
      if (o.log >= 1) std::fprintf(stderr, "bp %s: xred DFS capped (%lld nodes, %.2f s)\n", in.name.c_str(), Dc.nodes, Dc.t);
    }
    // backdoor peeling on the residual (the presolve and xsearch's slice 0 left the instance open)
    if (o.bd == "on" || o.bd_only) {
      std::vector<std::vector<XItem>> bb;
      if (remaining() > 0.01 && backdoorRoot(Q.residual, Lres, bb)) {
        x23.decided = "backdoor";
        xredTail("backdoor found nodes " + std::to_string(x24.B.nodes), "packing", bb);
        closeYes("backdoor", bb);
        return 1;
      }
      if (o.bd_only || remaining() <= 0.01) {
        xredTail("none", "open", {});
        finish(o.bd_only ? "bd-open" : "timeout", R.lb_root);
        return 1;
      }
    }
    return 0;
  }
  // part B: the reduced instance (tools-after-portfolio)
  bool xredRootB() {
    const XredResult &Q = x23.X;
    const int64_t Lres = x23.Lres;
    if (o.xred_only) {
      xredTail("none", "open", {});
      finish("xred-open", R.lb_root);
      return true;
    }
    if (!Q.changed()) return false;   // nothing reduced: the run goes on as without the presolve (tail at finish; the late slice in run())
    // the reduced instance: the residual's distinct weights, L - fixed bins of load M1; solved by the same configuration
    Instance red;
    red.name = in.name;
    red.path = in.path;
    red.cls = in.cls;
    red.c = M1;
    std::map<int64_t, std::vector<const XItem *>, std::greater<int64_t>> byW;
    for (const auto &it : Q.residual) byW[it.w].push_back(&it);
    for (const auto &kv : byW) { red.w.push_back(kv.first); red.d.push_back(static_cast<int64_t>(kv.second.size())); }
    BpOptions o2 = oIn;
    o2.xred_inner = true;
    o2.xred_only = false;
    o2.xred_sink = xsink;
    o2.time_limit = std::max(0.01, remaining());
    if (x23.lateArmed)   // tools-after-portfolio: the inner solve calls back when its root phase ends open at σ = 0; the search runs here, on Q.residual
      o2.xsearch_late_fn = [this, &Q, Lres](std::vector<std::vector<int64_t>> &bw) -> int {
        const int r = lateSearch(Q.residual, Lres);
        if (r == 1)
          for (const auto &b : x23.lateBins) { std::vector<int64_t> v; for (const auto &it : b) v.push_back(it.w); bw.push_back(v); }
        return r;
      };
    for (FILE **f : {&cutsF, &eventsF, &itersF, &csv, &fixCsv}) if (*f) { std::fclose(*f); *f = nullptr; }   // the reduced solve writes them
    const double ti = nowSec();
    BpResult r2 = solve(red, o2);
    x23.tInner = nowSec() - ti;
    x23.innerStatus = r2.status;
    x23.innerClosedBy = r2.root_closed ? (r2.root_closed_by.empty() ? "root" : r2.root_closed_by) : (r2.status == "optimal" ? "tree" : "-");
    x23.innerCert = r2.root_cert.empty() ? "-" : r2.root_cert;
    x23.innerNodes = r2.nodes;
    x23.decided = "solver";
    // the outer columns (portfolio, W, M1, σ0 ...) from this solver, the search columns from the reduced solve
    const bool packing = x23.lateStatus == "found" || (r2.status == "optimal" && r2.ub == Lres && !r2.solution.empty());
    const bool nopack = !packing && r2.lb >= Lres + 1;
    std::vector<std::vector<XItem>> resBins;
    if (x23.lateStatus == "found" || x23.lateStatus == "infeasible") {   // tools-after-portfolio: the late slice decided inside the reduced solve
      if (x23.lateStatus == "infeasible") xsink->add(x23.lateTrace);
      xredTail("xsearch " + x23.lateStatus + " nodes " + std::to_string(x23.lateNodes) + " (late slice)", x23.lateStatus == "found" ? "packing" : "nopacking",
               x23.lateStatus == "found" ? x23.lateBins : std::vector<std::vector<XItem>>());
      x23.decided = "xsearch-late";
    }
    if (packing && x23.lateStatus == "found") resBins = x23.lateBins;   // tools-after-portfolio: the late slice's packing (over the original types)
    else if (packing) {
      std::vector<size_t> next(red.n(), 0);
      for (const auto &b : r2.solution) {
        std::vector<XItem> bin;
        for (size_t k = 0; k < red.n(); ++k)
          for (int32_t c = 0; c < b[k]; ++c) bin.push_back(*byW[red.w[k]][next[k]++]);
        resBins.push_back(std::move(bin));
      }
      if (x23.lateStatus != "found") xredTail("solver packing status " + r2.status + " ub " + std::to_string(r2.ub), "packing", resBins);
    } else if (nopack) {
      xredTail("solver nopacking status " + r2.status + " lb " + std::to_string(r2.lb) + " closed_by " + x23.innerClosedBy + " cert " + x23.innerCert, "nopacking", {});
    } else {
      xredTail("solver open status " + r2.status + " lb " + std::to_string(r2.lb) + " ub " + std::to_string(r2.ub), "open", {});
    }
    std::string st = packing || nopack ? "optimal" : r2.status;
    if (packing) {
      Bins b;
      for (const auto &f : Q.fixed) b.push_back(xdense(f));
      for (const auto &f : resBins) b.push_back(xdense(f));
      tryIncumbent(b, "xred-solver");
    }
    R.root_closed = packing || nopack;
    R.root_closed_by = packing || nopack ? (x23.decided == "xsearch-late" ? "xred-xsearch-late" : "xred-solver") : "";
    R.root_cert = packing || nopack ? "xred" : "";
    R.ub_root = ub.load();
    if (nopack) R.lb_root = D.ub;
    finish(st, nopack ? D.ub : R.lb_root);   // the outer row (status, UB, LB, solution, fill21 / fill22 / fill23)
    BpResult outer = std::move(R);
    R = std::move(r2);
    // keep the outer identity and outcome; the search statistics (nodes, CG, certificates, nodes_hash, theorems) are the reduced solve's
    R.status = outer.status;
    R.ub = outer.ub;
    R.lb = outer.lb;
    R.solution = outer.solution;
    R.solution_valid = outer.solution_valid;
    R.time = elapsed();
    R.init = outer.init;
    R.ub_root_portfolio = outer.ub_root_portfolio;
    R.lb_root = outer.lb_root;
    R.ub_root = outer.ub_root;
    R.root_closed = outer.root_closed;
    R.root_closed_by = outer.root_closed_by;
    R.root_cert = outer.root_cert;
    R.preset_branch = outer.preset_branch;
    // fix: the root-LP data the post-solve passes read (ensemble, theorem pass) is over the reduced instance's
    // types; the passes run with the original instance, so the outer's (no root LP) is kept
    R.z_lp_root = outer.z_lp_root;
    R.root_support = outer.root_support;
    R.root_lam = outer.root_lam;
    R.pi_star = outer.pi_star;
    R.pi_iter = outer.pi_iter;
    R.pi_iter_at = outer.pi_iter_at;
    R.x21["xred_reduced_root"] = "1";   // the bp.csv root columns (z_root, root_iters, ...) describe the reduced instance's root
    for (const char *k : {"W", "M1", "z0", "sigma0", "gap0", "pf_attainer", "pf_attain_set", "pf_skipped", "pf_closed", "irup", "t_proof_s", "inc_who",
                          "inc_source", "t_inc_s"})
      R.x21[k] = outer.x21[k];
    for (const auto &kv : outer.x21)   // the root presolve's columns (the node-mode counters stay the reduced solve's)
      if ((kv.first.rfind("xred", 0) == 0 && kv.first.rfind("xred_node", 0) != 0) || kv.first.rfind("xcheck", 0) == 0 || kv.first.rfind("xsearch", 0) == 0 ||
          kv.first == "t_xcheck_s" || kv.first == "bd" || kv.first.rfind("bd_", 0) == 0 || kv.first == "pf_sigma0_first" || kv.first == "pf_path" ||
          kv.first == "t_pf_rest_s" ||
          kv.first == "price_k_dive")
        R.x21[kv.first] = kv.second;
    return true;
  }

  // node mode: X0, X3, X4 at a σ = 0 tree node (the node's apart rules in the completion tests). Returns 2: no perfect packing (prune),
  // 1: fixed bins added to nd.fixed, 0: nothing
  int nodeXred(Node &nd, const Residual &res, int64_t u) {
    const double t0x = nowSec();
    const int64_t T = u - 1 - res.fixedBins;
    if (T <= 0 || res.remaining <= 0) return 0;
    std::set<std::pair<int, int>> apart;
    std::set<int> noTwo;   // count rows z_i2 <= 0: no bin holds two items of type i
    for (const auto &p : nodePairs(nd)) {
      if (p.sense != 'L' || p.rhs > kFrac) continue;
      if (p.k == 0) apart.insert({std::min(p.i, p.j), std::max(p.i, p.j)});
      else if (p.k == 2) noTwo.insert(p.i);
    }
    const std::function<bool(const XItem &, const XItem &)> forbid = [&](const XItem &a, const XItem &b) {
      for (int32_t x : a.types)
        for (int32_t y : b.types) {
          if (x == y ? noTwo.count(x) > 0 : apart.count({std::min(x, y), std::max(x, y)}) > 0) return true;
        }
      return false;
    };
    XredOptions xo;
    xo.work = static_cast<long long>(o.xred_node_work);
    xo.time = std::max(0.01, std::min(10.0, unitLeft()));
    xo.exchange = false;
    const std::vector<XItem> items = xitemsOf(res.rhs);
    const XredResult Q = xredRun(items, M1, T, xo, &forbid);
    int rc = 0;
    if (Q.verdict == "nopacking") rc = 2;
    else if (!Q.fixed.empty()) rc = 1;
    if (rc) {
      std::string s = "node " + std::to_string(nd.id) + " C " + std::to_string(M1) + " L " + std::to_string(T) + "\nitems" + xitemsLine(items) + "\n";
      if (!apart.empty() || !noTwo.empty()) {
        s += "apart";
        for (const auto &a : apart) s += " " + std::to_string(a.first) + "-" + std::to_string(a.second);
        for (int i : noTwo) s += " " + std::to_string(i) + "-" + std::to_string(i);
        s += "\n";
      }
      for (const auto &l : Q.lines) s += l + "\n";
      s += rc == 2 ? "endnode prune\n" : "endnode fixed " + std::to_string(Q.fixed.size()) + "\n";
      xsink->add(s);
      { std::lock_guard<std::mutex> lk(xsink->mu); xsink->nodeBlocks = true; }
    }
    if (rc == 1)
      for (const auto &b : Q.fixed) {
        const int k = pool.insert(xdense(b)).first;
        bool had = false;
        for (auto &f : nd.fixed) if (f.first == k) { ++f.second; had = true; }
        if (!had) nd.fixed.emplace_back(k, 1);
      }
    std::lock_guard<std::mutex> lk(statMu);
    ++x23.nodeRuns;
    if (rc == 2) ++x23.nodePrunes;
    if (rc == 1) { ++x23.nodeFixNodes; x23.nodeFixedBins += static_cast<long>(Q.fixed.size()); }
    x23.nodeX3 += Q.x3;
    x23.nodeFalse += Q.false_zeros + Q.false_ones;
    if (Q.cap != "none") ++x23.nodeCapped;
    x23.tNodes += nowSec() - t0x;
    return rc;
  }

  void run() {
    t0 = nowSec();
    cutNodesOn = o.cut_nodes != "root-lift";   // root-lift enables them only after a lifting root cut loop
    if (!o.nodes_csv.empty()) {
      csv = std::fopen(o.nodes_csv.c_str(), "w");
      if (csv) std::fprintf(csv, "instance,node_id,depth,F_size,cg_iters,fknap_calls,polluted,lb_node,status,pairs,fixed_cols,items_fixed,time_s,warm,"
                                "t_lp_s,t_pricing_s,t_cover_s,t_dives_s,t_enum_kernel_s,t_enum_ip_s,enum_size,enum_verdict,gf_sizes,"
                                "t_node_s,t_cg_s,t_cg_init_s,t_rebuild_s,t_lp_first_s,price_calls,heur_rounds,misprices,cols_added,kernel_calls,"
                                "bb_nodes,window_dp,t_pr_kernel_s,t_pr_window_s,t_pr_fknap_s,t_pr_dpfb_s,t_pr_bb_s,t_pr_graph_s,t_pr_filter_s,"
                                "t_pr_heur_s,t_pr_stab_s,t_pr_pi_s,t_pr_cert_s,cg_status,cuts,primal_run,target_T,it_T,t_at_T_s,iters_after_T,"
                                "z_first_gap,lb_first_gap,z_T_gap,lb_T_gap,z_final_gap,lb_final_gap,"
                                "probe_status,probe_iters,probe_t_s,probe_t_dag_s,probe_z_gap,probe_lb_gap,probe_nubar,probe_bits,"
                                "sg_arcs,sg_compact,t_sg_filter_s,mask_kept,t_mask_s,pricer,pred_sigma_s,pred_window_s,r_win,"
                                "prec,prec_delta0,prec_eps,prec_iters,prec_lp,safeguard_why,"
                                "split_calls,split_maxK,t_split_dp_s,t_split_enum_s,split_enum_nodes,cut_rounds,cut_added,cut_active,cut_lift,cut_outcome,split_capped,lb_capped,split_fb_calls,t_split_fb_s,lb_fallback,below_T,below_T_iters,tmp_deferred,tmp_cols\n");
    }
    if (!o.cuts_csv.empty() && (cutsF = std::fopen(o.cuts_csv.c_str(), "w")))
      std::fprintf(cutsF, "node_id,round,cuts,cuts3,cuts4,cuts5,active,z_rmp,lift,t_sep_s,t_s,outcome,pool,readded,dropped,sep_capped,sep_work,budget_share\n");
    if (!o.events_csv.empty() && (eventsF = std::fopen(o.events_csv.c_str(), "w"))) std::fprintf(eventsF, "t_s,ub,lb,source\n");
    if (!o.root_iters_csv.empty() && (itersF = std::fopen(o.root_iters_csv.c_str(), "w")))
      std::fprintf(itersF, "phase,iter,z_rmp,lb,nu_bar,cols,harvested,pricer,alpha,t_s\n");
    if (!o.fix_csv.empty()) {
      fixCsv = std::fopen(o.fix_csv.c_str(), "w");
      if (fixCsv) std::fprintf(fixCsv, "instance,node_id,depth,round,kind,arcs_before,arcs_after,obj_DS,dpi,beta,rc_max_S,rc_mean_S,S_size,"
                                      "fixlp_status,fixlp_iters,t_fixlp_s,t_graph_s,t_arclp_s,t_ip_s,verdict\n");
    }
    chkHook = checkHook();
    if (o.xred_sink) xsink = o.xred_sink;   // the reduced instance's node blocks go to the outer run's log
    else if (o.xred != "off") xsink = std::make_shared<XredSink>();
    if (o.xred_inner) x23.status = "inner";
    // root: bounds + portfolio (concurrent with the root CG when threads >= 2 and not deterministic)
    std::unique_ptr<cg::AsyncPortfolio> async;
    const int T = o.deterministic ? 1 : std::max(1, o.threads);
    cg::CgOptions rc = o.cg;
    rc.time_limit = std::max(0.01, remaining());
    rc.threads = T;
    rc.deterministic = o.deterministic;
    const cg::CgOptions rcPf = rc;   // the portfolio's options
    auto portfolioChain = [&]() {
      if (rcPf.portfolio == "concurrent" && T >= 2) {
        D = cg::computeInitFfd(in, rcPf.pf_variants);
        async = cg::startPortfolio(in, o.run_limit, T - 1, rcPf.pf_variants);
      } else if (o.pf_skip_ss_c > 0 && static_cast<double>(in.c) > o.pf_skip_ss_c) {   // FFD and BFD only at c > the cap
        D = cg::computeInit(in, o.run_limit, T, "fit", false, true);
        R.pf_c_cap = 1;
        if (o.log >= 1) std::fprintf(stderr, "bp %s: portfolio FFD/BFD only (c %lld > %.6g)\n", in.name.c_str(), (long long) in.c, o.pf_skip_ss_c);
      } else if (o.pf_sigma0) {   // FFD and BFD first; UB = L1 + 1 with σ = 0: the SS variants are skipped
        const int64_t m1p = cg::maxPatternLoad(in);
        D = cg::computeInit(in, o.run_limit, T, "fit", false, true);
        if (m1p > 0 && D.ub > 0 && D.ub == D.l1 + 1 && static_cast<i128>(m1p) * (D.ub - 1) == static_cast<i128>(in.totalWeight())) {
          R.pf_sigma0_skip = 1;
          if (o.log >= 1) std::fprintf(stderr, "bp %s: portfolio FFD/BFD only (UB %lld = L1 + 1, sigma = 0)\n", in.name.c_str(), (long long) D.ub);
        } else {
          D = cg::computeInit(in, o.run_limit, T, rcPf.pf_variants, rcPf.pf_staged, rcPf.pf_stop);
        }
      } else {
        D = cg::computeInit(in, o.run_limit, T, rcPf.pf_variants, rcPf.pf_staged, rcPf.pf_stop);
      }
    };
    // (pf_sigma0_first): FFD and BFD first; at UB = L1 + 1 with σ = 0 the presolve, xsearch's slice 0 and the backdoor run before the
    // rest of the portfolio (below, after the preset's branch)
    bool pfEarly = false;
    if (o.pf_sigma0_first && o.xred != "off" && !o.xred_inner && !(rcPf.portfolio == "concurrent" && T >= 2) && !o.trivial_ub && o.ub_start <= 0 &&
        !o.test_seed_singletons) {
      D = cg::computeInit(in, o.run_limit, T, "fit", false, true);
      const int64_t m1p = cg::maxPatternLoad(in);
      pfEarly = m1p > 0 && D.ub > 0 && D.ub == D.l1 + 1 && static_cast<i128>(m1p) * (D.ub - 1) == static_cast<i128>(in.totalWeight());
      x24.pfPath = pfEarly ? "early" : "full";
      if (o.log >= 1 && pfEarly) std::fprintf(stderr, "bp %s: FFD / BFD at UB %lld = L1 + 1, sigma = 0: presolve, slice 0 and backdoor first\n", in.name.c_str(), (long long) D.ub);
    }
    if (!pfEarly) portfolioChain();
    if (o.trivial_ub) {   // tests: the tree must find the optimum itself
      D.best_bins.clear();
      for (size_t i = 0; i < n; ++i)
        for (int64_t k = 0; k < in.d[i]; ++k) {
          std::vector<int32_t> a(n, 0);
          a[i] = 1;
          D.best_bins.push_back(a);
        }
      D.ub = static_cast<int64_t>(D.best_bins.size());
    }
    if (o.ub_start > 0 && !D.best_bins.empty() && o.ub_start > static_cast<int64_t>(D.best_bins.size())) {   // tests: a worse start
      Bins b = D.best_bins;
      while (static_cast<int64_t>(b.size()) < o.ub_start) {
        bool split = false;
        for (auto &bin : b) {
          int cnt = 0;
          for (int32_t v : bin) cnt += v;
          if (cnt < 2) continue;
          for (size_t i = 0; i < n; ++i)
            if (bin[i] > 0) { --bin[i]; std::vector<int32_t> a(n, 0); a[i] = 1; b.push_back(a); split = true; break; }
          break;
        }
        if (!split) break;
      }
      if (static_cast<int64_t>(b.size()) == o.ub_start) { D.best_bins = b; D.ub = o.ub_start; }
    }
    if (o.test_seed_singletons) {   // tests: CG from singletons and the start packing (no portfolio columns)
      D.patterns.clear();
      for (size_t i = 0; i < n; ++i) { std::vector<int32_t> a(n, 0); a[i] = 1; D.patterns.emplace_back(1u, a); }
      for (const auto &b : D.best_bins) D.patterns.emplace_back(1u, b);
    }
    M1 = cg::maxPatternLoad(in);
    if (o.preset == "sigma-branch" || o.preset == "decision-stop" || o.preset == "split-pricer" || o.preset == "root-cut-loop" || o.preset == "engine-ablation" || o.preset == "engine" || o.preset == "tools-one-slice" || o.preset == "tools-after-portfolio" || o.preset == "default") {   // the one default configuration, decided from the portfolio's UB
      const bool s0 = M1 > 0 && D.ub > 0 && static_cast<i128>(M1) * (D.ub - 1) - static_cast<i128>(in.totalWeight()) == 0;
      const std::vector<std::string> kv0 = {"slack_mode=full", "slack_budget=on", "finish=off", "search=off", "space=full", "cuts=off", "fix=off",
                                            "fix_nodes=off", "gf_root=off", "gf_cuts=off", "cert_sigma0=off", "cover_mode=mip",
                                            o.preset == "split-pricer" || o.preset == "root-cut-loop" || o.preset == "engine-ablation" || o.preset == "engine" || o.preset == "tools-one-slice" || o.preset == "tools-after-portfolio" || o.preset == "default" ? "zg=ip" : "zg=slices", "gip=" + o.preset_gip};
      const std::vector<std::string> kv1 = {"slack_mode=auto", "finish=off", "search=off", "space=full", "cuts=off", "fix=off", "fix_nodes=off",
                                            "gf_root=off", "gf_cuts=off", "cover_mode=lp", "zg=off"};
      for (const auto &kv : s0 ? kv0 : kv1) {
        const size_t eq = kv.find('=');
        if (o.user_keys.count(kv.substr(0, eq))) continue;   // a command-line key wins
        if (!o.set(kv.substr(0, eq), kv.substr(eq + 1))) { std::fprintf(stderr, "FATAL preset rule: option %s\n", kv.c_str()); std::abort(); }
      }
      R.preset_branch = s0 ? "sigma0" : "sigma+";

      const double tl = rc.time_limit;
      const int th = rc.threads;
      const bool det = rc.deterministic;
      rc = o.cg;
      rc.time_limit = tl;
      rc.threads = th;
      rc.deterministic = det;
      if (o.log >= 1) std::fprintf(stderr, "bp %s: preset rule, branch %s (UB %lld)\n", in.name.c_str(), R.preset_branch.c_str(), (long long) D.ub);
    }
    if (pfEarly) {   // the presolve, slice 0 and the backdoor on FFD / BFD's σ = 0; then the rest of the portfolio, only if still open
      const int r = xredRootA();
      if (r == 1) return;
      const double tp = nowSec();
      portfolioChain();
      x24.tPfRest = nowSec() - tp;
      seedIncumbent();
      R.init = D;
      R.ub_root_portfolio = D.ub;
      const bool s0now = M1 > 0 && D.ub > 0 && static_cast<i128>(M1) * (D.ub - 1) == static_cast<i128>(in.totalWeight());
      if (o.log >= 1) std::fprintf(stderr, "bp %s: the rest of the portfolio: UB %lld (%.3f s)%s\n", in.name.c_str(), (long long) D.ub, x24.tPfRest, s0now ? "" : ", sigma != 0");
      if (s0now && r == 0 && xredRootB()) return;   // as tools-after-portfolio after its slice 0 (σ != 0 now: the portfolio found L1, the root closes by bound)
    } else if (o.xred != "off" && !o.xred_inner && !async && xredRoot()) return;   // the σ = 0 presolve (after the portfolio)
    if (o.finish == "graph" && o.gf_root && !async) {   // before column generation, sigma = 0
      seedIncumbent();
      R.init = D;
      R.ub_root_portfolio = D.ub;
      if (graphRoot()) {
        R.t_root = D.t_bounds + D.t_portfolio + R.gf_root_t_graph + R.gf_root_t_ip;
        R.lb_root = ub.load();
        R.root_closed = true;
        R.root_closed_by = "graph";
        R.ub_root = ub.load();
        finish("optimal", ub.load());
        return;
      }
    }
    // the portfolio's bounds open events.csv; the root CG's iterations go to root_iters.csv; root_tau; sigma-k
    { std::lock_guard<std::mutex> lk(logMu); lbGlobal = std::max(D.l1, D.l2); }
    if (!async) seedIncumbent();
    const double tPf = elapsed();
    eventLog(D.ub, std::max(D.l1, D.l2), "portfolio");
    if (o.root_tau >= 0) rc.early_tau = o.root_tau;
    if (o.root_pricer == "sigma-k" && !async && rc.slack_budget && rc.slack_mode == "full" && M1 > 0 && D.ub > 0 && sigmaOf(D.ub) == 0) {
      if (!sigmaG) buildSigmaGraph();
      if (sigmaG) { rc.root_graph = sigmaG; rc.root_k = o.root_k; }
    }
    rc.iter_hook = [this](const cg::CgOptions::IterLog &L) { iterRow(L); };
    rc.check_hook = chkHook;
    const double tr = nowSec();
    cg::CgResult root = cg::runColGen(in, D, rc, pool, nullptr, async.get());
    rootCgLeft = remaining();
    farkasStats(root);
    if (async) cg::mergePortfolio(D, async->result);
    R.t_root = nowSec() - tr + D.t_bounds + (async ? 0.0 : D.t_portfolio);
    R.init = D;
    R.ub_root_portfolio = D.ub;
    R.cg_iters_total += root.iters;
    R.cols_total += root.cols_added;
    R.exact_calls_total += root.exact_calls;
    R.items_fixed += root.itemfix_fixed;
    R.cols_fixed += root.rcfix_marked;
    seedIncumbent();
    if (incWho == "portfolio" && !async) tInc = tPf;
    const int64_t lb0 = std::max(D.l1, D.l2);
    R.lb_root = std::max(lb0, root.lb);
    rootCap = root.cap;
    if (M1 > 0) R.lb_root = std::max<int64_t>(R.lb_root, static_cast<int64_t>((in.totalWeight() + M1 - 1) / M1));   // ceil(z0) (sigma < 0 test, Theorem 6)
    R.root = root;
    rootChecks(root);   // (Theorem 4, Corollary 5 at the root) and π* for the ensemble pass
    lbEvent(R.lb_root, "root-cg");
    if (root.status == "timeout") { finish("timeout", R.lb_root); return; }
    if (ub.load() > 0 && R.lb_root >= ub.load()) {
      R.root_closed = true;
      R.root_closed_by = "bound";
      R.ub_root = ub.load();
      finish("optimal", ub.load());
      return;
    }
    // root node: integral / primal side / branching
    Node rn;
    rn.id = 0;
    rn.lb = R.lb_root;
    Residual res = residual({}, root.cap);
    rn.capOv = capOverrides(root.cap, res);
    rootExch = root.lpExch;
    bool fracRoot = false;
    if (!root.lambda.empty())
      for (const auto &l : root.lambda) fracRoot |= std::fabs(l.second - std::round(l.second)) > kFrac;
    // at a sigma = 0 root (then T = UB - 1 = ceil(LB)) the primal and the proof search alternate
    if (o.search == "alt" && o.cg.slack_mode == "auto" && M1 > 0 && fracRoot && sigmaOf(ub.load()) == 0) {
      R.slack_auto_sigma = 0;
      const int rc = o.split == "search" && T >= 2 && !o.deterministic && o.j0_csv.empty() ? alternateParallel(rn, res, root, T) : alternate(rn, res, root, T);
      R.ub_root = ub.load();
      if (rc == 2) { finish("bench", R.lb_root); return; }
      if (rc < 0) { finish("timeout", R.lb_root); return; }
      if (rc > 0 || (ub.load() > 0 && R.lb_root >= ub.load())) {
        R.root_closed = true;
        if (R.root_closed_by.empty()) R.root_closed_by = "primal";
        finish("optimal", ub.load());
        return;
      }
    } else {
      if (!root.lambda.empty()) {
        bool integral = true;
        for (const auto &l : root.lambda) integral &= std::fabs(l.second - std::round(l.second)) <= kFrac;
        if (!integral) primal(rn, res, root, o.restart_test ? 0 : o.dive_nodes_root, true, &rootGuide, &rootTc, &rootTd);
      }
      R.ub_root = ub.load();
      if (ub.load() > 0 && R.lb_root >= ub.load()) {
        R.root_closed = true;
        R.root_closed_by = "primal";
        finish("optimal", ub.load());
        return;
      }
      // slack_mode = auto: the standard root did not close; if sigma = M1 (UB - 1) - W = 0
      // (an improving solution is a perfect packing, Theorem 6) the root is re-solved on the full-pattern budget master
      // (equality rows, Theorem 6; infeasible -> UB optimal, Theorem 6(f)) and the tree prices full patterns only;
      // otherwise the tree keeps the filter mode
      if (o.cg.slack_mode == "auto") {
        const int64_t sg = M1 > 0 ? sigmaOf(ub.load()) : 1;
        R.slack_auto_sigma = sg;
        if (sg == 0) {
          cg::InitData D2 = D;
          D2.ub = ub.load();
          for (size_t k = 0; k < pool.size(); ++k)   // the full patterns found so far seed the budget master
            if (pool[k].load == M1) D2.patterns.emplace_back(0u, pool.dense(k));
          cg::CgOptions rc2 = o.cg;
          rc2.slack_budget = true;
          rc2.slack_mode = "full";
          rc2.time_limit = std::max(0.01, remaining());
          rc2.threads = T;
          rc2.deterministic = o.deterministic;
          if (o.root_tau >= 0) rc2.early_tau = o.root_tau;
          iterPhase = "root-full";
          rc2.iter_hook = [this](const cg::CgOptions::IterLog &L) { iterRow(L); };
          const double t2 = nowSec();
          rc2.check_hook = chkHook;
          cg::CgResult root2 = cg::runColGen(in, D2, rc2, pool, nullptr);
          rootCgLeft = remaining();
          { std::lock_guard<std::mutex> lk(statMu); acc21(root2); }
          farkasStats(root2);
          R.t_root_full = nowSec() - t2;
          R.slack_auto = 1;
          R.cg_iters_total += root2.iters;
          R.cols_total += root2.cols_added;
          R.exact_calls_total += root2.exact_calls;
          o.cg.slack_mode = "full";
          if (root2.status == "timeout") { finish("timeout", R.lb_root); return; }
          R.lb_root = std::max(R.lb_root, root2.lb);
          if (ub.load() > 0 && R.lb_root >= ub.load()) {
            R.root_closed = true;
            R.root_closed_by = "full-pattern";
            finish("optimal", ub.load());
            return;
          }
          root = root2;
          rn.lb = R.lb_root;
          rn.capOv = capOverrides(root.cap, res);
          rootExch = root.lpExch;
          rootGuide.clear();
        } else {
          o.cg.slack_mode = "filter";
        }
      }
    }
    const cg::CgResult rootLp = o.root_restarts > 0 ? root : cg::CgResult();   // the converged root RMP (before cuts)
    // root cut rounds (split_cuts = root | tree) at a σ = 0 root with T = ceil(LB), priced by the type-split pricer,
    // until the stall rule; a certified bound above T closes the root, else the tree starts from the cut LP with its cuts
    if ((o.split_cuts == "root" || o.split_cuts == "tree") && o.node_pricer == "split" && o.cg.slack_mode == "full" && M1 > 0 && ub.load() > 0 && sigmaOf(ub.load()) == 0 &&
        R.lb_root == ub.load() - 1 && !root.lambda.empty()) {
      bool frac = false;
      for (const auto &l : root.lambda) frac |= std::fabs(l.second - std::round(l.second)) > kFrac;
      if (frac) {
        const double tc0 = nowSec();
        Residual rres = residual({}, root.cap);
        // the round cap, the time budget (a share of the time left after the root CG) and the target-stall rule
        const double cutDeadline = o.cut_root_budget > 0 ? nowSec() + o.cut_root_budget * std::max(0.0, rootCgLeft) : 0.0;
        // N1 (cut_loop = budget): no stall rule; the budget is cut_root_budget of the time left after the root CG, raised to
        // cut_root_budget_lift while the previous round lifted the certified LB; cut_cleanup; the complete 4 / 5-set separation
        const bool budgetLoop = o.cut_loop == "budget";
        const double liftDeadline = budgetLoop && o.cut_root_budget_lift > 0 ? nowSec() + o.cut_root_budget_lift * std::max(0.0, rootCgLeft) : 0.0;
        CutLoop X = budgetLoop ? splitCutLoop(rres, {}, root, nullptr, R.lb_root, false, o.cut_root_rounds >= (1 << 30) ? 0 : o.cut_root_rounds, 0, 0,
                                              cutDeadline, 0, 0, liftDeadline, o.cut_cleanup,
                                              o.cut_sep45 == "complete" ? static_cast<long long>(o.sep_work) : 0)
                               : splitCutLoop(rres, {}, root, nullptr, R.lb_root, true, o.cut_root_rounds >= (1 << 30) ? 0 : o.cut_root_rounds, 0, 0, cutDeadline,
                                              o.cut_stall_rounds, 0, 0, o.cut_cleanup, o.cut_sep45 == "complete" ? static_cast<long long>(o.sep_work) : 0);
        R.t_cut_root = nowSec() - tc0;
        R.cut_root_rounds = X.rounds;
        R.cut_root_added = X.added;
        R.cut_root_active = X.active;
        R.cut_root_status = X.outcome;
        R.cut_root_lift = X.lift;
        R.cut_max_active = std::max<long>(R.cut_max_active, X.active);
        if (o.log >= 1)
          std::fprintf(stderr, "bp %s: root cuts %d rounds, %d added, %d active, %s, LB - T %.3g, %.2f s\n", in.name.c_str(), X.rounds, X.added, X.active,
                       X.outcome.c_str(), X.lift, R.t_cut_root);
        if (X.proved) {
          R.cut_root_proof = 1;
          if (X.cr.lb_capped) ++R.closures_capped;
          if (X.cr.lb_fallback) ++R.closures_fallback;
          R.root_closed = true;
          R.root_closed_by = "cuts";
          R.root_cert = X.cert;
          R.lb_root = ub.load();
          R.ub_root = ub.load();
          if (o.node_hook) {
            BpOptions::NodeCheck C;
            C.what = "cut-root";
            C.rhs = rres.rhs;
            C.cap = rres.cap;
            C.T = ub.load() - 1;
            C.m1 = M1;
            C.z = X.cr.z_rmp;
            C.lb = X.cr.farley;
            o.node_hook(C);
          }
          finish("optimal", ub.load());
          return;
        }
        if (o.cut_nodes == "root-lift") {   // / N3: node rounds only after a lifting root loop
          const double Tr = static_cast<double>(ub.load() - 1);
          cutNodesOn = X.have && X.cr.z_rmp > Tr + 1e-6;
        }
        if (X.have) {
          // N2: the tree inherits at most cut_node_cap of the root's cuts, the largest |dual| at the final cut LP (stable order)
          std::shared_ptr<const std::vector<cg::SrRow>> kidCuts = X.cuts;
          if (o.cut_node_cap > 0 && X.cuts && static_cast<int>(X.cuts->size()) > o.cut_node_cap) {
            std::vector<std::pair<double, size_t>> byDual;
            for (size_t k = 0; k < X.cuts->size(); ++k)
              byDual.emplace_back(n + k < X.cr.duals.size() ? -std::fabs(X.cr.duals[n + k]) : 0.0, k);
            std::stable_sort(byDual.begin(), byDual.end());
            std::vector<size_t> keepIdx;
            for (int k = 0; k < o.cut_node_cap; ++k) keepIdx.push_back(byDual[static_cast<size_t>(k)].second);
            std::sort(keepIdx.begin(), keepIdx.end());
            std::vector<cg::SrRow> kept;
            for (size_t k : keepIdx) kept.push_back((*X.cuts)[k]);
            kidCuts = std::make_shared<const std::vector<cg::SrRow>>(std::move(kept));
          }
          cutsToTree = kidCuts ? static_cast<long>(kidCuts->size()) : 0;
          root = std::move(X.cr);
          rn.cuts = kidCuts;
          rn.lb = R.lb_root = std::max(R.lb_root, root.lb);
          rn.capOv = capOverrides(root.cap, res);
          rootGuide.clear();
          bool integral = true;
          for (const auto &l : root.lambda) integral &= std::fabs(l.second - std::round(l.second)) <= kFrac;
          if (integral && !root.art_left) {
            Bins s2;
            for (const auto &l : root.lambda)
              for (long t = 0; t < std::lround(l.second); ++t) s2.push_back(pool.dense(static_cast<size_t>(l.first)));
            tryIncumbent(s2, "integral-cuts");
            if (ub.load() > 0 && R.lb_root >= ub.load()) {
              R.root_closed = true;
              R.root_closed_by = "primal";
              R.ub_root = ub.load();
              finish("optimal", ub.load());
              return;
            }
          }
        }
      }
    }
    // vertex restarts at a σ = 0 root that is still open after its primal side (and the cuts)
    if (o.root_restarts > 0 && M1 > 0 && ub.load() > 0 && sigmaOf(ub.load()) == 0 && R.lb_root < ub.load() && !rootLp.lambda.empty() &&
        !rootLp.lpCols.empty()) {
      rootRestarts(rn, res, rootLp);
      if (ub.load() > 0 && R.lb_root >= ub.load()) {
        R.root_closed = true;
        R.root_closed_by = "primal";
        R.ub_root = ub.load();
        finish("optimal", ub.load());
        return;
      }
    }
    // the primal engine at a σ = 0 root with UB = LB + 1 still open: P1 (restricted-master exact cover MIP), then P2 (PPS)
    // for its budget unless it is interleaved with the tree
    if (o.rm_mip && primalEngineOn()) {
      rmMip();
      if (ub.load() > 0 && R.lb_root >= ub.load()) {
        R.root_closed = true;
        R.root_closed_by = "primal";
        R.ub_root = ub.load();
        finish("optimal", ub.load());
        return;
      }
    } else if (o.rm_mip) {
      t22.rm_status = "n/a";
    }
    if (o.pps && primalEngineOn() && ppsSetup() && !o.interleave) {
      t22.il_mode = "budget";
      ppsE->run(ppsE->work() + o.pps_budget, cg::steadyNow() + std::max(0.0, remaining()));
      if (ppsHarvest() && ub.load() > 0 && R.lb_root >= ub.load()) {
        R.root_closed = true;
        R.root_closed_by = "primal";
        R.ub_root = ub.load();
        finish("optimal", ub.load());
        return;
      }
    }
    // tools-after-portfolio: the late xsearch slice when the root phase ended open at σ = 0 (UB = LB + 1)
    if (primalEngineOn() && (x23.lateArmed || o.xsearch_late_fn)) {
      int r = 0;
      Bins bins;
      if (x23.lateArmed) {   // this solver presolved (nothing reduced): the search on its own residual = its items
        const int64_t Lres = D.ub - 1 - static_cast<int64_t>(x23.X.fixed.size());
        r = lateSearch(x23.X.residual, Lres);
        if (r == 1) {
          for (const auto &f : x23.X.fixed) bins.push_back(xdense(f));
          for (const auto &f : x23.lateBins) bins.push_back(xdense(f));
          xredTail("xsearch found nodes " + std::to_string(x23.lateNodes) + " (late slice)", "packing", x23.lateBins);
        } else if (r == 2) {
          xsink->add(x23.lateTrace);
          xredTail("xsearch infeasible nodes " + std::to_string(x23.lateNodes) + " (late slice)", "nopacking", {});
        }
        if (r) x23.decided = "xsearch-late";
      } else {   // the reduced instance's solve: the outer searches its residual; a packing is built by the outer (its bins may hold items merged
        // inside the search: over the original types only)
        std::vector<std::vector<int64_t>> bw;
        r = o.xsearch_late_fn(bw);
        if (r == 1) { R.root_closed_by = "xsearch-late"; finish("xsearch-late-found", R.lb_root); return; }
      }
      if (r == 1) tryIncumbent(bins, "xsearch-late");
      if (r == 2) { R.lb_root = ub.load(); lbEvent(R.lb_root, "xsearch-late"); }
      if (r && ub.load() > 0 && R.lb_root >= ub.load()) {
        R.root_closed = true;
        R.root_closed_by = x23.lateArmed || x23.decided == "xsearch-late" ? "xred-xsearch-late" : "xsearch-late";
        R.root_cert = "xred";
        R.ub_root = ub.load();
        finish("optimal", ub.load());
        return;
      }
    }
    const bool il = o.pps && o.interleave && primalEngineOn() && ppsSetup();   // the tree alternates with the engine
    activeLb.assign(static_cast<size_t>(T), INT64_MAX);
    // G_σ for the node probe / σ pricing at a σ = 0 root of the full-pattern tree (built before the ZG gate:
    // graphknap keeps the calling thread's last graph)
    // not for node_pricer = split (the type-split pricer needs no graph, its calls are the 52-bit certificate)
    const bool needSg = o.node_pricer == "split" ? o.node_probe : (o.node_probe || o.node_pricer != "window" || o.cg.node_stop == "decision");
    if (needSg && !sigmaG && o.cg.slack_mode == "full" && M1 > 0 && ub.load() > 0 &&
        sigmaOf(ub.load()) == 0)
      buildSigmaGraph();
    { std::lock_guard<std::mutex> lk(statMu); primalIters0 = R.primal_iters; treeIters0 = R.tree_iters; treeIt0 = R.cg_iters_total; treePiv0 = acc.lp_iters; treeCalls0 = acc.exact_calls; }   // the tree starts
    if (o.node_pricer == "auto" && sigmaG) calibratePricers(root.duals);
    std::vector<Node> kids = process(rn, &root);
    compactKids(kids, 0);
    for (auto &k : kids) heap.push_back(std::move(k));
    std::make_heap(heap.begin(), heap.end(), NodeCmp());
    R.max_queue = static_cast<long>(heap.size());
    if (o.zg != "off" && (T == 1 || o.zg == "thread")) {   // Z + the graph proof side
      const bool proved = o.zg == "thread" ? zgThread(rn, res, root) : o.zg == "ip" ? zgIpOnly(rn, res, root) : zgSlices(rn, res, root);
      if (proved) {
        R.root_closed = true;
        {
          std::lock_guard<std::mutex> lk(qMu);
          stopAll = false;
          stopWhy.clear();
        }
        finish("optimal", ub.load());
        return;
      }
      if ((o.zg == "slices" || o.zg == "ip") && !stopAll && treeLeft(false)) {   // the proof side finished first: the rest of the tree
        if (il && primalEngineOn() && T == 1) interleaveSlices();
        else if (il && primalEngineOn()) interleaveThreads(T);
        else worker(0);
      }
    } else if (il && primalEngineOn() && treeLeft(false) && T == 1) {
      interleaveSlices();
    } else if (il && primalEngineOn() && treeLeft(false)) {
      interleaveThreads(T);
    } else if (T == 1) {
      worker(0);
    } else {
      std::vector<std::thread> th;
      for (int w = 0; w < T; ++w) th.emplace_back([this, w] { worker(w); });
      for (auto &t : th) t.join();
    }
    // fix: whatever drove the tree, queued nodes that can still improve the incumbent mean the run is not finished
    {
      std::lock_guard<std::mutex> lk(qMu);
      bool open = false;
      for (const auto &h : heap) open |= ub.load() <= 0 || h.lb < ub.load();
      if (open && !stopAll) {
        stopAll = true;
        stopWhy = remaining() <= 0 ? "timeout" : "incomplete";
      }
    }
    if (stopAll) {
      int64_t lb = ub.load() > 0 ? ub.load() : INT64_MAX;
      for (const auto &h : heap) lb = std::min(lb, h.lb);
      for (int64_t v : heapLbOpen) lb = std::min(lb, v);
      for (int64_t v : activeLb) lb = std::min(lb, v);
      finish(stopWhy.empty() ? "timeout" : stopWhy, std::max(R.lb_root, lb));
    } else if (R.unresolved_nodes > 0) {   // optimal only if the incumbent meets every unresolved node's bound
      int64_t lb = ub.load() > 0 ? ub.load() : INT64_MAX;
      for (int64_t v : heapLbOpen) lb = std::min(lb, v);
      for (int64_t v : activeLb) lb = std::min(lb, v);
      if (ub.load() > 0 && lb >= ub.load()) finish("optimal", ub.load());
      else finish("unresolved", std::max(R.lb_root, lb));
    } else {
      finish("optimal", ub.load());
    }
  }

  void seedIncumbent() {   // the portfolio's best packing is the first incumbent
    if (D.ub <= 0) return;
    if (!D.best_bins.empty()) tryIncumbent(D.best_bins, "portfolio");
    if (ub.load() <= 0 || ub.load() > D.ub) {
      std::fprintf(stderr, "FATAL bp %s: portfolio packing missing (UB %lld)\n", in.name.c_str(), (long long) D.ub);
      std::abort();
    }
  }

  // ------------------------------------------------------------
  struct Acc21 {
    double t_lp = 0, t_pricing = 0, t_pr_kernel = 0, t_pr_window = 0, t_pr_fknap = 0, t_pr_dpfb = 0, t_pr_bb = 0, t_pr_graph = 0, t_pr_filter = 0,
           t_pr_heur = 0, t_split_cuts = 0, prec_eps_min = 1e300;
    long long lp_iters = 0, exact_calls = 0, heur_rounds = 0, misprices = 0, kernel_calls = 0, bb_nodes = 0, rcfix_removed = 0, budget_fixed = 0,
              check_calls = 0, check_dag_paths = 0, cg_runs = 0, harvest = 0, lp_retries = 0, kbest = 0;
    int min_bits = 64;
    long long khist[65] = {0};
  } acc;
  void acc21(const cg::CgResult &c) {   // caller holds statMu
    ++acc.cg_runs;
    acc.t_lp += c.t_lp;
    acc.t_pricing += c.t_pricing;
    acc.t_pr_kernel += c.t_pr_kernel;
    acc.t_pr_window += c.t_pr_window;
    acc.t_pr_fknap += c.t_pr_fknap;
    acc.t_pr_dpfb += c.t_pr_dpfb;
    acc.t_pr_bb += c.t_pr_bb;
    acc.t_pr_graph += c.t_pr_graph;
    acc.t_pr_filter += c.t_pr_filter;
    acc.t_pr_heur += c.t_pr_heur;
    acc.t_split_cuts += c.split_t_cuts;
    acc.lp_iters += c.lp_iters;
    acc.exact_calls += c.exact_calls;
    acc.heur_rounds += c.heuristic_rounds;
    acc.misprices += c.misprices;
    acc.kernel_calls += c.kernel_calls;
    acc.bb_nodes += c.bb_nodes;
    acc.rcfix_removed += c.rcfix_removed;
    acc.budget_fixed += c.budget_fixed;
    acc.check_calls += c.check_calls;
    acc.check_dag_paths += c.check_dag_paths;
    acc.harvest += c.harvest_added;
    acc.lp_retries += c.lp_retries;
    acc.kbest += c.kbest_offered;
    if (c.prec_eps > 0) acc.prec_eps_min = std::min(acc.prec_eps_min, c.prec_eps);
    if (c.split_calls > 0) acc.min_bits = std::min(acc.min_bits, c.split_min_bits);
    if (c.graph_calls > 0 && c.graph_scale_bits > 0) acc.min_bits = std::min(acc.min_bits, c.graph_scale_bits);
    for (size_t k = 0; k < c.split_khist.size() && k < 65; ++k) acc.khist[k] += c.split_khist[k];
  }
  // per theorem — checked, violated, worst value (the largest |residual|, or with minimize the smallest margin)
  void thAddV(const std::string &k, bool violated, double v, bool minimize) {   // caller holds statMu
    Th &t = th[k];
    if (t.chk == 0) t.worst = minimize ? 1e300 : 0;
    ++t.chk;
    if (violated) ++t.viol;
    if (std::isfinite(v)) t.worst = minimize ? std::min(t.worst, v) : std::max(t.worst, std::fabs(v));
  }
  // every decision prune is a certified LB > T + 1e-9 (or a Farkas certificate, checked in the CG; or the certified item test of
  // Corollary 5, counted apart: it prunes with LB <= T when an item can no longer be covered), every target stop z_RMP <= T
  long decNuForm[2] = {0, 0};
  void decCheck(const cg::CgResult &c, double T) {
    std::lock_guard<std::mutex> lk(statMu);
    if (c.status == "pruned" && c.pruned_by_item) {   // Corollary 5: the certified item test, not the LB > T form
      ++R.dec_item_prunes;
    } else if (c.status == "pruned" && !c.lp_infeasible) {
      const double r = c.farley - T;
      const bool global = ub.load() > 0 && std::max(D.l1, D.l2) >= ub.load();
      thAddV("d610", !(r > 1e-9) && !global, r - 1e-9, true);   // margin >= 0: LB > T + 1e-9
      if (T > 0 && std::isfinite(c.nu_bar)) ++decNuForm[c.nu_bar < (c.z_rmp - T) / T ? 1 : 0];
    } else if (c.status == "target") {
      thAddV("d610", c.z_rmp > T + 1e-9, T + 1e-9 - c.z_rmp, true);   // margin >= 0: z_RMP <= T (+ the engine's 1e-9)
    }
  }
  // the CG check hook (cross-checks of split / DAG calls, cert52 vs window, Farkas certificates)
  std::function<void(const char *, double, double, double, double, bool)> checkHook() {
    return [this](const char *kind, double nuArg, double nu30, double nu52, double slack30, bool capped) {
      std::lock_guard<std::mutex> lk(statMu);
      const std::string k = kind;
      if (k == "farkas") {   // nuArg = max p·a (<= 0), nu30 = p·d (> 0)
        thAddV("f610", !(nuArg <= 0 && nu30 > 0), std::min(-nuArg, nu30), true);
        return;
      }
      // Lemma 15: the 30-bit nuBar >= the 52-bit nuBar - N_max 2^-30 (slack30 >= N_max 2^-30)
      thAddV("l52p", !(nu30 >= nu52 - slack30 - 1e-12), nu30 - (nu52 - slack30), true);
      if (k == "cert52") return;
      if (k == "dagdev") { thAddV("l98e", nuArg > 1e-9, nuArg, false); return; }   // nuArg: the deviation
      // Lemma 17 (split) / 9.8(e) (dag): the checked pricer's argmax value is the maximum: nu30 - slack30 <= nuArg <= nu30
      const double over = nuArg - nu30, under = (nu30 - slack30) - nuArg;
      const double dev = std::max({0.0, over, capped ? 0.0 : under});
      thAddV(k == "split" ? "l99" : "l98e", dev > 1e-9, dev, false);
    };
  }
  void iterRow(const cg::CgOptions::IterLog &L) {
    if (itersF) {
      std::lock_guard<std::mutex> lk(logMu);
      std::fprintf(itersF, "%s,%ld,%.10f,%.10g,%.6g,%ld,%ld,%s,%.3f,%.4f\n", iterPhase.c_str(), L.iter, L.z, L.lb, L.nu, L.cols, L.harvest, L.pricer,
                   L.alpha, L.t);
    }
    if (iterPhase == "root" && L.pi && L.pi->size() >= n && (L.iter == 1 || L.iter == 10 || L.iter == 100)) {
      R.pi_iter.emplace_back(L.pi->begin(), L.pi->begin() + static_cast<long>(n));
      R.pi_iter_at.push_back(L.iter);
    }
  }
  // Theorem 4 / Corollary 5 / Theorem 6 on the converged root LP; π* and z_LP for the ensemble pass and the IRUP status
  void rootChecks(const cg::CgResult &root) {
    std::lock_guard<std::mutex> lk(statMu);
    acc21(root);
    const bool conv = (root.status == "optimal" || root.status == "certified" || root.status == "resolution") && !root.lambda.empty() &&
                      root.duals.size() >= n && std::isfinite(root.farley) && root.z_rmp - root.farley <= 1e-6 * std::max(1.0, root.z_rmp);
    if (!root.lambda.empty() && root.duals.size() >= n) {
      R.pi_star.assign(root.duals.begin(), root.duals.begin() + static_cast<long>(n));
      long double ones = 0, dpi = 0, rc = 0, pie = 0;
      std::vector<long double> cov(n, 0);
      for (const auto &l : root.lambda) {
        const auto &E = pool[static_cast<size_t>(l.first)].entries;
        long double pa = 0;
        for (const auto &e : E) { pa += static_cast<long double>(root.duals[static_cast<size_t>(e.first)]) * e.second; cov[static_cast<size_t>(e.first)] += l.second * e.second; }
        ones += l.second;
        rc += l.second * (1.0L - pa);
      }
      for (size_t i = 0; i < n; ++i) { dpi += static_cast<long double>(in.d[i]) * root.duals[i]; pie += static_cast<long double>(root.duals[i]) * (cov[i] - in.d[i]); }
      const double res = static_cast<double>(ones - (dpi + rc + pie));
      thAddV("t61", std::fabs(res) > 1e-9, res, false);
      if (M1 > 0) {   // Theorem 6 on the LP solution (real arithmetic): Σ λ slack + Σ w e = M1 (1ᵀλ - z0)
        long double sl = 0, we = 0;
        for (const auto &l : root.lambda) sl += l.second * static_cast<long double>(M1 - pool[static_cast<size_t>(l.first)].load);
        for (size_t i = 0; i < n; ++i) we += static_cast<long double>(in.w[i]) * (cov[i] - in.d[i]);
        const long double rhs = static_cast<long double>(M1) * ones - static_cast<long double>(in.totalWeight());
        const double r64 = static_cast<double>((sl + we - rhs) / std::max<long double>(1.0L, static_cast<long double>(M1)));
        thAddV("t64", std::fabs(r64) > 1e-9 * std::max(1.0, static_cast<double>(ones)), r64, false);
      }
    }
    if (conv) {
      R.z_lp_root = root.z_rmp;
      for (const auto &l : root.lambda) { R.root_support.push_back(pool.dense(static_cast<size_t>(l.first))); R.root_lam.push_back(l.second); }
      thAddV("c62", root.farley > root.z_rmp + 1e-9, root.z_rmp - root.farley, true);   // certified LB <= z_LP
    }
    // ⌈z_LP⌉ is known also after an early stop when ⌈LB⌉ = ⌈z_RMP⌉ (z_LP lies between them)
    // (fill21 drops a value above the incumbent — a σ = 0 root pruned on the slack-budget master, whose z_RMP is not in bins,
    // gave ⌈z_LP⌉ = 730 with OPT = 44 and irup = gap-686)
    if (std::isfinite(root.farley) && root.z_rmp > 0 && std::ceil(root.farley - 1e-9) == std::ceil(root.z_rmp - 1e-9))
      ceilZlp = static_cast<int64_t>(std::ceil(root.z_rmp - 1e-9));
  }
  static std::string f6(double v) { char b[48]; std::snprintf(b, sizeof b, "%.6g", v); return b; }
  static std::string f10(double v) { char b[48]; std::snprintf(b, sizeof b, "%.10g", v); return b; }
  void fill21(const std::string &status) {
    auto &X = R.x21;
    const int64_t W = in.totalWeight();
    const int64_t ub0 = R.ub_root_portfolio > 0 ? R.ub_root_portfolio : R.init.ub;
    const int64_t lb0 = std::max(R.init.l1, R.init.l2);
    X["W"] = std::to_string(W);
    X["M1"] = std::to_string(M1);
    X["z0"] = M1 > 0 ? f10(static_cast<double>(W) / static_cast<double>(M1)) : "";
    const i128 sg0 = M1 > 0 && ub0 > 0 ? static_cast<i128>(M1) * (ub0 - 1) - W : 0;
    X["sigma0"] = M1 > 0 && ub0 > 0 ? std::to_string(static_cast<long long>(sg0)) : "";
    X["z_lp"] = R.z_lp_root >= 0 ? f10(R.z_lp_root) : "";
    const int64_t czl0 = R.z_lp_root >= 0 ? static_cast<int64_t>(std::ceil(R.z_lp_root - 1e-9)) : ceilZlp;
    const int64_t czl = czl0 >= 0 && ub.load() > 0 && czl0 > ub.load() ? -1 : czl0;   // ⌈z_LP⌉ <= every incumbent
    X["ceil_zlp"] = czl >= 0 ? std::to_string(czl) : "";
    const int64_t zs = status == "optimal" ? ub.load() : in.opt > 0 ? in.opt : -1;

    X["irup"] = zs > 0 && czl >= 0 && zs >= czl ? (zs == czl ? "irup" : zs == czl + 1 ? "non-irup" : "gap" + std::to_string(zs - czl)) : "";
    X["gap0"] = ub0 > 0 ? std::to_string(ub0 - lb0) : "";
    // portfolio: the attainer of UB0, the variants attaining it, those skipped / not run, closed by the portfolio
    std::string att, attSet, skipped;
    for (size_t k = 0; k < R.init.runs.size(); ++k) {
      const int64_t u = k < R.init.run_ub.size() ? R.init.run_ub[k] : -1;
      if (u == R.init.ub && R.init.ub > 0) { if (att.empty()) att = R.init.runs[k]; attSet += (attSet.empty() ? "" : "|") + R.init.runs[k]; }
      if (u < 0) skipped += (skipped.empty() ? "" : "|") + R.init.runs[k];
    }
    X["pf_attainer"] = att.empty() ? "-" : att;
    X["pf_attain_set"] = attSet.empty() ? "-" : attSet;
    X["pf_skipped"] = R.pf_c_cap ? "c-cap" : skipped.empty() ? "-" : skipped;
    X["pf_closed"] = R.root_closed && R.root_closed_by == "bound" && R.init.ub <= std::max(lb0, M1 > 0 ? (W + M1 - 1) / M1 : 0) ? "1" : "0";
    X["pf_order"] = "Z_s";   // the SS variants remove argmax Z_a(s) (the free-energy / dominance order, Theorem 1)
    X["dive_score"] = o.dive_score;
    // root CG
    const cg::CgResult &rt = R.root;
    X["root_heur_rounds"] = std::to_string(rt.heuristic_rounds);
    X["root_misprices"] = std::to_string(rt.misprices);
    X["root_cols_per_iter"] = rt.iters > 0 ? f6(static_cast<double>(rt.cols_added) / static_cast<double>(rt.iters)) : "";
    X["root_alpha_end"] = f6(rt.alpha_end);
    {
      const std::string &sb = o.cg.stab;
      X["root_centre"] = sb + ":" + (sb == "wentges-wc" ? "w/c" : sb == "wentges-wm1" ? "w/M1" : sb == "wentges-zero" ? "0" : sb == "none" ? "-"
                                     : sb == "wentges-lehmer" ? "lehmer-best" : sb);
    }
    X["root_harvest"] = std::to_string(rt.harvest_added);
    X["root_doi_cols"] = std::to_string(rt.doi_cols);
    X["root_doi_used"] = f6(rt.doi_used);
    X["root_t_lp_s"] = f6(rt.t_lp);
    X["root_t_pricing_s"] = f6(rt.t_pricing);
    X["root_t_pr_kernel_s"] = f6(rt.t_pr_kernel);
    X["root_t_pr_window_s"] = f6(rt.t_pr_window);
    X["root_t_pr_heur_s"] = f6(rt.t_pr_heur);
    X["root_t_pr_graph_s"] = f6(rt.graph_t);
    X["root_tau"] = f6(o.root_tau >= 0 ? o.root_tau : o.cg.early_tau);
    X["root_lb_farley"] = std::isfinite(rt.lb_farley_best) ? f10(rt.lb_farley_best) : "";
    X["root_lb_lagr"] = std::isfinite(rt.lb_lagr_best) ? f10(rt.lb_lagr_best) : "";
    X["root_it_gap2"] = std::to_string(rt.it_gapz[0]);
    X["root_it_gap4"] = std::to_string(rt.it_gapz[1]);
    X["root_it_gap6"] = std::to_string(rt.it_gapz[2]);
    X["root_pricer"] = o.root_pricer;
    X["root_k"] = std::to_string(o.root_k);
    {   // ν(w/M1) = max load / M1 - 1 = 0 and the Lehmer dual's quality d·(w/M1) / z_LP = z0 / z_LP
      X["nu_wm1"] = M1 > 0 ? "0" : "";
      X["dwm1_zlp"] = M1 > 0 && R.z_lp_root > 0 ? f10(static_cast<double>(W) / static_cast<double>(M1) / R.z_lp_root) : "";
      X["leh_dpi"] = f10(rt.leh_dpi);
    }
    // bounds: the best certified LB and its source
    std::string src = "bounds";
    if (status == "optimal") src = R.root_closed ? (R.root_closed_by == "cuts" ? (R.root_cert == "farkas" ? "farkas" : "cuts")
                                                   : R.root_closed_by == "primal" ? "packing" : R.root_cert)
                                            : "tree";
    else if (R.lb_root > lb0) src = rt.lb_lagr_best >= rt.lb_farley_best ? "lagrangian" : "farley";
    X["lb_source"] = src;
    // cuts
    X["cut_root_sep3"] = std::to_string(R.cut_root_sep[0]);
    X["cut_root_sep4"] = std::to_string(R.cut_root_sep[1]);
    X["cut_root_sep5"] = std::to_string(R.cut_root_sep[2]);
    X["cut_node_sep3"] = std::to_string(R.cut_node_sep[0]);
    X["cut_node_sep4"] = std::to_string(R.cut_node_sep[1]);
    X["cut_node_sep5"] = std::to_string(R.cut_node_sep[2]);
    X["t_cut_sep_s"] = f6(R.t_cut_sep);
    X["cut_root_lb_max"] = cutRootLbMax > -1e299 ? f10(cutRootLbMax) : "";
    {
      long long tot = 0, half = 0;
      int kmed = -1, kmax = -1;
      for (int k = 0; k < 65; ++k) { tot += acc.khist[k]; if (acc.khist[k] > 0) kmax = k; }
      for (int k = 0; k < 65 && tot > 0; ++k) { half += acc.khist[k]; if (2 * half >= tot) { kmed = k; break; } }
      X["split_K_median"] = kmed >= 0 ? std::to_string(kmed) : "";
      X["split_K_max"] = kmax >= 0 ? std::to_string(R.split_maxK) : "";
      X["t_split_cuts_s"] = f6(acc.t_split_cuts);
      X["split_cols_per_call"] = R.split_calls > 0 ? f6(static_cast<double>(R.split_cols) / static_cast<double>(R.split_calls)) : "";
    }
    // pricing / LP over every CG of the run
    X["t_lp_total_s"] = f6(acc.t_lp);
    X["lp_iters_total"] = std::to_string(acc.lp_iters);
    X["t_pricing_total_s"] = f6(acc.t_pricing);
    X["t_pr_kernel_s"] = f6(acc.t_pr_kernel);
    X["t_pr_window_s"] = f6(acc.t_pr_window);
    X["t_pr_fknap_s"] = f6(acc.t_pr_fknap);
    X["t_pr_dpfb_s"] = f6(acc.t_pr_dpfb);
    X["t_pr_bb_s"] = f6(acc.t_pr_bb);
    X["t_pr_graph_s"] = f6(acc.t_pr_graph);
    X["t_pr_heur_s"] = f6(acc.t_pr_heur);
    X["exact_calls_all"] = std::to_string(acc.exact_calls);
    X["heur_rounds_all"] = std::to_string(acc.heur_rounds);
    X["misprices_all"] = std::to_string(acc.misprices);
    X["harvest_all"] = std::to_string(acc.harvest);
    X["rcfix_removed_all"] = std::to_string(acc.rcfix_removed);
    X["slack_filtered_all"] = std::to_string(acc.budget_fixed);
    X["prec_eps_min"] = acc.prec_eps_min < 1e299 ? f6(acc.prec_eps_min) : "";
    X["scale_bits_min"] = acc.min_bits < 64 ? std::to_string(acc.min_bits) : "";
    X["check_calls"] = std::to_string(acc.check_calls);
    X["check_dag_paths"] = std::to_string(acc.check_dag_paths);
    X["lp_retries_all"] = std::to_string(acc.lp_retries);
    // tree / primal
    const double tt = std::max(1e-9, R.time);
    X["nodes_per_s"] = f6(static_cast<double>(R.nodes) / tt);
    X["sb_nodes"] = std::to_string(R.sb_nodes);
    X["sb_cgs"] = std::to_string(R.sb_cgs);
    X["sb_pruned"] = std::to_string(R.sb_pruned);
    X["t_sb_s"] = f6(R.t_sb);
    X["dive_share_skipped"] = std::to_string(R.dive_share_skipped);
    X["below_T_nodes"] = std::to_string(R.below_T_nodes);
    X["dec_item_prunes"] = std::to_string(R.dec_item_prunes);
    X["below_T_iters"] = std::to_string(R.below_T_iters);
    X["pf_c_cap"] = std::to_string(R.pf_c_cap);
    X["tmp_nodes"] = std::to_string(R.tmp_nodes);
    X["tmp_changed"] = std::to_string(R.tmp_changed);
    X["inc_who"] = incWho;
    {
      const std::string &w = incWho;
      std::string c = w == "portfolio" ? "portfolio" : w.rfind("restart", 0) == 0 ? "restart" : w == "cover" ? "cover"
                      : w.rfind("dive", 0) == 0 || w == "residual-exact" ? "dive" : w.find("integral") != std::string::npos || w == "fixed" ? "integral-lp"
                      : w.find("graph") != std::string::npos || w.find("ip") != std::string::npos || w.find("enum") != std::string::npos ? "graph-ip" : "tree";
      X["inc_source"] = c;
    }
    X["t_inc_s"] = f6(tInc);
    X["t_proof_s"] = status == "optimal" ? f6(R.time) : "";
    X["uncertified_closures"] = "0";
    X["sign_bad_evals"] = std::to_string(signBad.load());   // (expected 0 with centre_fix = on: those bounds are discarded)
    X["closures_wrongsign"] = std::to_string(closuresWrong.load());
    X["centre_fix"] = o.cg.centre_fix ? "1" : "0";   // a closure without a certificate aborts the run
    {
      char b[24];
      std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(nodesHash));
      X["nodes_hash"] = b;
    }
    X["dec_nu_farley_form"] = std::to_string(decNuForm[1]) + "/" + std::to_string(decNuForm[0] + decNuForm[1]);
    // Lehmer side: rigidity profile of the portfolio's bins, Fisher information of the instance and of the root's fractional residual
    {
      double s1 = 0, s2 = 0, q1 = 0, q2 = 0;
      long nb = 0;
      for (const auto &bin : R.init.best_bins) {
        lehmer::Pattern P;
        for (size_t i = 0; i < n; ++i) if (bin[i] > 0) P.add(static_cast<double>(in.w[i]), bin[i]);
        if (P.w.empty()) continue;
        const double kp = lehmer::Kprime(P, 1.0), kq = lehmer::Kpp(P, 1.0);
        s1 += kp; s2 += kp * kp; q1 += kq; q2 += kq * kq; ++nb;
      }
      auto sd = [&](double a, double b2) { return nb > 1 ? std::sqrt(std::max(0.0, (b2 - a * a / nb) / (nb - 1))) : 0.0; };
      X["rig_kp1_mean"] = nb ? f6(s1 / nb) : "";
      X["rig_kp1_sd"] = nb ? f6(sd(s1, s2)) : "";
      X["rig_kpp1_mean"] = nb ? f6(q1 / nb) : "";
      X["rig_kpp1_sd"] = nb ? f6(sd(q1, q2)) : "";
      lehmer::Pattern I0, Rr;
      std::vector<double> rest(n);
      for (size_t i = 0; i < n; ++i) rest[i] = static_cast<double>(in.d[i]);
      for (const auto &l : R.root.lambda) {
        const double f = std::floor(l.second + 1e-9);
        if (f <= 0) continue;
        for (const auto &e : pool[static_cast<size_t>(l.first)].entries) rest[static_cast<size_t>(e.first)] -= f * e.second;
      }
      for (size_t i = 0; i < n; ++i) {
        I0.add(static_cast<double>(in.w[i]), static_cast<double>(in.d[i]));
        if (rest[i] > 1e-9) Rr.add(static_cast<double>(in.w[i]), rest[i]);
      }
      const char *sn[4] = {"0.5", "1", "2", "4"};
      const double sv[4] = {0.5, 1, 2, 4};
      for (int k = 0; k < 4; ++k) {
        X[std::string("fisher_inst_s") + sn[k]] = f6(lehmer::Kpp(I0, sv[k]));
        X[std::string("fisher_res_s") + sn[k]] = Rr.w.empty() || R.root.lambda.empty() ? "" : f6(lehmer::Kpp(Rr, sv[k]));
      }
    }
    fill22();
    fill23();
    fill24();
    // at the end: Corollary 5 (certified LBs <= every incumbent), Theorem 6 on the incumbent (exact integers) and (a), Proposition 18,
    {
      std::lock_guard<std::mutex> lk(statMu);
      const int64_t u = ub.load();
      if (u > 0) thAddV("c62", R.lb_root > u, static_cast<double>(u - R.lb_root), true);
      if (in.opt > 0) thAddV("c62", R.lb_root > in.opt || R.lb > in.opt, static_cast<double>(in.opt - std::max(R.lb_root, R.lb)), true);
      if (!R.solution.empty() && M1 > 0) {
        i128 sl = 0, we = 0;
        std::vector<i128> cov(n, 0);
        for (const auto &b : R.solution) {
          i128 load = 0;
          for (size_t i = 0; i < n; ++i) { load += static_cast<i128>(b[i]) * in.w[i]; cov[i] += b[i]; }
          sl += M1 - load;
        }
        for (size_t i = 0; i < n; ++i) we += static_cast<i128>(in.w[i]) * (cov[i] - in.d[i]);
        const i128 rhs = static_cast<i128>(M1) * static_cast<i128>(R.solution.size()) - W;
        thAddV("t64", sl + we != rhs, static_cast<double>(sl + we - rhs), false);
      }
      if (M1 > 0 && ub0 > 0 && sg0 < 0)   // (a): σ < 0 ⇒ UB0 optimal
        thAddV("t64a", !(status == "optimal" && u == ub0) || (in.opt > 0 && in.opt != ub0), static_cast<double>(u - ub0), false);
      // Proposition 18: on a root with cut rounds and z* = z_LP — z_LP is pinned to the integer
      // z* by W = M1 z* (z_LP >= W / M1, Theorem 6) or by the root's certified LB >= z* - 1e-9 — the cut LP's value stays at z_LP in
      // every round: lift = z_cuts - z_LP <= 1e-9 (the value of a target / converged round is its z_RMP, of any other its certified LB)
      double p97max = std::numeric_limits<double>::quiet_NaN();
      long p97n = 0;
      if (!cutRootZ.empty() && zs > 0 && (static_cast<i128>(M1) * zs == static_cast<i128>(W) || (std::isfinite(R.root.farley) && R.root.farley >= static_cast<double>(zs) - 1e-9))) {
        for (double zr : cutRootZ) {
          const double lift = zr - static_cast<double>(zs);
          thAddV("p97", lift > 1e-9, -lift, true);
          p97max = std::isnan(p97max) ? lift : std::max(p97max, lift);
          ++p97n;
        }
      }
      X["p97_rounds"] = std::to_string(p97n);
      X["p97_lift_max"] = std::isnan(p97max) ? "" : f10(p97max);
      if (R.slice_overrun_max > 0 || o.zg == "slices") thAddV("s111", R.slice_overrun_max > 1.0, R.slice_overrun_max, false);
      for (const auto &kv : th) {
        X["th_" + kv.first + "_chk"] = std::to_string(kv.second.chk);
        X["th_" + kv.first + "_viol"] = std::to_string(kv.second.viol);
        X["th_" + kv.first + "_worst"] = kv.second.chk ? f10(kv.second.worst) : "";
      }
    }
    lbEvent(R.lb, "finish");
    eventLog(ub.load(), R.lb, "finish");
    for (FILE **f : {&cutsF, &eventsF, &itersF}) if (*f) { std::fclose(*f); *f = nullptr; }
  }

  // the bp.csv columns of (main.cpp kT22Cols)
  void fill22() {
    auto &X = R.x21;
    const cg::CgResult &rt = R.root;
    X["price_k"] = std::to_string(o.cg.price_k);
    X["root_kbest_offered"] = std::to_string(rt.kbest_offered);
    {
      std::lock_guard<std::mutex> lk(statMu);
      X["kbest_offered_all"] = std::to_string(acc.kbest);
      const long it = R.cg_iters_total - rt.iters, cols = R.cols_total - rt.cols_added;
      X["tree_cols_per_iter"] = it > 0 ? f6(static_cast<double>(cols) / static_cast<double>(it)) : "";
    }
    X["cut_nodes"] = o.cut_nodes;
    X["cut_nodes_enabled"] = cutNodesOn ? "1" : "0";
    X["cuts_to_tree"] = std::to_string(cutsToTree);
    X["cut_loop"] = o.cut_loop + (o.cut_cleanup ? "+cleanup" : "") + (o.cut_sep45 == "complete" ? "+complete45" : "");
    X["cut_sep_capped"] = std::to_string(sepCapped);
    X["rm_status"] = o.rm_mip ? t22.rm_status : "off";
    X["rm_cols"] = std::to_string(t22.rm_cols);
    X["rm_limit_s"] = f6(t22.rm_limit);
    X["t_rm_s"] = f6(t22.t_rm);
    X["pps_on"] = std::to_string(t22.pps_ran);
    if (ppsE) {
      const PpsStats &P = ppsE->stats();
      X["pps_seeds"] = std::to_string(P.seeds);
      X["pps_seed_m_min"] = P.seed_m_min < (1 << 30) ? std::to_string(P.seed_m_min) : "";
      X["pps_seed_m_max"] = std::to_string(P.seed_m_max);
      X["pps_patterns"] = std::to_string(P.patterns);
      X["pps_recover_guided"] = std::to_string(P.recover_guided);
      X["pps_recover_guided_ok"] = std::to_string(P.recover_guided_ok);
      X["pps_found"] = ppsE->found() ? "1" : "0";
      X["pps_found_by"] = P.found_by.empty() ? "-" : P.found_by;
      X["pps_moves"] = std::to_string(P.moves);
      X["pps_merges"] = std::to_string(P.merges);
      X["pps_merge_tries"] = std::to_string(P.merge_tries);
      X["pps_consolidations"] = std::to_string(P.consolidations);
      X["pps_recover_partial"] = std::to_string(P.recover_partial);
      X["pps_recover_partial_ok"] = std::to_string(P.recover_partial_ok);
      X["pps_shifts"] = std::to_string(P.shifts);
      X["pps_shift_fail"] = std::to_string(P.shift_fail);
      X["pps_recovers"] = std::to_string(P.recovers);
      X["pps_recover_found"] = std::to_string(P.recover_found);
      X["pps_recover_inf"] = std::to_string(P.recover_infeasible);
      X["pps_recover_zero"] = std::to_string(P.recover_zero);
      X["pps_recover_capped"] = std::to_string(P.recover_capped);
      X["pps_recover_items_mean"] = P.recovers > 0 ? f6(static_cast<double>(P.recover_items) / static_cast<double>(P.recovers)) : "";
      X["pps_recover_items_max"] = std::to_string(P.recover_items_max);
      std::string by;
      for (int k = 0; k < 8; ++k) by += (k ? "|" : "") + std::to_string(P.recover_infeasible_by_size[k]);
      X["pps_inf_by_size"] = by;
      X["pps_restarts"] = std::to_string(P.restarts);
      X["pps_dfs_nodes"] = std::to_string(P.dfs_nodes);
      X["pps_word_ops"] = std::to_string(P.word_ops);
      X["pps_m_start"] = std::to_string(P.m_start);
      X["pps_m_min"] = P.m_min < (1 << 30) ? std::to_string(P.m_min) : "";
      X["pps_m_end"] = std::to_string(P.m_end);
      std::string ev;
      for (const auto &e : P.m_events) ev += (ev.empty() ? "" : "|") + f6(e.first) + ":" + std::to_string(e.second);
      X["pps_m_events"] = ev;
      X["pps_t_s"] = f6(P.t);
      X["pps_work_s"] = f6(ppsE->work());
      X["pps_work_found"] = P.work_found >= 0 ? f6(P.work_found) : "";
      X["t_pps_found_s"] = t22.t_pps_found >= 0 ? f6(t22.t_pps_found) : "";
      X["t_pps_setup_s"] = f6(t22.t_pps_setup);
      std::lock_guard<std::mutex> lk(statMu);
      Th &t = th["l106"];   // at every re-cover (the residual weighs (|B| - 1) M1)
      t.chk += P.l106_checks;
      t.viol += P.l106_viol;
    }
    X["il_on"] = std::to_string(t22.il_on);
    X["il_mode"] = t22.il_mode;
    X["il_slices_p"] = std::to_string(t22.il_slices_p);
    X["il_slices_t"] = std::to_string(t22.il_slices_t);
    X["il_t_p_s"] = f6(t22.il_t_p);
    X["il_t_t_s"] = f6(t22.il_t_t);
    X["il_work_p"] = f6(t22.il_work_p);
    X["il_work_t"] = f6(t22.il_work_t);
    X["il_closed_by"] = t22.il_closed_by == 1 ? "primal" : t22.il_closed_by == 2 ? "tree" : "-";
  }

  void finish(const std::string &statusIn, int64_t lbIn) {
    if (xsink && !o.xred_inner && (x23.status == "ran" || xsink->nodeBlocks)) xredTail("none", "open", {});   // (decided runs wrote theirs)
    std::string status = statusIn;
    int64_t lb = lbIn;
    if (o.xcheck_gate && x23.xcheckFail && status == "optimal") {   // the tools' certificate failed the independent check
      std::fprintf(stderr, "UNCERTIFIED %s: the xred certificate failed xcheck; status xcheck-fail\n", in.name.c_str());
      status = "xcheck-fail";
      const int64_t W = in.totalWeight();
      lb = std::max<int64_t>({D.l1, D.l2, M1 > 0 ? static_cast<int64_t>((W + M1 - 1) / M1) : 0});   // the bounds without the tools' claim
    }
    R.zg_mode = o.zg;
    R.preset_gip_used = o.gip;
    // the root closure's certificate (sites that know it set it; the bound closures here)
    if (R.root_closed && R.root_cert.empty()) {
      std::string v = R.root_closed_by == "graph" ? std::string(certOfVerdict(R.gf_root_verdict)) : "none";
      if (v == "mip" && o.gip_check) v = "bound";   // graphRoot then closed only by its packing meeting the root bound
      R.root_cert = v != "none" ? v : "bound";
    }
    if (status == "optimal" && !R.root_closed) R.root_cert = "tree";
    if (R.root_cert == "mip") mipDump(std::vector<int64_t>(in.d.begin(), in.d.end()), ub.load() - 1, "root", R.root_closed_by);
    R.status = status;
    R.ub = ub.load();
    R.lb = status == "optimal" ? R.ub : lb;
    R.time = elapsed();
    R.pool_size = pool.size();
    R.solution_valid = !R.solution.empty() && validSolution(in, R.solution) && static_cast<int64_t>(R.solution.size()) == R.ub;
    if (csv) std::fclose(csv);
    csv = nullptr;
    if (fixCsv) std::fclose(fixCsv);
    fixCsv = nullptr;
    fill21(status);
  }
};

}  // namespace

EnumSet enumeratePatterns(const Instance &in, const EnumInput &I) {
  EnumSet E;
  const size_t n = in.n();
  const std::vector<double> &y = I.y;
  const bool exact = !I.p_int.empty();
  if (exact ? I.p_int.size() != n : y.size() != n + I.rows.size()) return E;
  if (I.cap.size() != n || I.rhs.size() != n) return E;
  const double S = std::ldexp(1.0, 30);
  std::vector<int64_t> p(n), m(n);
  for (size_t i = 0; i < n; ++i) {
    m[i] = std::max<int64_t>(0, std::min(I.cap[i], in.c / in.w[i]));
    if (exact) { p[i] = I.p_int[i]; continue; }
    if (y[i] > 1024.0) { E.status = "clip"; return E; }
    p[i] = static_cast<int64_t>(std::floor(std::ldexp(std::max(0.0, y[i]), 30)));
  }
  std::vector<kern::EnumTerm> terms;
  for (size_t r = 0; !exact && r < I.rows.size(); ++r) {
    const PairRow &pr = I.rows[r];
    const double sg = y[n + r];
    const size_t i = static_cast<size_t>(pr.i), j = static_cast<size_t>(pr.j);
    if (std::fabs(sg) > 1024.0) { E.status = "clip"; return E; }
    const int64_t v = static_cast<int64_t>(std::ceil(std::ldexp(sg, 30)));
    if (pr.k > 0) {
      if (pr.sense == 'L' && pr.rhs <= 1e-9) m[i] = std::min<int64_t>(m[i], pr.k - 1);
      else if (v != 0) terms.push_back({kern::kEnumCount, pr.i, pr.i, pr.k, v});
      continue;
    }
    const bool apart = pr.sense == 'L' && pr.rhs <= 1e-9;
    const bool together = pr.sense == 'G' && pr.rhs >= 1 - 1e-9 && I.rhs[i] == 1 && I.rhs[j] == 1;
    if (apart) { terms.push_back({kern::kEnumApart, pr.i, pr.j, 1, 0}); continue; }
    if (together) terms.push_back({kern::kEnumTogether, pr.i, pr.j, 1, 0});
    if (v != 0) terms.push_back({kern::kEnumPair, pr.i, pr.j, 1, v});
  }
  std::set<std::vector<int32_t>> forbidden(I.forbidden.begin(), I.forbidden.end());
  const int64_t thr = exact ? I.thr_int : static_cast<int64_t>(std::floor(S * (1.0 - I.beta - 1e-9))) - in.nMax();
  const bool slackF = I.M1 > 0 && I.sigma < std::numeric_limits<int64_t>::max() / 8;
  std::vector<int32_t> a(n, 0);
  const kern::EnumEmit emit = [&](int nnz, const int32_t *idx, const int64_t *cnt, int64_t value) {
    if (exact) {   // the kernel's value is p_int·a, exact: only the slack and forbidden filters remain
      int64_t load = 0;
      for (int q = 0; q < nnz; ++q) { a[static_cast<size_t>(idx[q])] = static_cast<int32_t>(cnt[q]); load += cnt[q] * in.w[static_cast<size_t>(idx[q])]; }
      if (value >= I.thr_int && !(slackF && I.M1 - load > I.sigma) && !forbidden.count(a)) {
        ++E.kept;
        if (I.sink) I.sink(a); else E.pats.push_back(a);
      }
      for (int q = 0; q < nnz; ++q) a[static_cast<size_t>(idx[q])] = 0;
      return true;
    }
    double v = 0;
    int64_t load = 0;
    for (int q = 0; q < nnz; ++q) {
      a[static_cast<size_t>(idx[q])] = static_cast<int32_t>(cnt[q]);
      v += static_cast<double>(cnt[q]) * y[static_cast<size_t>(idx[q])];
      load += cnt[q] * in.w[static_cast<size_t>(idx[q])];
    }
    for (size_t r = 0; r < I.rows.size(); ++r)
      if (cg::rowHits(I.rows[r], a)) v += y[n + r];
    if (1.0 - v <= I.beta + 1e-9 && !(slackF && I.M1 - load > I.sigma) && !forbidden.count(a)) {
      ++E.kept;
      if (I.sink) I.sink(a); else E.pats.push_back(a);
    }
    for (int q = 0; q < nnz; ++q) a[static_cast<size_t>(idx[q])] = 0;
    return true;
  };
  kern::Limits lim;
  lim.max_seconds = I.time;
  kern::EnumOut eo;
  if (kern::fitsSmall(static_cast<int>(n), in.c, in.w.data()))
    kern::enumknapSolveSmall(static_cast<int>(n), in.c, p.data(), in.w.data(), m.data(), terms, thr, I.K, lim, emit, eo);
  else
    kern::enumknapSolveLarge(static_cast<int>(n), in.c, p.data(), in.w.data(), m.data(), terms, thr, I.K, lim, emit, eo);
  E.kernelCount = eo.count;
  E.nodes = eo.nodes;
  E.dp = eo.dp;
  E.status = eo.status == kern::kOk ? "ok" : eo.capped ? "cap" : eo.limit ? "limit" : "error";
  return E;
}

CoverIpResult coverIp(const Instance &in, const std::vector<std::vector<int32_t>> &pats, const std::vector<int64_t> &rhs, int64_t T,
                      long nodeLimit, double timeLimit) {
  CoverIpResult C;
  const size_t n = in.n();
  bool anyDemand = false;
  for (size_t i = 0; i < n; ++i) anyDemand |= rhs[i] > 0;
  if (!anyDemand) { C.verdict = T >= 0 ? "optimal" : "infeasible"; C.obj = 0; return C; }
  if (pats.empty() || T <= 0) { C.verdict = "infeasible"; return C; }   // (HiGHS reports an empty model as "Empty")
  lp::LpOptions lo;
  lo.mip_presolve = pats.size() <= 20000;
  auto B = lp::makeBackend("highs", lo);
  if (!B) return C;
  std::vector<int> row(n, -1);
  int nr = 0;
  for (size_t i = 0; i < n; ++i)
    if (rhs[i] > 0) { row[i] = nr++; B->addRow({}, 'G', static_cast<double>(rhs[i])); }
  std::vector<lp::SparseCol> cols(pats.size());
  std::vector<double> cost(pats.size(), 1.0), ubs(pats.size());
  for (size_t q = 0; q < pats.size(); ++q) {
    const auto &pt = pats[q];
    int64_t ubv = INT64_MAX;
    for (size_t i = 0; i < n; ++i) {
      if (pt[i] == 0) continue;
      ubv = std::min<int64_t>(ubv, std::max<int64_t>(0, rhs[i]) / pt[i]);
      if (row[i] >= 0) { cols[q].idx.push_back(row[i]); cols[q].val.push_back(pt[i]); }
    }
    ubs[q] = static_cast<double>(std::max<int64_t>(0, ubv == INT64_MAX ? 0 : ubv));
  }
  const int first = B->addColumns(cols, cost, ubs);
  std::vector<int> ic(pats.size());
  for (size_t q = 0; q < pats.size(); ++q) ic[q] = first + static_cast<int>(q);
  lp::SparseRow card;
  for (int j : ic) { card.idx.push_back(j); card.val.push_back(1.0); }
  B->addRow(card, 'L', static_cast<double>(T));
  const lp::Status st = B->solveInteger(ic, nodeLimit, timeLimit);
  if (st == lp::Status::Infeasible) { C.verdict = "infeasible"; return C; }
  if (st != lp::Status::Optimal && st != lp::Status::Limit) return C;
  const auto &x = B->primal();
  std::vector<int64_t> r = rhs;
  for (size_t q = 0; q < pats.size(); ++q)
    for (long t = 0; t < std::lround(x[static_cast<size_t>(ic[q])]); ++t) {
      C.bins.push_back(pats[q]);
      for (size_t i = 0; i < n; ++i) r[i] -= pats[q][i];
    }
  bool covered = static_cast<int64_t>(C.bins.size()) <= T;
  for (size_t i = 0; i < n; ++i) covered &= r[i] <= 0;
  if (!covered) { C.bins.clear(); return C; }
  C.obj = static_cast<double>(C.bins.size());
  // HiGHS stops at a relative gap of 1e-4: below 5000 bins that is less than one bin, so "optimal" is exact
  C.verdict = st == lp::Status::Optimal && C.bins.size() < 5000 ? "optimal" : "limit-inc";
  return C;
}


// the Wentges centre of a node from its parent's final duals pd over the parent's rows [items n | parentRows | parentCuts]:
// the item rows, each parent branching row at its own slot (the node's first rows are the parent's; checked by identity), each parent
// cut at the slot of the same cut in the node's list (identity: types, multipliers, denominator); 0 for the node's new rows and cuts —
// as strong branching does
std::vector<double> childCentre(size_t n, const std::vector<double> &pd, const std::vector<cg::PairRow> &parentRows,
                                const std::vector<cg::SrRow> &parentCuts, const std::vector<cg::PairRow> &rows,
                                const std::vector<cg::SrRow> &cuts) {
  std::vector<double> c(n + rows.size() + cuts.size(), 0.0);
  const size_t mp = parentRows.size();
  for (size_t i = 0; i < n && i < pd.size(); ++i) c[i] = pd[i];
  for (size_t p = 0; p < mp && p < rows.size() && n + p < pd.size(); ++p) {
    const cg::PairRow &a = parentRows[p], &b = rows[p];
    if (a.i == b.i && a.j == b.j && a.k == b.k && a.sense == b.sense) c[n + p] = pd[n + p];
  }
  std::vector<char> used(parentCuts.size(), 0);
  for (size_t k = 0; k < cuts.size(); ++k)
    for (size_t j = 0; j < parentCuts.size(); ++j) {
      const cg::SrRow &a = parentCuts[j], &b = cuts[k];
      if (used[j] || a.S != b.S || a.u != b.u || a.q != b.q) continue;
      used[j] = 1;
      if (n + mp + j < pd.size()) c[n + rows.size() + k] = pd[n + mp + j];
      break;
    }
  return c;
}

bool validSolution(const Instance &in, const Bins &bins) {
  std::vector<int64_t> cov(in.n(), 0);
  for (const auto &b : bins) {
    if (b.size() != in.n()) return false;
    int64_t l = 0;
    for (size_t i = 0; i < in.n(); ++i) {
      if (b[i] < 0) return false;
      l += static_cast<int64_t>(b[i]) * in.w[i];
      cov[i] += b[i];
    }
    if (l > in.c) return false;
  }
  for (size_t i = 0; i < in.n(); ++i)
    if (cov[i] < in.d[i]) return false;
  return true;
}

bool BpOptions::set(const std::string &k, const std::string &v) {
  char *end = nullptr;
  auto num = [&](double &x) { x = std::strtod(v.c_str(), &end); return end && *end == '\0' && !v.empty(); };
  auto inum = [&](int &x) { long t = std::strtol(v.c_str(), &end, 10); x = static_cast<int>(t); return end && *end == '\0' && !v.empty(); };
  double t;
  if (k == "branching") { branching = v; return v == "pair" || v == "column"; }
  if (k == "count_branching") { if (v == "on") { count_branching = true; return true; } if (v == "off") { count_branching = false; return true; } return false; }
  if (k == "theta") return num(theta);
  if (k == "dive") { dive = v; return v == "prefix" || v == "lds" || v == "off"; }
  if (k == "dive_score") { dive_score = v; return v == "D" || v == "lambda" || v == "L2"; }
  if (k == "dive_nodes_root") return inum(dive_nodes_root);
  if (k == "dive_nodes") return inum(dive_nodes);
  if (k == "lds_backtracks") return inum(lds_backtracks);
  if (k == "primal_share") return num(primal_share);
  if (k == "cover_time") return num(cover_time);
  if (k == "cover_nodes") {   // a number: the root cover MIP's node limit; off / on: the cover heuristic at tree nodes
    if (v == "off") { cover_tree = false; return true; }
    if (v == "on") { cover_tree = true; return true; }
    if (!num(t)) return false;
    cover_nodes = static_cast<long>(t);
    return true;
  }
  if (k == "pf_skip_ss_c") return num(pf_skip_ss_c);
  if (k == "dive_beta_fixed") { if (v == "on") { dive_beta_fixed = true; return true; } if (v == "off") { dive_beta_fixed = false; return true; } return false; }
  if (k == "cover_max_cols") return inum(cover_max_cols);
  if (k == "cover_time_node") return num(cover_time_node);
  if (k == "cover_nodes_node") { if (!num(t)) return false; cover_nodes_node = static_cast<long>(t); return true; }
  if (k == "eta") return num(eta);
  if (k == "cover_lp") { cover_lp = v; return v == "highs"; }
  if (k == "cover_mode") { cover_mode = v; return v == "mip" || v == "lp"; }
  if (k == "enum_finish") { if (v == "on") { finish = "list"; return true; } if (v == "off") { finish = "off"; return true; } return false; }
  if (k == "finish") { finish = v; return v == "graph" || v == "list" || v == "off"; }
  if (k == "gf_root") { if (v == "on") { gf_root = true; return true; } if (v == "off") { gf_root = false; return true; } return false; }
  if (k == "gf_target") { if (!num(t)) return false; gf_target = static_cast<long>(t); return true; }
  if (k == "gf_ip_time") return num(gf_ip_time);
  if (k == "gf_ip_time_node") return num(gf_ip_time_node);
  if (k == "gf_time") return num(gf_time);
  if (k == "gf_time_node") return num(gf_time_node);
  if (k == "preset") {
    // tools-one-slice = engine + xred = root; tools-after-portfolio = tools-one-slice + xsearch in two slices (0.5 s before the root CG, the rest of
    // xsearch_s after the root phase when the instance is still open at σ = 0)
    if (v == "tools-one-slice" || v == "tools-after-portfolio" || v == "default") {
      if (!set("preset", "engine")) return false;
      preset = v;
      if (!set("xred", "root")) return false;
      if ((v == "tools-after-portfolio" || v == "default") && !set("xsearch_slice0", "0.5")) return false;
      // default = the default = tools-after-portfolio + backdoor peeling + the σ = 0 portfolio order
      if (v == "default" && (!set("bd", "on") || !set("pf_sigma0_first", "on"))) return false;
      return true;
    }
    preset = v;
    // decision-stop = final + node_stop = decision + node_pricer = auto + precision mode + the safeguard of, set here so
    // that later --set keys override them (F2np: --set preset=decision-stop --set precision=off)
    if (v == "decision-stop" || v == "split-pricer" || v == "root-cut-loop" || v == "engine-ablation" || v == "engine")
      for (const char *kv : {"node_stop=decision", "node_pricer=auto", "precision=on", "safeguard=v19", "decision_stall_tight=20"}) {
        const std::string s = kv;
        const size_t eq = s.find('=');
        if (!set(s.substr(0, eq), s.substr(eq + 1))) return false;
      }
    // split-pricer = decision-stop + (split pricer) + (cuts at the root and target nodes) + (restarts, exact residual finish, no
    // dives at σ = 0 tree nodes) + (portfolio FFD/BFD at σ = 0, proof side = the root graph IP only (zg = ip, set at the root),
    // deterministic safeguard v20)
    if (v == "split-pricer")
      for (const char *kv : {"node_pricer=split", "split_cuts=tree", "root_restarts=20", "residual_exact=60", "dive_nodes_sigma0=off", "pf_sigma0=on",
                             "safeguard=v20", "zg_ip_time=10", "proof_gate=20000"}) {
        const std::string s = kv;
        const size_t eq = s.find('=');
        if (!set(s.substr(0, eq), s.substr(eq + 1))) return false;
      }
    // root-cut-loop = PC (decision-stop + split pricer + cuts at the root and at target nodes) + the root cut loop (15 rounds, 30 % of the
    // time left after the root CG, 4 rounds at z_RMP <= T, sizes 3-5) and node rounds <= 1 + the dive share 0.35 at σ = 0 tree
    // nodes + 2 vertex restarts (after the cut loop, when the root dive failed), no exact residual finish + the split-pricer keys kept:
    // SS skipped at σ = 0 (FFD = L1 + 1), the root graph IP only (zg = ip at the root, <= 2e4 arcs, 10 s), safeguard v19 (from decision-stop)
    if (v == "root-cut-loop" || v == "engine-ablation" || v == "engine")
      for (const char *kv : {"node_pricer=split", "split_cuts=tree", "cut_root_rounds=15", "cut_root_budget=0.3", "cut_stall_rounds=4", "cut_sizes=345",
                             "cut_rounds_node=1", "dive_share_sigma0=0.35", "root_restarts=2", "residual_exact=0", "pf_sigma0=on", "zg_ip_time=10",
                             "proof_gate=20000"}) {
        const std::string s = kv;
        const size_t eq = s.find('=');
        if (!set(s.substr(0, eq), s.substr(eq + 1))) return false;
      }
    // A': engine-ablation = root-cut-loop + the strict-below rule (δ = 1e-6 max(1, T)) + one
    // pricing call before a target stop + the portfolio capacity rule (FFD / BFD only at c > 1e5) + the dive budget with the fixed bins
    // (Corollary 5) + no cover heuristic at tree nodes: + the SS portfolio at σ = 0 (pf_sigma0=off), whose
    // bins warm-start the RMP (AI/ANI-1002 roots 228 -> 165 s and 279 -> 182 s)
    if (v == "engine-ablation" || v == "engine")
      for (const char *kv : {"target_below=converge", "target_below_rel=1e-6", "target_min_price=1", "pf_skip_ss_c=1e5", "dive_beta_fixed=on",
                             "cover_nodes=off", "pf_sigma0=off"}) {
        const std::string s = kv;
        const size_t eq = s.find('=');
        if (!set(s.substr(0, eq), s.substr(eq + 1))) return false;
      }
    // engine = engine = engine-ablation + (safeguard v20, node cut rounds only
    // after a lifting root loop) + K1 with the E1 k (price_k = 30); P1, P2 + I1 and N1 / N2 tie engine on their target groups and are not
    // adopted (they stay switches)
    if (v == "engine")
      for (const char *kv : {"safeguard=v20", "cut_nodes=root-lift", "price_k=30"}) {
        const std::string s = kv;
        const size_t eq = s.find('=');
        if (!set(s.substr(0, eq), s.substr(eq + 1))) return false;
      }
    return v == "off" || v == "sigma-branch" || v == "decision-stop" || v == "split-pricer" || v == "root-cut-loop" || v == "engine-ablation" || v == "engine";
  }
  if (k == "cut_root_budget") return num(cut_root_budget);   // /
  if (k == "cut_stall_rounds") return inum(cut_stall_rounds);
  if (k == "cut_sizes") { if (!inum(cut_sizes)) return false; return cut_sizes == 3 || cut_sizes == 345; }
  if (k == "dive_share_sigma0") return num(dive_share_sigma0);
  if (k == "root_pricer") { root_pricer = v; return v == "default" || v == "sigma-k"; }
  if (k == "root_k") return inum(root_k);
  if (k == "root_tau") return num(root_tau);
  if (k == "strong_branch") return inum(strong_branch);
  auto onoff = [&](bool &b) { if (v == "on") { b = true; return true; } if (v == "off") { b = false; return true; } return false; };
  if (k == "cut_nodes") { cut_nodes = v; return v == "all" || v == "root-lift"; }
  if (k == "rm_mip") return onoff(rm_mip);
  if (k == "rm_mip_s") return num(rm_mip_s);
  if (k == "rm_mip_frac") return num(rm_mip_frac);
  if (k == "pps") return onoff(pps);
  if (k == "pps_k") return inum(pps_k);
  if (k == "pps_items") return inum(pps_items);
  if (k == "pps_dfs_nodes") { if (!num(t)) return false; pps_dfs_nodes = static_cast<long long>(t); return true; }
  if (k == "pps_shift_cap") { if (!num(t)) return false; pps_shift_cap = static_cast<long>(t); return true; }
  if (k == "pps_recover_every") { if (!num(t) || t < 1) return false; pps_recover_every = static_cast<long>(t); return true; }
  if (k == "pps_restart_unit") { if (!num(t) || t < 1) return false; pps_restart_unit = static_cast<long>(t); return true; }
  if (k == "pps_budget") return num(pps_budget);
  if (k == "cut_loop") { cut_loop = v; return v == "stall" || v == "budget"; }
  if (k == "cut_root_budget_lift") return num(cut_root_budget_lift);
  if (k == "cut_cleanup") return onoff(cut_cleanup);
  if (k == "cut_sep45") { cut_sep45 = v; return v == "anchor" || v == "complete"; }
  if (k == "sep_work") return num(sep_work);
  if (k == "cut_node_cap") return inum(cut_node_cap);
  if (k == "interleave") return onoff(interleave);
  if (k == "xred") { xred = v; return v == "off" || v == "root" || v == "root+nodes"; }
  if (k == "xred_work") return num(xred_work);
  if (k == "xred_s") return num(xred_s);
  if (k == "xred_node_work") return num(xred_node_work);
  if (k == "xred_kernel") return inum(xred_kernel);
  if (k == "xred_dfs_s") return num(xred_dfs_s);
  if (k == "xsearch") return onoff(xsearch);
  if (k == "xsearch_s") return num(xsearch_s);
  if (k == "xsearch_slice0") return num(xsearch_slice0);
  if (k == "xsearch_blocker") return onoff(xsearch_blocker);
  if (k == "xsearch_diag") return onoff(xsearch_diag);
  if (k == "xsearch_nodes") { if (!num(t)) return false; xsearch_nodes = static_cast<long long>(t); return true; }
  if (k == "xred_dfs_nodes") { if (!num(t)) return false; xred_dfs_nodes = static_cast<long long>(t); return true; }
  if (k == "xred_log") { xred_log = v; return true; }
  if (k == "xred_only") return onoff(xred_only);
  if (k == "bd") { bd = v; return v == "off" || v == "on"; }
  if (k == "bd_s") return num(bd_s);
  if (k == "bd_finish_s") return num(bd_finish_s);
  if (k == "bd_kernel") return inum(bd_kernel);
  if (k == "bd_beam") return inum(bd_beam);
  if (k == "bd_maxD") return inum(bd_maxD);
  if (k == "bd_maxconf") return inum(bd_maxconf);
  if (k == "bd_maxcand") return inum(bd_maxcand);
  if (k == "bd_rollout") return onoff(bd_rollout);
  if (k == "bd_rollout_k") return inum(bd_rollout_k);
  if (k == "bd_rollout_depth") return inum(bd_rollout_depth);
  if (k == "bd_rollout_singles") return inum(bd_rollout_singles);
  if (k == "bd_only") return onoff(bd_only);
  if (k == "bd_log") { bd_log = v; return true; }
  if (k == "pf_sigma0_first") return onoff(pf_sigma0_first);
  if (k == "price_k_dive") return inum(price_k_dive) && price_k_dive >= 0;
  if (k == "slice0_work") return num(slice0_work);
  if (k == "slice_cap_work") return num(slice_cap_work);
  if (k == "test_il_stop") { if (!num(t)) return false; test_il_stop = static_cast<long>(t); return true; }
  if (k == "root_iters_csv") { root_iters_csv = v; return true; }
  if (k == "cuts_csv") { cuts_csv = v; return true; }
  if (k == "events_csv") { events_csv = v; return true; }
  if (k == "check_every") { if (!num(t)) return false; check_every = static_cast<long>(t); return true; }
  if (k == "safeguard") { safeguard = v; return v == "v18" || v == "v19" || v == "v20"; }
  if (k == "decision_floor") return num(decision_floor);
  if (k == "decision_first") return num(decision_first);
  if (k == "node_probe") { if (v == "on") { node_probe = true; return true; } if (v == "off") { node_probe = false; return true; } return false; }
  if (k == "probe_iters") return inum(probe_iters);
  if (k == "probe_time") return num(probe_time);
  if (k == "node_pricer") { node_pricer = v; return v == "window" || v == "sigma" || v == "auto" || v == "split"; }
  if (k == "pricer_tarc") return num(pricer_tarc);
  if (k == "pricer_tcell") return num(pricer_tcell);
  if (k == "sigma_bits") return inum(sigma_bits);
  if (k == "node_mask") { if (v == "on") { node_mask = true; return true; } if (v == "off") { node_mask = false; return true; } return false; }
  if (k == "sigma_compact") return num(sigma_compact);
  if (k == "mask_cap_gb") return num(mask_cap_gb);
  if (k == "preset_gip") { preset_gip = v; return v == "highs" || v == "gcheck"; }
  if (k == "gip") { gip = v; return v == "highs" || v == "gcheck"; }
  if (k == "zg") { zg = v; return v == "off" || v == "slices" || v == "thread" || v == "ip"; }
  if (k == "proof_gate") return num(proof_gate);
  if (k == "zg_ip_time") return num(zg_ip_time);
  if (k == "mip") { if (v == "on") { mip = true; return true; } if (v == "off") { mip = false; gf_root = false; return true; } return false; }
  if (k == "xcheck_gate") { if (v == "on") { xcheck_gate = true; return true; } if (v == "off") { xcheck_gate = false; return true; } return false; }
  if (k == "test_xcheck_corrupt") { if (v == "on") { test_xcheck_corrupt = true; return true; } if (v == "off") { test_xcheck_corrupt = false; return true; } return false; }
  if (k == "gip_check") { if (v == "on") { gip_check = true; return true; } if (v == "off") { gip_check = false; return true; } return false; }
  if (k == "gf_ip_max") { if (!num(t)) return false; gf_ip_max = static_cast<long>(t); return true; }
  if (k == "gf_mem_gb") return num(gf_mem_gb);
  if (k == "gf_presolve_max") { if (!num(t)) return false; gf_presolve_max = static_cast<long>(t); return true; }
  if (k == "gf_ip_lp") { gf_ip_lp = v; return v == "highs"; }
  if (k == "gf_cuts") { if (v == "on") { gf_cuts = true; return true; } if (v == "off") { gf_cuts = false; return true; } return false; }
  if (k == "gf_cut_time") return num(gf_cut_time);
  if (k == "gf_cut_time_node") return num(gf_cut_time_node);
  if (k == "gf_cuts_nodes") { if (v == "on") { gf_cuts_nodes = true; return true; } if (v == "off") { gf_cuts_nodes = false; return true; } return false; }
  if (k == "gf_root_ip_max") { if (!num(t)) return false; gf_root_ip_max = static_cast<long>(t); return true; }
  if (k == "gf_root_ip_time") return num(gf_root_ip_time);
  if (k == "fix") { if (v == "on") { fix = true; return true; } if (v == "off") { fix = false; return true; } return false; }
  if (k == "fix_eps") return num(fix_eps);
  if (k == "fix_margin") return num(fix_margin);
  if (k == "fix_weights") { fix_weights = v; return v == "lambda" || v == "uniform"; }
  if (k == "fix_rounds") return inum(fix_rounds);
  if (k == "fix_shrink") return num(fix_shrink);
  if (k == "fix_budget") return num(fix_budget);
  if (k == "fix_rounds_root") return inum(fix_rounds_root);
  if (k == "fix_time") return num(fix_time);
  if (k == "fix_time_node") return num(fix_time_node);
  if (k == "fix_lp_time") return num(fix_lp_time);
  if (k == "fix_lp_time_node") return num(fix_lp_time_node);
  if (k == "fix_lp_max") { if (!num(t)) return false; fix_lp_max = static_cast<long>(t); return true; }
  if (k == "fix_targeted") { if (v == "on") { fix_targeted = true; return true; } if (v == "off") { fix_targeted = false; return true; } return false; }
  if (k == "fix_targeted_arcs") return inum(fix_targeted_arcs);
  if (k == "fix_csv") { fix_csv = v; return true; }
  if (k == "mip_dump") { mip_dump = v; return true; }
  if (k == "enum_beta_max") return num(enum_beta_max);
  if (k == "K_enum") { if (!num(t)) return false; K_enum = static_cast<long>(t); return true; }
  if (k == "enum_time") return num(enum_time);
  if (k == "enum_ip_time") return num(enum_ip_time);
  if (k == "enum_ip_nodes") { if (!num(t)) return false; enum_ip_nodes = static_cast<long>(t); return true; }
  if (k == "fix_nodes") { if (v == "on") { fix_nodes = true; return true; } if (v == "off") { fix_nodes = false; return true; } return false; }
  if (k == "cert_sigma0") { if (v == "on") { cert_sigma0 = true; return true; } if (v == "off") { cert_sigma0 = false; return true; } return false; }
  if (k == "search") { search = v; return v == "alt" || v == "off"; }
  if (k == "slice") return num(slice);
  if (k == "slice_growth") { if (v == "on") { slice_growth = true; return true; } if (v == "off") { slice_growth = false; return true; } return false; }
  if (k == "slice0") return num(slice0);
  if (k == "slice_cap") return num(slice_cap);
  if (k == "root_share") { if (v == "off") { root_share = 0; return true; } return num(root_share); }
  if (k == "gf_ip_time_primal") return num(gf_ip_time_primal);
  if (k == "cut_round_time") return num(cut_round_time);
  if (k == "space") { space = v; return v == "graph" || v == "full"; }
  if (k == "fixlp") { fixlp = v; return v == "cg" || v == "compact"; }
  if (k == "arc_tests") return inum(arc_tests);
  if (k == "arc_test_max") { if (!num(t)) return false; arc_test_max = static_cast<long>(t); return true; }
  if (k == "arc_test_time") return num(arc_test_time);
  if (k == "arc_test_lp") { arc_test_lp = v; return v == "cg" || v == "ipm" || v == "simplex"; }
  if (k == "node_gfix") { if (v == "on") { node_gfix = true; return true; } if (v == "off") { node_gfix = false; return true; } return false; }
  if (k == "dfs_dive") { if (v == "on") { dfs_dive = true; return true; } if (v == "off") { dfs_dive = false; return true; } return false; }
  if (k == "dfs_backtracks") return inum(dfs_backtracks);
  if (k == "cuts") { cuts = v; return v == "cap" || v == "root" || v == "tree" || v == "off"; }
  if (k == "cut_per_round") return inum(cut_per_round);
  if (k == "cut_node_rounds") return inum(cut_node_rounds);
  if (k == "cut_root_rounds") return inum(cut_root_rounds);
  if (k == "cut_node_time") return num(cut_node_time);
  if (k == "cut_stall_tol") return num(cut_stall_tol);
  if (k == "split_cuts") { split_cuts = v; return v == "off" || v == "root" || v == "tree" || v == "nodes"; }
  if (k == "pricer_bench") { pricer_bench = v; return true; }
  if (k == "pricer_bench_nodes") { if (!num(t)) return false; pricer_bench_nodes = static_cast<long>(t); return true; }
  if (k == "root_restarts") return inum(root_restarts);
  if (k == "restart_test") { if (v == "on") { restart_test = true; return true; } if (v == "off") { restart_test = false; return true; } return false; }
  if (k == "residual_exact") return inum(residual_exact);
  if (k == "residual_time") return num(residual_time);
  if (k == "residual_nodes") { if (!num(t)) return false; residual_nodes = static_cast<long long>(t); return true; }
  if (k == "dive_nodes_sigma0") { if (v == "on") { dive_nodes_sigma0 = true; return true; } if (v == "off") { dive_nodes_sigma0 = false; return true; } return false; }
  if (k == "pf_sigma0") { if (v == "on") { pf_sigma0 = true; return true; } if (v == "off") { pf_sigma0 = false; return true; } return false; }
  if (k == "decision_floor_it") { if (!num(t)) return false; decision_floor_it = static_cast<long>(t); return true; }
  if (k == "decision_first_it") { if (!num(t)) return false; decision_first_it = static_cast<long>(t); return true; }
  if (k == "cut_rounds_node") return inum(cut_rounds_node);
  if (k == "j0_csv") { j0_csv = v; return true; }
  if (k == "split") { split = v; return v == "search" || v == "off"; }
  if (k == "test_seed_singletons") { test_seed_singletons = v == "on"; return v == "on" || v == "off"; }
  if (k == "alt_primal") { if (v == "on") { alt_primal = true; return true; } if (v == "off") { alt_primal = false; return true; } return false; }
  if (k == "j0_reps") return inum(j0_reps);
  if (k == "j0_ip_time") return num(j0_ip_time);
  if (k == "compact_queue") { if (v == "on") { compact_queue = true; return true; } if (v == "off") { compact_queue = false; return true; } return false; }
  if (k == "trivial_ub") { trivial_ub = v == "on"; return v == "on" || v == "off"; }
  if (k == "primal") { if (v == "on") { primal = true; return true; } if (v == "off") { primal = false; return true; } return false; }
  if (k == "exch_tree") { exch_tree = v; return v == "unconstrained" || v == "root"; }
  if (k == "node_limit") { if (!num(t)) return false; node_limit = static_cast<long>(t); return true; }
  if (k == "run_limit") return num(run_limit);
  return cg.set(k, v);
}

BpResult solve(const Instance &in, const BpOptions &o) {
  Solver S(in, o);
  S.run();
  return std::move(S.R);
}

}  // namespace lbp::bp
