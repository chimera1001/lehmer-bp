// ColGen.cpp — see ColGen.h.
#include "lbp/ColGen.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>

#include "lbp/Bounds.h"
#include "lbp/Entropic.h"
#include "lbp/Heuristics.h"
#include "lbp/Kernels.h"
#include "lbp/LpBackend.h"
#include "lbp/Farkas.h"
#include "lbp/GraphPricer.h"
#include "lbp/NodePricer.h"
#include "lbp/Pricer.h"
#include "lbp/SplitPricer.h"

namespace lbp::cg {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
__extension__ typedef __int128 i128;

double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}


// integer lower bound from a real one (LP-solver tolerance 1e-9 relative on z)
int64_t ceilBound(double v) { return static_cast<int64_t>(std::ceil(v - 1e-6 * std::max(1.0, std::fabs(v)))); }

}  // namespace

// ------------------------------------------------------------------ InitData

namespace {

// fills D (runs, per-run times / bins, UB, patterns with run masks) from a finished portfolio
void fillFromPortfolio(InitData &D, const heur::Portfolio &P) {
  D.ub = P.ub;
  D.runs = P.names;
  D.run_t.assign(P.runs.size(), -1.0);
  D.run_ub.assign(P.runs.size(), -1);
  std::vector<std::pair<std::vector<int32_t>, uint32_t>> all;
  for (size_t r = 0; r < P.runs.size(); ++r) {
    D.run_t[r] = P.runs[r].seconds;
    if (P.runs[r].status != "ok") continue;
    const int64_t nb = P.runs[r].packing.nbins();
    D.run_ub[r] = nb;
    if (P.names[r] == "FFD") { D.ub_ffd = nb; D.ub_ssinf = nb; }
    if (P.names[r] == "SS-1") D.ub_ss1 = nb;
    if (P.names[r] == "SS-2") D.ub_ss2 = nb;
    for (const auto &b : P.runs[r].packing.bins) all.emplace_back(b, uint32_t{1} << r);
  }
  std::sort(all.begin(), all.end());
  D.best_bins.clear();
  if (P.best >= 0) D.best_bins = P.runs[static_cast<size_t>(P.best)].packing.bins;
  D.ub_bins.clear();
  for (size_t r = 0; r < P.runs.size(); ++r)
    if (P.runs[r].status == "ok" && static_cast<int>(r) != P.best && P.runs[r].packing.nbins() == P.ub) D.ub_bins.push_back(P.runs[r].packing.bins);
  D.patterns.clear();
  for (size_t k = 0; k < all.size();) {
    uint32_t mask = 0;
    size_t j = k;
    while (j < all.size() && all[j].first == all[k].first) mask |= all[j++].second;
    D.patterns.emplace_back(mask, all[k].first);
    k = j;
  }
}

void fillBounds(InitData &D, const Instance &in) {
  const double t0 = nowSec();
  D.l1 = bounds::L1(in);
  D.l2 = bounds::L2(in);
  D.lbleh1 = bounds::lehmerBound(in, 1.0).lb;
  D.t_bounds = nowSec() - t0;
}

}  // namespace

InitData computeInit(const Instance &in, double run_limit, int threads, const std::string &variants, bool staged, bool stop) {
  InitData D;
  fillBounds(D, in);
  const double t0 = nowSec();
  heur::Portfolio P = heur::runPortfolio(in, heur::variantsByName(variants), run_limit, threads,
                                         staged || stop ? std::max(D.l1, D.l2) : -1, staged);
  D.t_portfolio = nowSec() - t0;
  fillFromPortfolio(D, P);
  return D;
}

InitData computeInitFfd(const Instance &in, const std::string &variants) {
  InitData D;
  fillBounds(D, in);
  const double t0 = nowSec();
  heur::Packing f = heur::ffd(in);
  D.t_portfolio = nowSec() - t0;
  const auto V = heur::variantsByName(variants);
  for (const auto &v : V) D.runs.push_back(v.name);
  D.run_t.assign(V.size(), -1.0);
  D.run_ub.assign(V.size(), -1);
  const size_t r = static_cast<size_t>(std::find(D.runs.begin(), D.runs.end(), "FFD") - D.runs.begin());
  D.ub = D.ub_ffd = D.ub_ssinf = f.nbins();
  if (r < V.size()) { D.run_t[r] = D.t_portfolio; D.run_ub[r] = f.nbins(); }
  D.best_bins = f.bins;
  std::set<std::vector<int32_t>> pats(f.bins.begin(), f.bins.end());
  for (const auto &b : pats) D.patterns.emplace_back(r < V.size() ? uint32_t{1} << r : 0u, b);
  return D;
}

std::unique_ptr<AsyncPortfolio> startPortfolio(const Instance &in, double run_limit, int threads, const std::string &variants) {
  auto A = std::make_unique<AsyncPortfolio>();
  AsyncPortfolio *a = A.get();
  a->t_start = nowSec();
  a->th = std::thread([a, &in, run_limit, threads, variants]() {
    heur::Portfolio P = heur::runPortfolio(in, heur::variantsByName(variants), run_limit, std::max(1, threads));
    a->result.t_portfolio = nowSec() - a->t_start;
    fillFromPortfolio(a->result, P);
    a->t_wall = a->result.t_portfolio;
    a->done.store(true, std::memory_order_release);
  });
  return A;
}

void mergePortfolio(InitData &D, const InitData &F) {
  D.ub = F.ub;
  D.ub_ffd = F.ub_ffd; D.ub_ss1 = F.ub_ss1; D.ub_ss2 = F.ub_ss2; D.ub_ssinf = F.ub_ssinf;
  D.runs = F.runs;
  D.run_t = F.run_t;
  D.run_ub = F.run_ub;
  D.patterns = F.patterns;
  D.t_portfolio = F.t_portfolio;
  D.best_bins = F.best_bins;
  D.ub_bins = F.ub_bins;
}

bool InitData::save(const std::string &path) const {
  std::ofstream f(path);
  if (!f) return false;
  f.precision(17);
  f << "lbp-init 2\n" << l1 << ' ' << l2 << ' ' << lbleh1 << ' ' << ub << ' ' << ub_ffd << ' ' << ub_ss1 << ' '
    << ub_ss2 << ' ' << ub_ssinf << ' ' << t_portfolio << ' ' << t_bounds << '\n' << runs.size();
  for (const auto &r : runs) f << ' ' << r;
  f << '\n';
  for (size_t r = 0; r < runs.size(); ++r) f << (r < run_t.size() ? run_t[r] : -1.0) << ' ' << (r < run_ub.size() ? run_ub[r] : -1) << (r + 1 < runs.size() ? ' ' : '\n');
  if (runs.empty()) f << '\n';
  f << patterns.size() << '\n';
  for (const auto &p : patterns) {
    size_t nz = 0;
    for (int32_t v : p.second) nz += v != 0;
    f << p.first << ' ' << nz;
    for (size_t i = 0; i < p.second.size(); ++i)
      if (p.second[i]) f << ' ' << i << ' ' << p.second[i];
    f << '\n';
  }
  return static_cast<bool>(f);
}

bool InitData::load(const std::string &path, size_t n) {
  std::ifstream f(path);
  std::string magic;
  int ver;
  if (!(f >> magic >> ver) || magic != "lbp-init" || ver < 1 || ver > 2) return false;
  size_t nr, np;
  f >> l1 >> l2 >> lbleh1 >> ub >> ub_ffd >> ub_ss1 >> ub_ss2 >> ub_ssinf >> t_portfolio >> t_bounds >> nr;
  runs.resize(nr);
  for (auto &r : runs) f >> r;
  run_t.assign(nr, -1.0);
  run_ub.assign(nr, -1);
  if (ver >= 2)
    for (size_t r = 0; r < nr; ++r) f >> run_t[r] >> run_ub[r];
  f >> np;
  patterns.clear();
  for (size_t k = 0; k < np; ++k) {
    uint32_t mask;
    size_t nz;
    f >> mask >> nz;
    std::vector<int32_t> a(n, 0);
    for (size_t q = 0; q < nz; ++q) {
      size_t i;
      int32_t v;
      f >> i >> v;
      if (i >= n) return false;
      a[i] = v;
    }
    patterns.emplace_back(mask, std::move(a));
  }
  return static_cast<bool>(f);
}

// ------------------------------------------------------------------ arms

namespace {

void task11Defaults(CgOptions &o) {   // the default arm (commit 9c5c92a)
  o.stab = "wentges-lehmer";
  o.pricing = "sectors";
  o.stop = "task11";
  o.gap_tol = 2e-7;
  o.harvest = false;
  o.lp_method = 1;
  o.rcfix = "off";
  o.age_off_gap = -1;
}

bool parseBool(const std::string &v, bool &b) {
  if (v == "1" || v == "on" || v == "true") { b = true; return true; }
  if (v == "0" || v == "off" || v == "false") { b = false; return true; }
  return false;
}

}  // namespace

bool CgOptions::arm(const std::string &name0, CgOptions &o) {
  o = CgOptions();
  std::string name = name0;
  if (name.rfind("task11-", 0) == 0) { task11Defaults(o); name = name.substr(7); }
  if (name == "default") return true;
  if (name == "init-ffd") { o.init = "ffd"; return true; }
  if (name == "init-ss1") { o.init = "ss1"; return true; }
  if (name == "init-ss2") { o.init = "ss2"; return true; }
  if (name == "init-gibbs") { o.init = "portfolio+gibbs"; return true; }
  if (name == "init-gibbs-coarse") { o.init = "portfolio+gibbs-coarse"; return true; }
  if (name == "stab-none") { o.stab = "none"; return true; }
  if (name == "stab-wc") { o.stab = "wentges-wc"; return true; }
  if (name == "stab-lehmer") { o.stab = "wentges-lehmer"; return true; }
  if (name == "stab-entropic") { o.stab = "entropic"; return true; }
  if (name == "stab-merle") { o.stab = "dumerle"; return true; }
  if (name == "sel-all") { o.selection = "all"; return true; }
  if (name == "sel-gibbs") { o.selection = "gibbs"; return true; }
  if (name == "price-bouknap") { o.pricing = "combo+bouknap"; return true; }
  if (name == "price-split") { o.pricing = "split"; return true; }
  if (name == "price-coarse") { o.pricing = "coarse"; return true; }
  if (name == "price-sectors") { o.pricing = "sectors"; return true; }
  if (name == "kbest5") { o.pricing = "kbest"; o.K = 5; return true; }
  if (name == "kbest20") { o.pricing = "kbest"; o.K = 20; return true; }
  if (name == "harvest-off") { o.harvest = false; return true; }
  if (name == "lp-dual") { o.lp_method = 1; return true; }
  if (name == "lp-primal") { o.lp_method = 0; return true; }
  if (name == "doi-pairs") { o.doi = "pairs"; return true; }
  if (name == "doi-triples") { o.doi = "pairs+triples"; return true; }
  if (name == "budget-on") { o.slack_budget = true; return true; }
  if (name == "early-off") { o.early_stop = false; return true; }
  if (name == "cert-on") { o.entropic_cert = true; return true; }
  if (name == "highs") { o.lp = "highs"; return true; }   // default on HiGHS (decision 2026-10-06)
  return false;
}

bool CgOptions::set(const std::string &k, const std::string &v) {
  char *end = nullptr;
  auto num = [&](double &x) { x = std::strtod(v.c_str(), &end); return end && *end == '\0' && !v.empty(); };
  auto inum = [&](int &x) { long t = std::strtol(v.c_str(), &end, 10); x = static_cast<int>(t); return end && *end == '\0' && !v.empty(); };
  double t;
  if (k == "init") { init = v; return true; }
  if (k == "stab") { stab = v; return true; }
  if (k == "selection") { selection = v; return true; }
  if (k == "pricing") { pricing = v; return true; }
  if (k == "stop") { stop = v; return v == "v13" || v == "task11"; }
  if (k == "early_stop") return parseBool(v, early_stop);
  if (k == "early_tau") return num(early_tau);
  if (k == "node_stop") { node_stop = v; return v == "target" || v == "optimal" || v == "probe" || v == "decision"; }
  if (k == "decision_stall") return inum(decision_stall);
  if (k == "decision_time") return num(decision_time);
  if (k == "decision_iters") { if (!num(t)) return false; decision_iters = static_cast<long>(t); return true; }
  if (k == "decision_stall_tight") return inum(decision_stall_tight);
  if (k == "decision_tight_rel") return num(decision_tight_rel);
  if (k == "target_below") { target_below = v; return v == "off" || v == "converge"; }
  if (k == "target_below_rel") return num(target_below_rel);
  if (k == "target_min_price") return inum(target_min_price);
  if (k == "precision") return parseBool(v, prec_mode);
  if (k == "prec_delta") return num(prec_delta);
  if (k == "prec_lp_tol") return num(prec_lp_tol);
  if (k == "prec_scale") return num(prec_scale);
  if (k == "prec_eps_force") return num(prec_eps_force);
  if (k == "early_node") { early_node = v; return v == "tau" || v == "prune"; }
  if (k == "entropic_cert") return parseBool(v, entropic_cert);
  if (k == "harvest") return parseBool(v, harvest);
  if (k == "harvest_cap") return inum(harvest_cap);
  if (k == "doi") { doi = v; return v == "none" || v == "pairs" || v == "pairs+triples"; }
  if (k == "doi_m") return inum(doi_m);
  if (k == "doi_safe") return parseBool(v, doi_safe);
  if (k == "slack_budget") return parseBool(v, slack_budget);
  if (k == "rcfix") { rcfix = v; return v == "off" || v == "mark" || v == "remove"; }
  if (k == "itemfix") return parseBool(v, itemfix);
  if (k == "pair_bb_cap") { if (!num(t)) return false; pair_bb_cap = static_cast<long long>(t); return true; }
  if (k == "polluted") { polluted = v; return v == "fknap" || v == "bb"; }
  if (k == "graph_harvest") { if (!num(t)) return false; graph_harvest = static_cast<int>(t); return true; }
  if (k == "graph_heur") return parseBool(v, graph_heur);
  if (k == "farkas") return parseBool(v, farkas);
  if (k == "centre_fix") return parseBool(v, centre_fix);
  if (k == "test_stop_iter") { if (!num(t)) return false; test_stop_iter = static_cast<int>(t); return true; }
  if (k == "test_art_noise") { if (!num(t)) return false; test_art_noise = t; return true; }
  if (k == "farkas_rounds") { if (!num(t)) return false; farkas_rounds = static_cast<int>(t); return true; }
  if (k == "farkas_time") { if (!num(t)) return false; farkas_time = t; return true; }
  if (k == "dp_budget") { if (!num(t)) return false; dp_budget = t; return true; }
  if (k == "space_graph_max") { if (!num(t)) return false; space_graph_max = t; return true; }
  if (k == "graph_bits") { if (!num(t)) return false; graph_bits = static_cast<int>(t); return true; }
  if (k == "split_k") { if (!num(t) || t < 1) return false; split_k = static_cast<int>(t); return true; }
  if (k == "price_k") { if (!num(t) || t < 1) return false; price_k = static_cast<int>(t); return true; }
  if (k == "split_nodes") { if (!num(t) || t < 1) return false; split_nodes = static_cast<long long>(t); return true; }
  if (k == "slack_mode") { slack_mode = v; return v == "filter" || v == "window" || v == "full" || v == "off" || v == "auto"; }
  if (k == "portfolio") { portfolio = v; return v == "concurrent" || v == "sequential"; }
  if (k == "pf_variants") { pf_variants = v; return v == "measured" || v == "full" || v == "fit"; }
  if (k == "pf_staged") { if (v == "on") { pf_staged = true; return true; } if (v == "off") { pf_staged = false; return true; } return false; }
  if (k == "pf_stop") { if (v == "on") { pf_stop = true; return true; } if (v == "off") { pf_stop = false; return true; } return false; }
  if (k == "age_off_gap") return num(age_off_gap);
  if (k == "coarse_c") return inum(coarse_c);
  if (k == "kmax") return inum(kmax);
  if (k == "K") return inum(K);
  if (k == "K_exact") return inum(K_exact);
  if (k == "Q") return inum(Q);
  if (k == "gap_tol") return num(gap_tol);
  if (k == "bound_every") return inum(bound_every);
  if (k == "alpha0") return num(alpha0);
  if (k == "alpha_auto") return parseBool(v, alpha_auto);
  if (k == "kbest_engine") { kbest_engine = v; return true; }
  if (k == "kbest_states") { if (!num(t)) return false; kbest_states = static_cast<uint64_t>(t); return true; }
  if (k == "lp") { lp = v; return v == "highs"; }
  if (k == "lp_method") {
    if (v == "auto") { lp_method = -1; return true; }
    if (v == "primal") { lp_method = 0; return true; }
    if (v == "dual") { lp_method = 1; return true; }
    return inum(lp_method);
  }
  if (k == "age_limit") return inum(age_limit);
  if (k == "gibbs_seed") return inum(gibbs_seed);
  if (k == "seed") { if (!num(t)) return false; seed = static_cast<uint64_t>(t); return true; }
  return false;
}

// ------------------------------------------------------------------ engine

namespace {

const char *const kSolved[] = {"optimal", "early", "pruned", "resolution", "certified", "target", "safeguard"};
bool solvedStatus(const std::string &s) {
  for (const char *k : kSolved)
    if (s == k) return true;
  return false;
}

// dominance exchange column: -1 in row i, +mult in the rows of S
struct Exchange {
  int lp;
  int i;
  std::vector<std::pair<int, int>> S;
  double ub = 1e30;   // 0: present for the warm-start alignment only (not a column of this node)
};

struct Engine {
  const Instance &in;
  const InitData &D;
  const CgOptions &o;
  ColumnPool &pool;
  const NodeSpec *node;               // nullptr: root
  AsyncPortfolio *async;              // concurrent portfolio (root), merged when done
  CgResult R;
  std::unique_ptr<lp::LpBackend> B;
  std::vector<int> lpPool;            // LP column -> pool index (-1: slack / artificial / stabilization / exchange)
  std::vector<int> slackCols, artCols, merlePlus, merleMinus;
  std::unique_ptr<Pricer> P;
  std::unique_ptr<NodePricer> NP;     // tree nodes
  std::unique_ptr<GraphPricer> GP;    // tree nodes on a kept graph
  std::unique_ptr<NodePricer> NPh;    // the knapsack heuristic in front of GP
  bool gFilter = false;               // priced by the knapsack, columns filtered by membership in G
  std::unique_ptr<GraphPricer> GPf;   // fix: exact pass over G when the knapsack filter stalls
  std::unique_ptr<SplitPricer> SP;    // type-split pricing at σ = 0 nodes (Lemma 17)
  bool sigmaK = false;                // root pricing over o.root_graph (k diverse paths)
  std::unique_ptr<NodePricer> NPchk;  // the window pricer of the sampled cross-checks
  long long exactCount = 0;           // exact calls at the RMP duals (the cross-check sample counter)
  bool lastCapped = false;            // the last exact call was a capped split call
  bool lastFallback = false;          // the last exact call was the exact pass after a capped call
  PricerOptions po;                   // the node pricers' options (GPf is built lazily)
  const KeptGraph *memberG = nullptr; // the node's kept graph (LP columns must be its paths)
  // reduced cost over [items | pairs | cuts | arc row] of a dense pattern
  double rcDense(const std::vector<int32_t> &a, const std::vector<double> &y) const {
    double v = 0;
    for (size_t i = 0; i < n; ++i) v += a[i] * y[i];
    for (size_t p = 0; p < m; ++p) if (rowHits(pairs[p], a)) v += y[n + p];
    for (size_t k = 0; k < nc; ++k) v += y[n + m + k] * static_cast<double>(srCoef(cuts[k], a));
    return 1.0 - v;
  }
  std::vector<SrRow> cuts;            // subset-row cut rows, rows n + m.. n + m + nc - 1
  size_t nc = 0;
  int32_t forceArc = -1;              // the arc row, row n + m + nc
  size_t na = 0;
  std::vector<int> arcArt;            // its artificial
  bool hitsArc(const Column &c) const {
    if (forceArc < 0 || !node || !node->graph) return false;
    std::vector<int32_t> a(n, 0), arcs;
    for (const auto &e : c.entries) a[static_cast<size_t>(e.first)] = e.second;
    return node->graph->pathArcs(a, arcs) && std::find(arcs.begin(), arcs.end(), forceArc) != arcs.end();
  }
  std::unique_ptr<Ensemble> E;
  double t0 = 0;
  const size_t n;
  size_t m = 0, nr = 0;               // pair rows, rows (n + m)
  std::vector<double> rhs;            // row right-hand sides (residual demands, pair rhs)
  std::vector<int64_t> cap;           // per-type count caps of the node's patterns
  std::vector<PairRow> pairs;
  std::vector<std::pair<int, double>> bnd;   // bounded columns: (pool index, ub)
  int64_t ub;                         // incumbent
  double U;                           // upper bound on z_LP for the Lagrangian bounds
  bool lagOk = true;                  // U bounds z_LP (see the constructor)
  std::vector<double> center;         // stabilization centre (nr)
  double centerBound = -kInf;         // its Lagrangian bound
  double alpha;
  // per-RMP column state (the pool is shared by tree workers)
  std::vector<int> lpOf, ageOf;
  std::vector<char> markOf;
  // entropic stabilization
  std::vector<double> pe;
  double sEnt = 0;
  // gibbs selection
  double sGibbs = 0, var0 = -1;
  // du Merle
  double mDelta = 0, mEps = 0;
  bool merleActive = false;
  int firstPatternLp = 0;

  const bool v13;
  bool heur = false;                  // heuristic pricing stage present
  bool budget = false, eqRows = false;
  int64_t M1 = 0, winLo = 0;
  int64_t nodeLo = -1;                // the node pricer's window (load >= lo; -1 none)
  int farkasRounds = 0;
  std::vector<Exchange> exch;
  bool agingFrozen = false;

  bool merged = false;                // concurrent portfolio merged
  bool dirty = false;                 // LP modified since the last solve
  int64_t sigma = std::numeric_limits<int64_t>::max();
  int64_t off = 0;                    // fixed bins (node): bounds on the total are off + bounds on the residual
  bool targetStop = false;            // node_stop = target at a tree node
  bool decision = false;              // node_stop = decision at a tree node
  long belowIt0 = -1;                 // the iteration at which the strict-below rule fired
  long priced = 0;                    // pricing steps of this CG (target_min_price)
  long deferIt = -1;                  // the iteration of the first deferred target stop
  std::unique_ptr<GraphPricer> GPc;   // the 52-bit certification pass over cert_graph
  double epsAcc = 1e-9;               // the column-acceptance threshold (o.eps; lowered in precision mode)
  bool prec = false;                  // precision mode on
  long precIt0 = 0;
  void setEpsAcc(double e) {
    epsAcc = e;
    for (NodePricer *np : {NP.get(), NPh.get()}) if (np) np->setEps(e);
    if (SP) SP->setEps(e);
    for (GraphPricer *gp : {GP.get(), GPf.get(), GPc.get()}) if (gp) gp->setEps(e);
    R.prec_eps = R.prec_eps < 0 ? e : std::min(R.prec_eps, e);
  }
  std::vector<char> zeroUb;           // LP pattern columns parked at ub 0 by the slack filter (pricing may revive them)

  Engine(const Instance &i, const InitData &d, const CgOptions &op, ColumnPool &p, const NodeSpec *nd, AsyncPortfolio *as)
      : in(i), D(d), o(op), pool(p), node(nd), async(as), n(i.n()), ub(nd ? nd->ub : d.ub),
        U(static_cast<double>(ub > 0 ? ub - (nd ? nd->fixedBins : 0) : i.totalDemand())), alpha(op.alpha0), v13(op.stop != "task11") {
    if (node) {
      pairs = node->pairs;
      m = pairs.size();
      rhs.assign(node->rhs.begin(), node->rhs.end());
      for (const auto &pr : pairs) rhs.push_back(pr.rhs);
      cap = node->cap;
      for (const auto &pr : pairs)   // count row z_ik <= 0: no pattern with a_i >= k
        if (pr.k > 0 && pr.sense == 'L' && pr.rhs <= 1e-9) cap[static_cast<size_t>(pr.i)] = std::min<int64_t>(cap[static_cast<size_t>(pr.i)], pr.k - 1);
      sigma = node->sigma;
      M1 = node->m1;
      off = node->fixedBins;
      decision = node->tree_node && o.node_stop == "decision";
      targetStop = node->tree_node && (o.node_stop == "target" || o.node_stop == "probe" || decision);
      cuts = node->cuts;
      nc = cuts.size();
      for (const auto &c : cuts) rhs.push_back(c.rhs);
      if (node->force_arc >= 0 && node->graph) { forceArc = node->force_arc; na = 1; rhs.push_back(1.0); }
    } else {
      rhs.assign(in.d.begin(), in.d.end());
      cap.resize(n);
      for (size_t k = 0; k < n; ++k) cap[k] = std::min(in.d[k], in.c / in.w[k]);
    }
    nr = n + m + nc + na;
    // U must bound z_LP for the Lagrangian bound d·q - U nuBar. With an incumbent U = UB - fixed: if z_LP > U the
    // node is prunable and the only consequence of a too large bound is that prune. Without one (tests), total demand
    // bounds z_LP only when no 'G' branching row forces over-coverage (a count row z_01 >= 2 on an item of
    // demand 1 gave LB 6 > z_LP 2); then the Lagrangian bound is not used (Farley's needs no U).
    if (ub <= 0)
      for (const auto &pr : pairs)
        if (pr.sense == 'G' && pr.rhs > 1e-9) lagOk = false;
  }

  double elapsed() const { return nowSec() - t0; }
  // the CG's absolute deadline for the entropic machinery (AscentOptions:deadline; 0 = none)
  // (at the root the portfolio and the bounds ran on the same budget before the CG started: their time R.t_init is subtracted)
  double deadline() const { return o.time_limit > 0 ? (t0 > 0 ? t0 : nowSec()) + o.time_limit - (node ? 0.0 : R.t_init) : 0; }
  double artUse() const {   // slack + artificial columns in the current LP solution
    const auto &x = B->primal();
    double s = 0;
    for (int j : slackCols) s += x[static_cast<size_t>(j)];
    for (int j : artCols) s += x[static_cast<size_t>(j)];
    return s;
  }
  bool timeUp() const { return (o.time_limit > 0 && elapsed() > o.time_limit) || (o.abort && o.abort->load(std::memory_order_relaxed)); }

  void grow() {
    const size_t s = pool.size();
    if (lpOf.size() < s) { lpOf.resize(s, -1); ageOf.resize(s, 0); markOf.resize(s, 0); }
  }
  int64_t loadOf(const std::vector<int32_t> &a) const {
    int64_t l = 0;
    for (size_t i = 0; i < n; ++i) l += static_cast<int64_t>(a[i]) * in.w[i];
    return l;
  }
  bool inWindow(const std::vector<int32_t> &a) const { return !budget || loadOf(a) >= winLo; }
  // integer node bound from a real lower bound (v13; task11: relative 1e-6)
  int64_t ceilLB(double v) const {
    if (!std::isfinite(v)) return std::numeric_limits<int64_t>::min();
    return v13 ? static_cast<int64_t>(std::ceil(v - 1e-9)) : ceilBound(v);
  }
  double rhsDot(const std::vector<double> &y) const {
    double s = 0;
    for (size_t r = 0; r < nr; ++r) s += rhs[r] * y[r];
    return s;
  }
  // a rigorous bound on the rounding error of s·rhsDot(y) + t in double arithmetic (recursive summation:
  // |fl(Σ x_r) - Σ x_r| <= γ_nr Σ |x_r|, γ_k <= 1.01 k u, u = 2^-53; the products and the scaling add 3u per term), so that a bound
  // compared with T + 1e-9 is a certificate whatever the magnitude of the row duals (large pair / cut duals)
  double dotErr(const std::vector<double> &y, double s, double t = 0) const {
    double m = 0;
    for (size_t r = 0; r < nr; ++r) m += std::fabs(rhs[r] * y[r]);
    return 1.02 * static_cast<double>(nr + 4) * 0x1.0p-53 * (s * m + std::fabs(t)) + 0x1.0p-52 * std::fabs(s * m + t);
  }
  double rcPool(size_t k, const std::vector<double> &y) const {   // 1 - y·a over items and pair rows
    const Column &c = pool[k];
    double v = 0;
    for (const auto &e : c.entries) v += e.second * y[static_cast<size_t>(e.first)];
    for (size_t p = 0; p < m; ++p)
      if (rowHits(pairs[p], c.entries)) v += y[n + p];
    for (size_t k = 0; k < nc; ++k) v += y[n + m + k] * static_cast<double>(srCoef(cuts[k], c.entries));
    if (na && hitsArc(c)) v += y[n + m + nc];
    return 1.0 - v;
  }
  // Σ_F ub_a min(0, rc_{s y}(a)) over the bounded columns with ub > 0 (their λ_a <= ub_a terms of the dual)
  double boundedTerm(const std::vector<double> &y, double s) const {
    double t = 0;
    for (const auto &b : bnd) {
      if (b.second <= 0) continue;
      std::vector<double> ys(y);
      for (double &v : ys) v *= s;
      t += b.second * std::min(0.0, rcPool(static_cast<size_t>(b.first), ys));
    }
    return t;
  }
  // the slack / artificial columns stay dual feasible at s y (cost 10 U): y_i <= 10 U, pair 'G' <= 10 U, 'L' >= -10 U
  bool artFeasible(const std::vector<double> &y, double s) const {
    const double M = 10.0 * U;
    for (size_t i = 0; i < n; ++i)
      if (s * y[i] > M) return false;
    for (size_t p = 0; p < m; ++p)
      if (std::fabs(s * y[n + p]) > M) return false;
    return true;
  }
  // the sign of each row's multiplier (+1: >= 0, -1: <= 0, 0: free): items >= 0 (free on the root's equality rows),
  // pair / count rows by sense, cuts <= 0, the arc row >= 0; badSigns counts the wrong-signed components, clipSigns sets them to 0
  int rowSign(size_t r) const {
    if (r < n) return eqRows ? 0 : 1;
    if (r < n + m) return pairs[r - n].sense == 'L' ? -1 : 1;
    if (r < n + m + nc) return -1;
    return 1;
  }
  long badSigns(const std::vector<double> &y) const {
    long b = 0;
    for (size_t r = 0; r < nr && r < y.size(); ++r) {
      const int sg = rowSign(r);
      if ((sg > 0 && y[r] < 0) || (sg < 0 && y[r] > 0)) ++b;
    }
    return b;
  }
  void clipSigns(std::vector<double> &y) const {
    for (size_t r = 0; r < nr && r < y.size(); ++r) {
      const int sg = rowSign(r);
      if (sg > 0 && y[r] < 0) y[r] = 0;
      else if (sg < 0 && y[r] > 0) y[r] = 0;
    }
  }
  // a bound is about to be evaluated at y: false = do not use it (a wrong-signed multiplier with centre_fix on); every such
  // evaluation is counted (with centre_fix off the bound is used, as released, and `bad` reports it)
  bool signsOk(const std::vector<double> &y, bool &bad) {
    bad = badSigns(y) > 0;
    if (!bad) return true;
    ++R.sign_bad;
    if (o.sign_bad_total) o.sign_bad_total->fetch_add(1, std::memory_order_relaxed);
    return !o.centre_fix;
  }
  // Farley-type bound at the RMP duals y with nuBar(y): (y / (1 + nuBar)) is dual feasible
  double farleyAt(const std::vector<double> &y, double nuBar) {
    if (!(nuBar > -1) || !std::isfinite(nuBar)) return -kInf;
    bool bad = false;
    if (!signsOk(y, bad)) return -kInf;
    double s = 1.0 / (1.0 + nuBar);
    if (!artFeasible(y, s)) {
      if (nuBar > 0 || !artFeasible(y, 1.0)) return -kInf;
      s = 1.0;   // nuBar <= 0: y itself is dual feasible
    }
    const double bt = boundedTerm(y, s);
    return s * rhsDot(y) + bt - dotErr(y, s, bt);
  }

  void addToLp(int k) {
    grow();
    if (lpOf[static_cast<size_t>(k)] >= 0) return;
    const Column &c = pool[static_cast<size_t>(k)];
    lp::SparseCol sc;
    for (const auto &e : c.entries) { sc.idx.push_back(e.first); sc.val.push_back(e.second); }
    for (size_t p = 0; p < m; ++p)
      if (rowHits(pairs[p], c.entries)) { sc.idx.push_back(static_cast<int>(n + p)); sc.val.push_back(1.0); }
    for (size_t k = 0; k < nc; ++k) {
      const int64_t f = srCoef(cuts[k], c.entries);
      if (f) { sc.idx.push_back(static_cast<int>(n + m + k)); sc.val.push_back(static_cast<double>(f)); }
    }
    if (na && hitsArc(c)) { sc.idx.push_back(static_cast<int>(n + m + nc)); sc.val.push_back(1.0); }
    double u = 1e30;
    for (const auto &b : bnd)
      if (b.first == k) u = b.second;
    lpOf[static_cast<size_t>(k)] = B->addColumn(sc, 1.0, u);
    ageOf[static_cast<size_t>(k)] = 0;
    lpPool.push_back(k);
    dirty = true;
  }
  int addPattern(const std::vector<int32_t> &a, int kExtra = -1) {
    if (!inWindow(a)) return 0;
    auto [k, fresh] = pool.insert(a);
    if (kExtra == 0 || (kExtra == 1 && fresh)) pool.setKExtra(static_cast<size_t>(k), kExtra == 1);   // (price_k_dive)
    grow();
    if (lpOf[static_cast<size_t>(k)] < 0) {
      // fix: a column removed by rc fixing (markOf 1) that pricing returns re-enters for good (markOf 2): removing it
      // again let two such columns alternate in the RMP of a dual-degenerate dive node, the LP never changed and CG did not end
      // (AI 201_2500_DI_3 under root-cut-loop/5: 2.9e6 iterations in one dive node)
      if (markOf[static_cast<size_t>(k)] == 1) markOf[static_cast<size_t>(k)] = 2;
      addToLp(k);
      return 1;
    }
    if (static_cast<size_t>(k) < zeroUb.size() && zeroUb[static_cast<size_t>(k)]) {   // parked by the slack filter: revive
      zeroUb[static_cast<size_t>(k)] = 0;
      B->setColUb(lpOf[static_cast<size_t>(k)], 1e30);
      dirty = true;
      return 1;
    }
    return 0;
  }

  void lagrangianUpdate(const std::vector<double> &q, double nuBar) {
    if (!lagOk || !artFeasible(q, 1.0)) return;
    bool bad = false;
    if (!signsOk(q, bad)) return;
    const double bt = boundedTerm(q, 1.0), un = U * std::max(0.0, nuBar);
    const double L = rhsDot(q) + bt - un - dotErr(q, 1.0, bt) - 0x1.0p-51 * un;
    R.lb_lagr_best = std::max(R.lb_lagr_best, L);
    if (L > R.farley) { R.farley = L; R.lb_capped = lastCapped; R.lb_fallback = lastFallback; R.lb_wrongsign = bad; }
    if (L > centerBound) { centerBound = L; center = q; }
  }

  // q / (1 + max(0, nuBar(q))) is dual feasible (scaling lemma); keep the best one (enumeration finish)
  void feasibleUpdate(const std::vector<double> &q, double nuBar) {
    if (!(nuBar > -1) || !std::isfinite(nuBar)) return;
    bool bad = false;
    if (!signsOk(q, bad)) return;
    const double s = 1.0 / (1.0 + std::max(0.0, nuBar));
    if (budget) {   // the full-pattern budget master (sigma = 0, equality rows): feasible over the full patterns only
      if (!eqRows) return;
      const double v = s * rhsDot(q) - dotErr(q, s);
      if (!(v > R.feas_lb_full)) return;
      R.feas_lb_full = v;
      R.feas_y_full = q;
      for (double &x : R.feas_y_full) x *= s;
      return;
    }
    const double bt = boundedTerm(q, s);
    const double v = s * rhsDot(q) + bt - dotErr(q, s, bt);
    if (!(v > R.feas_lb)) return;
    R.feas_lb = v;
    R.feas_y = q;
    for (double &x : R.feas_y) x *= s;
  }

  // exact pricing at q (windowed in budget mode; node pricer at tree nodes); candidates are
  // appended; returns nuBar(q) (inf if invalid)
  // heurOk: the knapsack node pricer first; its columns (argmax and harvested) that are improving paths
  // of G are taken and the call returns no bound (inf); the exact DAG pass only when none is found. The certification at
  // the end of the loop passes heurOk = false, so the last call of every CG loop is the exact pass over G.
  double exactAt(const std::vector<double> &q, const std::vector<double> &pi, std::vector<Candidate> &cands, bool heurOk = true) {
    const size_t before = cands.size();
    const double te = nowSec();
    const double nu = exactAtImpl(q, pi, cands, heurOk);
    const double dt = nowSec() - te;   // by role
    (&q != &pi ? R.t_pr_stab : cands.size() > before ? R.t_pr_pi : R.t_pr_cert) += dt;
    return nu;
  }
  double exactAtImpl(const std::vector<double> &q, const std::vector<double> &pi, std::vector<Candidate> &cands, bool heurOk) {
    ExactInfo X;
    if (GP && NPh && heurOk) {
      const double th = nowSec();
      std::vector<Candidate> tmp;
      NPh->exact(q, pi, tmp, false);
      ++R.graph_heur_calls;
      size_t got = 0;
      for (auto &c : tmp) {
        if (!GP->graph().hasPath(c.a)) continue;
        const double rc = GP->reducedCost(c.a, pi);
        if (rc < -epsAcc) { cands.push_back({c.a, rc, c.source}); ++got; }
      }
      R.graph_heur_t += nowSec() - th;
      if (got > 0) { ++R.graph_heur_hits; return kInf; }
    }
    lastCapped = false;
    lastFallback = false;
    if (SP) {
      const size_t c0 = cands.size();
      X = SP->exact(q, pi, cands);
      lastCapped = SP->lastCapped();   // a capped call: nuBar is the open subtrees' bound (valid, not tight)
      // a capped call at the RMP duals without an improving column whose bound does not prune the node: the exact pass
      // (K-DP or uncapped B&B) before any decision; its exact value is the certificate
      if (lastCapped && cands.size() == c0 && &q == &pi && X.ok) {
        bool certifies = false;
        if (ub > 0) {
          const double far = farleyAt(pi, X.nuBar);
          certifies = std::isfinite(far) && off + ceilLB(far) >= ub;
        }
        if (!certifies) {
          const double tf = nowSec();
          X = SP->exactFull(q, pi, cands);
          ++R.split_fb_calls;
          R.split_fb_t += nowSec() - tf;
          lastCapped = SP->lastCapped();   // only at the deadline
          lastFallback = true;
        }
      }
    } else if (GP) {
      X = GP->exact(q, pi, cands);
    } else if (NP && gFilter) {   // the knapsack's bound holds for the superset; its columns kept iff paths of G
      const double tfl = nowSec(), npT0 = NP->stats().t;
      std::vector<Candidate> tmp;
      X = NP->exact(q, pi, tmp, false);
      if (tmp.empty() && NP->bestBounded()) { R.polluted = true; X = NP->exact(q, pi, tmp, true); }
      size_t got = 0;
      for (auto &c : tmp) {
        if (!memberG->hasPath(c.a)) continue;
        const double rc = rcDense(c.a, pi);
        if (rc < -epsAcc) { cands.push_back({c.a, rc, c.source}); ++got; }
      }
      // fix: the knapsack found improving patterns but none is a path of G. Its columns say nothing about the
      // paths of G, so "no candidate" is not a converged LP over G (J1': false "graph-lp-infeasible" closures, e.g.
      // AI-402_10000_DI_43 UB 133 vs 132). Price this call exactly over G; its bound is the tighter one.
      R.t_pr_filter += std::max(0.0, (nowSec() - tfl) - (NP->stats().t - npT0));   // the membership tests (the kernel: components)
      if (got == 0 && !tmp.empty()) {
        if (!GPf) {
          GPf = std::make_unique<GraphPricer>(in, node->graph, po, cap, pairs, node->bounded, node->rhs, cuts, o.graph_harvest, o.graph_bits, forceArc);
          GPf->setDpBudget(o.dp_budget);
        }
        ++R.graph_filter_exact;
        X = GPf->exact(q, pi, cands);
      }
    } else if (NP) {
      const size_t before = cands.size();
      X = NP->exact(q, pi, cands, false);
      if (cands.size() == before && NP->bestBounded()) {   // policy: fknap only now
        R.polluted = true;
        X = NP->exact(q, pi, cands, true);
      }
    } else if (sigmaK) {
      X = sigmaKExact(q, pi, cands);
    } else {
      X = budget ? P->exactWindow(q, pi, winLo, M1, cands) : P->exact(q, pi, cands);
    }
    ++R.exact_calls;
    if (&q == &pi && X.ok && o.check_every > 0 && o.check_hook && nodeLo == M1 && M1 > 0 && (SP || (GP && node && node->sigma_graph)) &&
        ++exactCount % o.check_every == 0)
      crossCheck(pi, X);
    if (X.fallback) ++R.dp_fallback;
    if (!X.ok) return kInf;
    if (NP && NP->bestBounded()) return kInf;   // fknap failed: not a bound over A \ F
    lagrangianUpdate(q, X.nuBar);
    feasibleUpdate(q, X.nuBar);
    return X.nuBar;
  }

  // root pricing over G_σ (root_pricer = sigma-k): p = floor(2^b q) over the items (b = 52, lowered so that every path
  // value stays below 2^61), one pass with the best path through every vertex; up to root_k distinct patterns with rc < -eps; the
  // exact nuBar = (P* + N_max) / 2^b - 1 (rounded up) of the same pass
  ExactInfo sigmaKExact(const std::vector<double> &q, const std::vector<double> &pi, std::vector<Candidate> &cands) {
    ExactInfo X;
    const KeptGraph &G = *o.root_graph;
    const int64_t nmax = in.nMax();
    double qmax = 0;
    for (size_t i = 0; i < n; ++i) qmax = std::max(qmax, std::fabs(q[i]));
    int b = 52;
    while (b > 8 && (qmax * static_cast<double>(nmax) + 1) * std::ldexp(1.0, b) >= std::ldexp(1.0, 61)) --b;
    std::vector<int64_t> p(n);
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<int64_t>(std::floor(std::ldexp(q[i], b)));
    std::vector<std::vector<int32_t>> pats;
    // candidates: paths whose scaled value exceeds 2^b - N_max (a superset of the improving ones)
    const int64_t thr = (int64_t{1} << b) - nmax;
    const double ts = nowSec();
    const int64_t best = graphKDiverse(G, p, cap, o.root_k, thr, pats);
    R.graph_t += nowSec() - ts;
    ++R.graph_calls;
    if (best == kGraphNeg) return X;
    for (auto &a : pats) {
      const double rc = rcDense(a, pi);
      if (rc < -epsAcc) cands.push_back({std::move(a), rc, kExact});
    }
    const long double v = std::ldexp(static_cast<long double>(best) + static_cast<long double>(nmax), -b) - 1.0L;
    double nb = static_cast<double>(v);
    if (static_cast<long double>(nb) < v) nb = std::nextafter(nb, std::numeric_limits<double>::infinity());
    X.ok = true;
    X.nuBar = nb;
    X.Pstar = best;
    return X;
  }
  // the sampled cross-check of a split / DAG call at the RMP duals against the window pricer (no cut duals)
  void crossCheck(const std::vector<double> &pi, const ExactInfo &X) {
    for (size_t k = 0; k < nc; ++k) if (pi[n + m + k] != 0) return;
    const std::vector<int32_t> &arg = SP ? SP->lastArgmax() : GP->lastArgmax();
    if (arg.empty()) return;
    if (!NPchk) NPchk = std::make_unique<NodePricer>(in, po, cap, pairs, std::vector<BoundedCol>{}, node->rhs, M1, o.polluted);
    std::vector<Candidate> tmp;
    const long long cap0 = NPchk->stats().bb_capped;
    std::vector<double> q2(pi.begin(), pi.begin() + static_cast<long>(n + m));
    const ExactInfo W = NPchk->exact(q2, q2, tmp, false);
    if (!W.ok) return;
    ++R.check_calls;
    const double nuArg = -(SP ? SP->reducedCost(arg, pi) : GP->reducedCost(arg, pi));
    const double slack = static_cast<double>(in.nMax() + static_cast<int64_t>(m) + 1) * 0x1.0p-30;
    if (SP) {
      o.check_hook("split", nuArg, W.nuBar, X.nuBar, slack, NPchk->stats().bb_capped > cap0);
      return;
    }
    // (the form corrected at Phase B): the DAG pass prices the node's kept graph G (the
    // patterns of every improving solution; root and node arc fixing), the window pricer every capped pattern — a superset, so its
    // nuBar may exceed the DAG's. Checked: (i) the DAG argmax is a capped pattern: nuArg <= nuBar_window; (ii) the pass is exact
    // (e): its nuBar equals the argmax value within (N_max + m + 1) 2^-b; (iii) every improving window candidate that is a path of G
    // has value <= nuArg + that slack. dev = the largest excess
    const double slackB = static_cast<double>(in.nMax() + static_cast<int64_t>(m) + 1) * std::ldexp(1.0, -GP->lastBits()) + 1e-12;
    double dev = std::max(0.0, nuArg - W.nuBar - 1e-12);
    dev = std::max(dev, std::fabs(X.nuBar - nuArg) - slackB);
    const KeptGraph &G = GP->graph();
    for (const auto &c : tmp) {
      if (!G.hasPath(c.a)) continue;
      ++R.check_dag_paths;
      dev = std::max(dev, -GP->reducedCost(c.a, pi) - nuArg - slackB);
    }
    o.check_hook("dagdev", dev, W.nuBar, X.nuBar, slack, false);
  }

  // the 52-bit certification pass at the RMP duals (decision stop, window-priced nodes): its improving columns go to
  // cands; its nuBar gives the certified Farley / Lagrangian bounds. Returns nuBar (inf if invalid)
  double cert52(const std::vector<double> &pi, std::vector<Candidate> &cands) {
    if (!GPc) return kInf;
    const double tc = nowSec();
    const size_t before = cands.size();
    ExactInfo X = GPc->exact(pi, pi, cands);
    ++R.cert52_calls;
    R.cert52_cols += static_cast<long>(cands.size() - before);
    R.t_cert52 += nowSec() - tc;
    if (!X.ok) return kInf;
    lagrangianUpdate(pi, X.nuBar);
    feasibleUpdate(pi, X.nuBar);
    { const double fa = farleyAt(pi, X.nuBar); R.lb_farley_best = std::max(R.lb_farley_best, fa); if (fa > R.farley) { R.farley = fa; R.lb_wrongsign = false; } }
    if (std::isfinite(R.farley)) R.lb = std::max(R.lb, off + ceilLB(R.farley));
    return X.nuBar;
  }

  // the Farkas test of a converged RMP that keeps artificials. Phase I on a copy of the RMP (artificials cost
  // 1, every other column 0) gives the ray y (y·a <= 0 on the RMP's columns, y·d = the infeasibility > 0); farkasCertify
  // rounds it and runs the exact integer pass over the node's space.
  FarkasResult farkasTest() {
    FarkasResult F;
    const double tf = nowSec();
    ++R.farkas_calls;
    auto C = B->clone();
    const int nCols = C->numCols();
    std::vector<char> isArt(static_cast<size_t>(nCols), 0);
    for (int j : slackCols) isArt[static_cast<size_t>(j)] = 1;
    for (int j : artCols) isArt[static_cast<size_t>(j)] = 1;
    for (int j = 0; j < nCols; ++j) C->setColCost(j, isArt[static_cast<size_t>(j)] ? 1.0 : 0.0);
    if (C->solve(true) != lp::Status::Optimal || !(C->objective() > 1e-12)) {
      F.why = C->objective() > 1e-12 ? "phase1-error" : "phase1-feasible";
      R.t_farkas += nowSec() - tf;
      return F;
    }
    const std::vector<double> y = C->duals();
    FarkasSpace S;
    S.in = &in;
    S.cap = cap;
    S.lo = budget ? winLo : nodeLo;
    S.G = memberG;
    S.pairs = pairs;
    S.cuts = cuts;
    S.forceArc = forceArc;
    S.eqItems = eqRows;
    for (const auto &b : bnd) S.bounded.emplace_back(pool.dense(static_cast<size_t>(b.first)), b.second);
    S.dem.assign(n, 0);
    for (size_t i = 0; i < n; ++i) S.dem[i] = static_cast<int64_t>(std::llround(rhs[i]));
    std::vector<double> r(rhs.begin(), rhs.begin() + static_cast<long>(n + m));
    for (const auto &k : cuts) r.push_back(k.rhs);
    if (na) r.push_back(1.0);
    std::vector<std::vector<std::pair<int, double>>> ex;
    for (const auto &X : exch) {
      if (X.ub <= 0) continue;   // not a column of this node
      std::vector<std::pair<int, double>> col{{X.i, -1.0}};
      for (auto [j, mm] : X.S) col.emplace_back(j, static_cast<double>(mm));
      ex.push_back(std::move(col));
    }
    F = farkasCertify(S, y, r, ex, o.farkas_time);
    R.t_farkas += nowSec() - tf;
    return F;
  }

  void addSlacks() {
    // slack columns: big-M cost 10 UB (never in the final solution); pair rows get artificials too
    for (size_t i = 0; i < n; ++i) {
      lp::SparseCol sc;
      sc.idx = {static_cast<int>(i)};
      sc.val = {1.0};
      slackCols.push_back(B->addColumn(sc, 10.0 * U, 1e30));
      lpPool.push_back(-1);
    }
    for (size_t p = 0; p < m; ++p) {
      lp::SparseCol sc;
      sc.idx = {static_cast<int>(n + p)};
      sc.val = {pairs[p].sense == 'L' ? -1.0 : 1.0};
      artCols.push_back(B->addColumn(sc, 10.0 * U, 1e30));
      lpPool.push_back(-1);
    }
    if (o.test_art_noise > 0) {   // an artificial the LP keeps at test_art_noise (noise test)
      for (size_t i = 0; i < n; ++i) {
        if (rhs[i] <= 0) continue;
        lp::SparseCol sc;
        sc.idx = {static_cast<int>(i)};
        sc.val = {1.0};
        artCols.push_back(B->addColumn(sc, -1.0, o.test_art_noise));
        lpPool.push_back(-1);
        break;
      }
    }
    if (na) {   // the arc row's artificial
      lp::SparseCol sc;
      sc.idx = {static_cast<int>(n + m + nc)};
      sc.val = {1.0};
      artCols.push_back(B->addColumn(sc, 10.0 * U, 1e30));
      lpPool.push_back(-1);
    }
  }

  // exchange column type j is demand-safe at this node: min(d̄_j, cap_j) >= floor(c / w_j)
  bool safeType(size_t j) const { return std::min<int64_t>(static_cast<int64_t>(rhs[j]), cap[j]) >= in.c / in.w[j]; }
  void addExchange(int i, std::vector<std::pair<int, int>> S, double u) {
    lp::SparseCol sc;
    sc.idx.push_back(i);
    sc.val.push_back(-1.0);
    for (auto [j, mm] : S) { sc.idx.push_back(j); sc.val.push_back(mm); }
    Exchange e{B->addColumn(sc, 0.0, u), i, std::move(S), u};
    lpPool.push_back(-1);
    exch.push_back(std::move(e));
  }
  // exchange columns: consecutive pairs (w sorted non-increasing, so they imply every
  // type-(i) inequality) and, for the doi_m largest items i, the Pareto-maximal pairs {j, k} with
  // w_i >= w_j + w_k. doi_safe: only types j with min(d̄_j, cap_j) >= floor(c / w_j) in S (then the
  // exchanged pattern a - e_i + 1_S respects the caps, which the lemma's proof needs).
  void addExchanges() {
    if (node && !node->exch.empty()) {   // the parent's family (warm start alignment), at ub 0 where not allowed
      for (const auto &X : node->exch) {
        bool ok = node->exchanges && !budget;
        for (auto [j, mm] : X.S) ok &= !o.doi_safe || safeType(static_cast<size_t>(j));
        ok &= cap[static_cast<size_t>(X.i)] > 0 || rhs[static_cast<size_t>(X.i)] > 0;
        addExchange(X.i, X.S, ok ? 1e30 : 0.0);
      }
      R.doi_cols = static_cast<long>(exch.size());
      return;
    }
    if (o.doi == "none" || budget || (node && (!node->exchanges || node->graph))) return;
    auto ok = [&](size_t j) { return !o.doi_safe || safeType(j); };
    for (size_t i = 0; i + 1 < n; ++i) {
      size_t j = i + 1;
      while (j < n && !ok(j)) ++j;
      if (j < n) addExchange(static_cast<int>(i), {{static_cast<int>(j), 1}}, 1e30);
    }
    if (o.doi == "pairs+triples") {
      for (size_t i = 0; i < n && static_cast<int>(i) < o.doi_m; ++i) {
        size_t prevk = n;
        for (size_t j = i + 1; j < n; ++j) {
          if (!ok(j)) continue;
          const int64_t rem = in.w[i] - in.w[j];
          // heaviest k >= j with w_k <= rem (w strictly decreasing after aggregation)
          size_t k = static_cast<size_t>(std::lower_bound(in.w.begin() + static_cast<long>(j), in.w.end(), rem, std::greater<int64_t>()) - in.w.begin());
          while (k < n && !ok(k)) ++k;
          if (k >= n) continue;
          if (j > k) break;
          if (k >= prevk) continue;   // dominated by the previous (heavier j, same or heavier k)
          prevk = k;
          if (j == k) addExchange(static_cast<int>(i), {{static_cast<int>(j), 2}}, 1e30);
          else addExchange(static_cast<int>(i), {{static_cast<int>(j), 1}, {static_cast<int>(k), 1}}, 1e30);
        }
      }
    }
    R.doi_cols = static_cast<long>(exch.size());
  }

  // aging: pattern columns non-basic (value 0, positive reduced cost) for more than
  // age_limit consecutive solves leave the RMP (they stay in the pool)
  bool isBnd(int k) const {
    for (const auto &b : bnd)
      if (b.first == k) return true;
    return false;
  }
  void ageColumns() {   // after a solve: update the ages
    const auto &x = B->primal();
    const auto &rc = B->reducedCosts();
    for (size_t j = static_cast<size_t>(firstPatternLp); j < lpPool.size() && j < x.size(); ++j) {
      int &age = ageOf[static_cast<size_t>(lpPool[j])];
      if (x[j] <= 1e-12 && rc[j] > 1e-9) ++age; else age = 0;
    }
  }
  void removeLpColumns(const std::vector<int> &drop) {   // sorted LP indices of pattern columns
    B->removeColumns(drop);
    dirty = true;
    std::vector<int> keep;
    size_t q = 0;
    for (size_t j = 0; j < lpPool.size(); ++j) {
      if (q < drop.size() && static_cast<size_t>(drop[q]) == j) {
        lpOf[static_cast<size_t>(lpPool[j])] = -1;
        ageOf[static_cast<size_t>(lpPool[j])] = 0;
        ++q;
        continue;
      }
      if (lpPool[j] >= 0) lpOf[static_cast<size_t>(lpPool[j])] = static_cast<int>(keep.size());
      keep.push_back(lpPool[j]);
    }
    lpPool.swap(keep);
  }
  void removeAged() {   // before a solve: drop the old columns (batched)
    std::vector<int> drop;
    for (size_t j = static_cast<size_t>(firstPatternLp); j < lpPool.size(); ++j)
      if (ageOf[static_cast<size_t>(lpPool[j])] > o.age_limit && !isBnd(lpPool[j])) drop.push_back(static_cast<int>(j));
    if (drop.size() < 64 && drop.size() * 10 < lpPool.size()) return;
    removeLpColumns(drop);
    R.cols_removed += static_cast<long>(drop.size());
  }

  // Corollary 5 column test after an exact call at the RMP duals y: with y' = y / (1 + nuBar) (dual
  // feasible) and beta = UB - 1 - LB(y'), a column with rc_{y'}(a) > beta is in no solution of value
  // <= UB - 1 of this node; it is marked (rcfix = mark) and, if non-basic, leaves the RMP (rcfix =
  // remove; it re-enters if priced again — the LP itself is unchanged). Root: every pool column is
  // tested (count logged); nodes: the RMP's columns.
  void rcFix(const std::vector<double> &pi, double nuBar) {
    if (o.rcfix == "off" || ub <= 0 || !(nuBar > -1) || !std::isfinite(nuBar)) return;
    const double LB = farleyAt(pi, nuBar);
    if (!std::isfinite(LB)) return;
    std::vector<double> piF(pi);
    const double s = 1.0 / (1.0 + std::max(0.0, nuBar));
    for (double &v : piF) v *= s;
    const double gap = static_cast<double>(ub - off) - 1.0 - LB;
    grow();
    auto test = [&](size_t k) {
      if (markOf[k] || isBnd(static_cast<int>(k))) return;
      if (rcPool(k, piF) > gap + 1e-9) { markOf[k] = 1; ++R.rcfix_marked; }
    };
    if (!node) {
      for (size_t k = 0; k < pool.size(); ++k) test(k);
    } else {
      for (size_t j = static_cast<size_t>(firstPatternLp); j < lpPool.size(); ++j) test(static_cast<size_t>(lpPool[j]));
    }
    if (o.rcfix != "remove") return;
    const auto &x = B->primal();
    std::vector<int> drop;
    for (size_t j = static_cast<size_t>(firstPatternLp); j < lpPool.size() && j < x.size(); ++j)
      if (markOf[static_cast<size_t>(lpPool[j])] == 1 && x[j] <= 1e-12) drop.push_back(static_cast<int>(j));   // 2: re-entered, kept
    if (drop.empty()) return;
    removeLpColumns(drop);
    R.rcfix_removed += static_cast<long>(drop.size());
  }

  // Corollary 5 item test at the end of CG (UB - 1 - LB < 1): for each type i, while every pattern
  // with a_i >= k = cap_i has rc_{y'} > beta, cap_i <- k - 1. max_{a_i >= k} y'·a is bounded by one
  // bouknap at capacity c - k w_i (scaling lemma) plus the positive pair duals.
  void itemTest(const std::vector<double> &pi, double nuBar) {
    if (!o.itemfix || ub <= 0 || !(nuBar > -1) || !std::isfinite(nuBar)) return;
    const double LB = farleyAt(pi, nuBar);
    if (!std::isfinite(LB)) return;
    const double beta = static_cast<double>(ub - off) - 1.0 - LB;
    if (!(beta < 1.0)) return;
    const double ts = nowSec();
    const double s = 1.0 / (1.0 + std::max(0.0, nuBar));
    std::vector<int64_t> p(n), mm(n);
    for (size_t j = 0; j < n; ++j) p[j] = static_cast<int64_t>(std::floor(std::ldexp(std::min(1024.0, std::max(0.0, s * pi[j])), 30)));
    for (size_t j = 0; j < n; ++j)
      if (s * pi[j] > 1024.0) return;
    double pairPos = 0;
    for (size_t q = 0; q < m; ++q) pairPos += std::max(0.0, s * pi[n + q]);
    const bool small = kern::fitsSmall(static_cast<int>(n), in.c, in.w.data());
    const int64_t nmax = in.nMax();
    for (size_t i = 0; i < n && !timeUp(); ++i) {
      while (cap[i] >= 1) {
        const int64_t k = cap[i];
        const int64_t c2 = in.c - k * in.w[i];
        ++R.itemfix_tests;
        bool fixes = true;
        if (c2 >= 0) {
          for (size_t j = 0; j < n; ++j) mm[j] = std::max<int64_t>(0, std::min(cap[j] - (j == i ? k : 0), c2 / in.w[j]));
          kern::Limits lim;
          kern::BouknapOut bo;
          if (small) kern::bouknapSolveSmall(static_cast<int>(n), c2, p.data(), in.w.data(), mm.data(), 0, 0, true, 1, lim, bo);
          else kern::bouknapSolveLarge(static_cast<int>(n), c2, p.data(), in.w.data(), mm.data(), 0, 0, true, 1, lim, bo);
          if (bo.status != kern::kOk) { fixes = false; }
          else {
            const double vmax = std::ldexp(static_cast<double>(k * p[i] + bo.z + nmax), -30) + pairPos;
            fixes = 1.0 - vmax > beta + 1e-9;
          }
        }
        if (!fixes) break;
        cap[i] = k - 1;
        ++R.itemfix_fixed;
      }
    }
    R.t_itemfix += nowSec() - ts;
  }

  void seedAdd(const std::vector<int32_t> &a) { R.gibbs_cols += addPattern(a); }

  // pool window filter (Theorem 6): slack(a) = M1 - load(a) > sigma -> in no improving solution
  bool slackOk(const Column &c) const {
    return sigma == std::numeric_limits<int64_t>::max() || M1 <= 0 || M1 - c.load <= sigma;
  }
  // a dense pattern is a column of this node: its caps, rules and graph (capOk), the window, not a bounded column
  bool legalDense(const std::vector<int32_t> &a) const {
    Column c;
    for (size_t i = 0; i < n; ++i) if (a[i]) c.entries.emplace_back(static_cast<int32_t>(i), a[i]);
    if (c.entries.empty() || !capOk(c) || !inWindow(a)) return false;
    const int k = pool.find(a);
    for (const auto &b : bnd) if (b.first == k) return false;
    return true;
  }
  bool capOk(const Column &c) const {
    for (const auto &e : c.entries)
      if (e.second > cap[static_cast<size_t>(e.first)]) return false;
    if (memberG) {   // only the paths of the node's kept graph
      std::vector<int32_t> a(n, 0);
      for (const auto &e : c.entries) a[static_cast<size_t>(e.first)] = e.second;
      if (!memberG->hasPath(a)) return false;
    }
    // Ryan-Foster rules of the node pricer (NodePricer.h): apart rows (L, rhs 0) and together-or-neither rows
    for (size_t p = 0; p < m; ++p) {
      if (pairs[p].k > 0) continue;   // count rows: 'L' rows with rhs 0 lower the caps (Engine constructor)
      const size_t i = static_cast<size_t>(pairs[p].i), j = static_cast<size_t>(pairs[p].j);
      const bool apart = pairs[p].sense == 'L' && pairs[p].rhs <= 1e-9;
      const bool together = pairs[p].sense == 'G' && pairs[p].rhs >= 1 - 1e-9 && rhs[i] == 1 && rhs[j] == 1;
      if (!apart && !together) continue;
      bool hi = false, hj = false;
      for (const auto &e : c.entries) { hi |= static_cast<size_t>(e.first) == i; hj |= static_cast<size_t>(e.first) == j; }
      if ((apart && hi && hj) || (together && hi != hj)) return false;
    }
    return true;
  }

  void initColumns() {
    if (node) {   // the parent's columns (in its LP order), at ub 0 where incompatible with the node
      grow();
      for (int k : node->cols) {
        grow();
        const Column &c = pool[static_cast<size_t>(k)];
        const bool ok = capOk(c) && slackOk(c);
        addToLp(k);
        if (!ok && !isBnd(k)) {
          B->setColUb(lpOf[static_cast<size_t>(k)], 0.0);
          if (capOk(c)) {   // only the slack filter: a valid pattern of the node, pricing may return it
            if (zeroUb.size() <= static_cast<size_t>(k)) zeroUb.resize(static_cast<size_t>(k) + 1, 0);
            zeroUb[static_cast<size_t>(k)] = 1;
          }
        }
        if (!ok) ++R.budget_fixed;
      }
      for (const auto &b : bnd)
        if (b.second > 0) addToLp(b.first);
      return;
    }
    int bit = -1;
    if (o.init == "ffd") bit = static_cast<int>(std::find(D.runs.begin(), D.runs.end(), "FFD") - D.runs.begin());
    if (o.init == "ss1") bit = static_cast<int>(std::find(D.runs.begin(), D.runs.end(), "SS-1") - D.runs.begin());
    if (o.init == "ss2") bit = static_cast<int>(std::find(D.runs.begin(), D.runs.end(), "SS-2") - D.runs.begin());
    for (const auto &p : D.patterns) {
      if (bit >= 0 && !(p.first >> bit & 1u)) continue;
      if (!inWindow(p.second)) { ++R.budget_fixed; continue; }   // Theorem 6: slack > sigma
      addPattern(p.second);
    }
    if (o.init == "portfolio+gibbs") gibbsSeed();
    if (o.init == "portfolio+gibbs-coarse") gibbsCoarseSeed();
  }

  // the concurrent portfolio: when finished, its UB and patterns enter
  void pollPortfolio(bool wait) {
    if (!async || merged) return;
    if (!async->done.load(std::memory_order_acquire)) {
      if (!wait) return;
      const double tw = nowSec();
      if (async->th.joinable()) async->th.join();
      R.t_portfolio_wait = nowSec() - tw;
    }
    if (async->th.joinable()) async->th.join();
    merged = true;
    const InitData &F = async->result;
    if (F.ub > 0 && (ub <= 0 || F.ub < ub)) ub = F.ub;
    U = std::min(U, static_cast<double>(ub - off));
    if (!wait && B)
      for (const auto &p : F.patterns) addPattern(p.second);
  }

  void ensureEnsemble() {
    if (!E) E = std::make_unique<Ensemble>(in);
  }

  // 8 seed with a fixed sample budget: entropic ascent from the centre,
  // then o.gibbs_seed samples of P~ at the final order
  void gibbsSeed() {
    const double ts = nowSec();
    ensureEnsemble();
    AscentOptions ao;
    ao.iters = 50;
    ao.time_limit = std::max(1.0, 0.1 * o.time_limit);
    ao.deadline = deadline();
    AscentResult A = entropicAscent(*E, center, U, ao);
    if (timeUp() || (o.time_limit > 0 && nowSec() + 2 * E->lastPassSec() > deadline())) {   // no sampling passes after the deadline
      R.entropic_bound = std::max(R.entropic_bound, A.bound);
      R.farley = std::max(R.farley, A.bound);
      R.t_entropic += nowSec() - ts;
      return;
    }
    kern::GibbsStats st;
    E->forward(A.last, A.s, st);
    const double PA = std::isfinite(st.logPhi) ? std::exp(st.logPhi - A.s - st.logPhiCost) : 0;
    auto S = E->sample(o.gibbs_seed, o.seed);
    uint64_t r = o.seed * 0x9E3779B97F4A7C15ULL;
    for (auto &a : S) {
      r ^= r << 13; r ^= r >> 7; r ^= r << 17;
      if (static_cast<double>(r >> 11) * 0x1.0p-53 < PA) seedAdd(a);   // P~ = P(A) P_s + (1 - P(A)) delta_0
    }
    R.entropic_bound = std::max(R.entropic_bound, A.bound);
    R.farley = std::max(R.farley, A.bound);
    R.t_entropic += nowSec() - ts;
  }

  // 12 /.13: the Gibbs seed drawn on the restriction (ceil(w/g), c'),
  // c' = floor(c/g), g = ceil(c / coarse_c); equal coarse weights merged (demands summed); a
  // sampled count of a merged type is spread over its original types (draws proportional to the
  // remaining demand). Items with ceil(w/g) > c' are seeded as singletons. Every column is checked
  // feasible for the original instance. Also logs the entropic bound on the relaxation
  // (floor(w/g), c') as z_coarse_lb (not used as a bound).
  void gibbsCoarseSeed() {
    const double ts = nowSec();
    const int64_t g = std::max<int64_t>(1, (in.c + o.coarse_c - 1) / o.coarse_c);
    const int64_t cp = in.c / g;
    R.coarse_g = g;
    Instance Ir;
    Ir.name = in.name + "+";
    Ir.c = cp;
    std::vector<std::vector<size_t>> members;
    for (size_t i = 0; i < n; ++i) {
      const int64_t wp = (in.w[i] + g - 1) / g;
      if (wp > cp) {   // 13 caveat
        std::vector<int32_t> a(n, 0);
        a[i] = 1;
        seedAdd(a);
        continue;
      }
      if (!Ir.w.empty() && Ir.w.back() == wp) { Ir.d.back() += in.d[i]; members.back().push_back(i); }
      else { Ir.w.push_back(wp); Ir.d.push_back(in.d[i]); members.push_back({i}); }
    }
    uint64_t r = o.seed * 0x9E3779B97F4A7C15ULL;
    auto rnd = [&]() { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r; };
    if (!Ir.w.empty()) {
      Ensemble Er(Ir);
      std::vector<double> c0(Ir.n());
      for (size_t k = 0; k < Ir.n(); ++k) c0[k] = static_cast<double>(Ir.w[k]) / static_cast<double>(cp);
      AscentOptions ao;
      ao.iters = 50;
      ao.time_limit = std::max(1.0, 0.1 * o.time_limit);
      ao.deadline = deadline();
      AscentResult A = entropicAscent(Er, c0, U, ao);
      if (timeUp()) { R.dp_passes += Er.passes(); R.t_entropic += nowSec() - ts; return; }
      kern::GibbsStats st;
      Er.forward(A.last, A.s, st);
      const double PA = std::isfinite(st.logPhi) ? std::exp(st.logPhi - A.s - st.logPhiCost) : 0;
      auto S = Er.sample(o.gibbs_seed, o.seed);
      std::vector<int64_t> left;
      for (auto &s : S) {
        if (static_cast<double>(rnd() >> 11) * 0x1.0p-53 >= PA) continue;   // P~ = P(A) P_s + (1 - P(A)) delta_0
        std::vector<int32_t> a(n, 0);
        for (size_t k = 0; k < Ir.n(); ++k) {
          const int32_t cnt = s[k];
          if (cnt == 0) continue;
          const auto &M = members[k];
          if (M.size() == 1) { a[M[0]] = cnt; continue; }
          left.assign(M.size(), 0);
          int64_t tot = 0;
          for (size_t q = 0; q < M.size(); ++q) tot += left[q] = in.d[M[q]];
          for (int32_t t = 0; t < cnt && tot > 0; ++t) {
            int64_t u = static_cast<int64_t>(rnd() % static_cast<uint64_t>(tot));
            size_t q = 0;
            while (u >= left[q]) u -= left[q++];
            ++a[M[q]];
            --left[q];
            --tot;
          }
        }
        bool feas = loadOf(a) <= in.c;
        for (size_t i = 0; i < n; ++i) feas &= a[i] <= in.d[i];
        if (!feas) { ++R.coarse_infeasible; continue; }   // 12 (ii): never happens
        bool nz = false;
        for (int32_t v : a) nz |= v != 0;
        if (nz) seedAdd(a);
      }
      R.dp_passes += Er.passes();
    }
    // relaxation (floor(w/gl), floor(c/gl)): an entropic lower bound on z_LP, logged only.
    // gl = min(g, w_min) keeps every coarse weight >= 1 (zero weights are outside the ensemble's
    // validated range: test, z_coarse_lb > z_LP with zero weights); skipped if c/gl > 8 coarse_c.
    const int64_t gl = std::min(g, *std::min_element(in.w.begin(), in.w.end()));
    const int64_t cl = in.c / gl;
    if (cl <= 8 * static_cast<int64_t>(o.coarse_c) || gl == g) {
      Instance Il;
      Il.name = in.name + "-";
      Il.c = cl;
      for (size_t i = 0; i < n; ++i) {
        const int64_t wm = in.w[i] / gl;
        if (!Il.w.empty() && Il.w.back() == wm) Il.d.back() += in.d[i];
        else { Il.w.push_back(wm); Il.d.push_back(in.d[i]); }
      }
      Ensemble El(Il);
      std::vector<double> c0(Il.n());
      for (size_t k = 0; k < Il.n(); ++k) c0[k] = static_cast<double>(Il.w[k]) / static_cast<double>(cl);
      AscentOptions ao;
      ao.iters = 50;
      ao.time_limit = std::max(1.0, 0.1 * o.time_limit);
      ao.deadline = deadline();
      AscentResult A = entropicAscent(El, c0, U, ao);
      R.z_coarse_lb = A.bound;
      R.dp_passes += El.passes();
    }
    R.t_entropic += nowSec() - ts;
  }

  void merleSetup() {
    double mx = 0;
    for (double v : center) mx = std::max(mx, v);
    mDelta = o.merle_delta * std::max(mx, 1e-3);
    mEps = o.merle_eps;
    for (size_t i = 0; i < n; ++i) {
      lp::SparseCol plus, minus;
      plus.idx = {static_cast<int>(i)}; plus.val = {1.0};
      minus.idx = {static_cast<int>(i)}; minus.val = {-1.0};
      merlePlus.push_back(B->addColumn(plus, center[i] + mDelta, mEps));
      lpPool.push_back(-1);
      merleMinus.push_back(B->addColumn(minus, -(center[i] - mDelta), mEps));
      lpPool.push_back(-1);
    }
    merleActive = true;
  }
  void merleUpdate(const std::vector<double> &c, double delta, double eps) {
    mDelta = delta; mEps = eps;
    for (size_t i = 0; i < n; ++i) {
      B->setColCost(merlePlus[i], c[i] + mDelta);
      B->setColCost(merleMinus[i], -(c[i] - mDelta));
      B->setColUb(merlePlus[i], mEps);
      B->setColUb(merleMinus[i], mEps);
    }
  }
  void merleOff() {
    for (size_t i = 0; i < n; ++i) { B->setColUb(merlePlus[i], 0); B->setColUb(merleMinus[i], 0); }
    merleActive = false;
  }
  double merleUse() const {
    const auto &x = B->primal();
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += x[static_cast<size_t>(merlePlus[i])] + x[static_cast<size_t>(merleMinus[i])];
    return s;
  }

  // 4 before an exact call at pi: true if the call can be skipped
  bool entropicCertificate(const std::vector<double> &pi, std::vector<Candidate> &cands) {
    const double ts = nowSec();
    ensureEnsemble();
    const double s = std::max(1.0, 100 * E->logCount());
    kern::GibbsStats st;
    E->forward(pi, s, st);
    bool skip = false;
    if (st.logPhi + Ensemble::margin(st, st.logPhi) <= s) {   // F(s)/s <= 1: RMP optimal (a)
      ++R.certificates;
      skip = true;
    } else if (st.meanValue > 1) {                             // an improving column exists (b): sample
      auto S = E->sample(50, o.seed + static_cast<uint64_t>(R.iters));
      size_t before = cands.size();
      for (auto &a : S) {
        double v = 0;
        for (size_t i = 0; i < n; ++i) v += a[i] * pi[i];
        if (1 - v < -o.eps && inWindow(a)) cands.push_back({a, 1 - v, kGibbs});
      }
      if (cands.size() > before) { ++R.saved_exact; skip = true; }
    }
    R.t_entropic += nowSec() - ts;
    return skip;
  }

  void gibbsSelection(const std::vector<double> &pi, std::vector<Candidate> &cands) {
    const double ts = nowSec();
    ensureEnsemble();
    if (sGibbs == 0 || (R.iters & (R.iters - 1)) == 0) sGibbs = std::max(1e-3, freezingOrder(*E, pi, deadline()).s_c);
    kern::GibbsStats st;
    E->forward(pi, sGibbs, st);
    if (var0 < 0) var0 = std::max(st.varValue, 1e-300);
    const int kadd = std::clamp(static_cast<int>(std::lround(4 * std::sqrt(st.varValue / var0))), 5, 50);
    auto S = E->sample(4 * kadd, o.seed + 7919ULL * static_cast<uint64_t>(R.iters));
    int got = 0;
    std::vector<uint64_t> seen;
    for (auto &a : S) {
      if (got >= kadd) break;
      uint64_t h = pool.hashOf(a);
      if (std::find(seen.begin(), seen.end(), h) != seen.end()) continue;
      seen.push_back(h);
      double v = 0;
      for (size_t i = 0; i < n; ++i) v += a[i] * pi[i];
      if (1 - v < -o.eps && inWindow(a)) { cands.push_back({a, 1 - v, kGibbs}); ++got; }
    }
    R.t_entropic += nowSec() - ts;
  }

  // 1 primal recovery: carry out the exchanges (heaviest i first) on patterns containing
  // i; checks coverage >= d and unchanged cost. Returns the recovered (pattern, value) list.
  std::vector<std::pair<std::vector<int32_t>, double>> recoverExchanges(std::vector<std::pair<std::vector<int32_t>, double>> lam) {
    const auto &x = B->primal();
    double cost0 = 0;
    for (const auto &l : lam) cost0 += l.second;
    std::vector<size_t> order(exch.size());
    for (size_t e = 0; e < exch.size(); ++e) order[e] = e;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return exch[a].i < exch[b].i; });
    bool ok = true;
    for (size_t e : order) {
      const Exchange &X = exch[e];
      double mu = x[static_cast<size_t>(X.lp)];
      R.doi_used += std::max(0.0, mu);
      for (size_t k = 0; k < lam.size() && mu > 1e-12; ++k) {
        if (lam[k].first[static_cast<size_t>(X.i)] < 1 || lam[k].second <= 1e-12) continue;
        const double t = std::min(mu, lam[k].second);
        std::vector<int32_t> a = lam[k].first;
        --a[static_cast<size_t>(X.i)];
        for (auto [j, m] : X.S) a[static_cast<size_t>(j)] += m;
        lam[k].second -= t;
        lam.emplace_back(std::move(a), t);
        mu -= t;
      }
      if (mu > 1e-7) ok = false;
    }
    std::sort(lam.begin(), lam.end());
    std::vector<std::pair<std::vector<int32_t>, double>> out;
    for (auto &l : lam) {
      if (l.second <= 1e-12) continue;
      if (!out.empty() && out.back().first == l.first) out.back().second += l.second;
      else out.push_back(std::move(l));
    }
    std::vector<double> cov(n, 0.0);
    double cost = 0;
    for (const auto &l : out) {
      cost += l.second;
      bool over = false;
      for (size_t i = 0; i < n; ++i) { cov[i] += l.first[i] * l.second; over |= l.first[i] > cap[i]; }
      R.doi_overd += over;
    }
    for (size_t i = 0; i < n; ++i) ok &= cov[i] >= rhs[i] - 1e-6 * std::max(1.0, rhs[i]);
    ok &= std::fabs(cost - cost0) <= 1e-7 * std::max(1.0, cost0);
    R.doi_recovered = ok ? 1 : 0;
    return out;
  }
  void run() {
    t0 = nowSec();
    R.t_init = node ? 0 : D.t_portfolio + D.t_bounds;
    R.pf_concurrent = async != nullptr;
    R.lb = std::max(D.l1, D.l2);
    R.farley = -kInf;
    R.ub = ub;
    R.cap = cap;
    // prune before any CG iteration: the gap test comes after this one
    auto prunedNow = [&]() { return ub > 0 && R.lb >= ub; };
    pollPortfolio(false);
    if (prunedNow()) {
      R.status = "pruned";
      R.ub = ub;
      R.t_total = elapsed() + R.t_init;
      if (async) { pollPortfolio(true); R.ub = ub; }
      return;
    }
    lp::LpOptions lo;
    lo.method = o.lp_method;
    B = lp::makeBackend(o.lp, lo);
    if (!B) { R.status = "error"; return; }
    // slack budget at the root: sigma = M1 (UB - 1) - W
    if (!node && o.slack_budget && ub > 0) {
      M1 = maxPatternLoad(in);
      R.m1 = M1;
      if (M1 > 0) {
        const i128 sg = (i128) M1 * (ub - 1) - (i128) in.totalWeight();
        R.sigma = sg > (i128) INT64_MAX / 2 ? INT64_MAX / 2 : static_cast<long long>(sg);
        if (sg < 0) {   // (a): ceil(z0) >= UB, the incumbent is optimal
          R.budget_mode = 3;
          R.status = "pruned";
          R.lb = ub;
          R.t_total = elapsed() + R.t_init;
          return;
        }
        budget = true;
        eqRows = sg == 0;   // (d)/(e): full patterns, exact coverage
        winLo = M1 - static_cast<int64_t>(R.sigma);
        R.budget_mode = eqRows ? 2 : 1;
      }
    }
    for (size_t i = 0; i < n; ++i) B->addRow({}, eqRows ? 'E' : 'G', rhs[i]);
    for (size_t p = 0; p < m; ++p) B->addRow({}, pairs[p].sense, pairs[p].rhs);
    for (size_t k = 0; k < nc; ++k) B->addRow({}, 'L', cuts[k].rhs);
    if (na) B->addRow({}, 'G', 1.0);
    if (node) {
      for (const auto &b : node->bounded) bnd.emplace_back(pool.insert(b.a).first, b.ub);
      grow();
    }
    // stabilization centre: w/c (default) or the best Lehmer dual pi^(s*), whose
    // value d·pi^(s*) is logged at the root; a tree node starts from its parent's final duals
    if (node && node->centre.size() == nr) {
      center = node->centre;
      if (o.centre_fix) clipSigns(center);   // the parent's duals at this node's row signs (e.g. the root's equality rows)
    } else if (node) {
      center = bounds::wcDual(in);
      center.resize(nr, 0.0);
    } else {
      const bounds::StartDual leh = bounds::bestLehmerDual(in);
      R.leh_dpi = leh.dpi;
      if (o.stab == "wentges-lehmer" || o.stab == "entropic" || o.stab == "dumerle" || o.stab == "none") center = leh.pi;
      else if (o.stab == "wentges-wm1") {   // the Lehmer dual π^(1) = w / M1 (Theorem 3) as the Wentges centre
        const int64_t m1c = maxPatternLoad(in);
        center.assign(n, 0.0);
        for (size_t i = 0; i < n; ++i) center[i] = m1c > 0 ? static_cast<double>(in.w[i]) / static_cast<double>(m1c) : 0.0;
      } else if (o.stab == "wentges-zero") center.assign(n, 0.0);   // centre 0
      else center = bounds::wcDual(in);
    }
    pe = center;
    po = PricerOptions();
    po.K = o.K;
    po.K_exact = o.K_exact;
    po.Q = o.Q;
    po.cert_bits = o.cert_bits;
    po.eps = o.eps;
    epsAcc = o.eps;
    po.threads = o.threads;
    po.combo = o.pricing == "combo+bouknap" || o.pricing == "sectors" || o.pricing == "coarse" || o.pricing == "kbest";
    po.sectors = o.pricing == "sectors" || o.pricing == "coarse";
    po.split = o.pricing == "split" || o.pricing == "kbest";
    po.coarse_bits = o.pricing == "coarse" ? o.coarse_bits : 0;
    po.kbest_engine = o.kbest_engine;
    po.kbest_states = o.kbest_states;
    po.harvest = o.harvest && po.split;
    po.harvest_cap = o.harvest_cap;
    po.pair_bb_cap = o.pair_bb_cap;
    po.price_k = o.price_k;
    po.deadline = o.time_limit > 0 ? t0 + o.time_limit : 0;
    if (node) {   // tree nodes: split-exact pricing (+ harvesting) through the node pricer only
      po.harvest = o.harvest;
      // windowed pricing (slack_mode window | full; Theorem 6/(d): at sigma = 0 the window is the full patterns)
      int64_t lo = -1;
      if ((o.slack_mode == "window" || o.slack_mode == "full") && M1 > 0 && sigma >= 0 && sigma < std::numeric_limits<int64_t>::max() / 8) lo = std::max<int64_t>(0, M1 - sigma);
      R.window_calls = lo >= 0 ? 1 : 0;
      nodeLo = lo;
      gFilter = node->graph && !node->sigma_graph && static_cast<double>(node->graph->arcs.size()) > o.space_graph_max && forceArc < 0;
      if (node->graph && node->sigma_graph) {   // G_σ, one exact DAG pass; the plain knapsack (no window) first
        memberG = node->graph.get();
        R.window_calls = 0;
        GP = std::make_unique<GraphPricer>(in, node->graph, po, cap, pairs, node->bounded, node->rhs, cuts, o.graph_harvest, o.graph_bits, forceArc);
        GP->setDpBudget(o.dp_budget);
        if (o.graph_heur) NPh = std::make_unique<NodePricer>(in, po, cap, pairs, node->bounded, node->rhs, -1, o.polluted);
      } else if (gFilter) {   // G above space_graph_max: the full-pattern knapsack, its columns filtered by G
        memberG = node->graph.get();
        R.graph_filter = true;
        NP = std::make_unique<NodePricer>(in, po, cap, pairs, node->bounded, node->rhs, lo, o.polluted);
      } else if (node->graph) {   // /: the paths of G (full patterns at sigma = 0: no window)
        memberG = node->graph.get();
        R.window_calls = 0;
        GP = std::make_unique<GraphPricer>(in, node->graph, po, cap, pairs, node->bounded, node->rhs, cuts, o.graph_harvest, o.graph_bits, forceArc);
        GP->setDpBudget(o.dp_budget);
        if (o.graph_heur) NPh = std::make_unique<NodePricer>(in, po, cap, pairs, node->bounded, node->rhs, lo, o.polluted);
      } else if (node->split && lo >= 0 && lo == M1 && node->bounded.empty() && forceArc < 0) {   // σ = 0, Lemma 17
        R.window_calls = 0;
        SP = std::make_unique<SplitPricer>(in, po, cap, pairs, node->rhs, cuts, M1, o.split_k, o.split_nodes);
      } else {
        NP = std::make_unique<NodePricer>(in, po, cap, pairs, node->bounded, node->rhs, lo, o.polluted);
      }
      if (decision && !GP && !SP && node->cert_graph) {
        GPc = std::make_unique<GraphPricer>(in, node->cert_graph, po, cap, pairs, node->bounded, node->rhs, cuts, 1, o.graph_bits, forceArc);
        GPc->setDpBudget(o.dp_budget);
      }
    } else {
      heur = po.combo || po.sectors;
      P = std::make_unique<Pricer>(in, po);
      sigmaK = o.root_graph && eqRows && budget && winLo == M1 && M1 > 0 && o.root_graph->n == static_cast<int32_t>(n);
      if (sigmaK) heur = false;
    }
    const double ti = nowSec();
    addSlacks();
    if (!node && o.stab == "dumerle") merleSetup();
    addExchanges();
    firstPatternLp = static_cast<int>(lpPool.size());
    initColumns();
    if (node && !node->basisCols.empty() && nc == 0 && na == 0) {   // the parent's basis, extended by the new pair row (basic)
      std::vector<int> bc = node->basisCols, br = node->basisRows;
      const size_t mp = br.size() >= n ? br.size() - n : 0;   // parent's pair rows
      if (mp <= m && bc.size() + (m - mp) == static_cast<size_t>(B->numCols()) && br.size() + (m - mp) == nr) {
        bc.insert(bc.begin() + static_cast<long>(n + mp), m - mp, 1);
        br.insert(br.end(), m - mp, 0);
        R.warm = B->setBasis(bc, br) ? 1 : 0;
      }
    }
    R.t_init += nowSec() - ti;
    if (R.coarse_infeasible > 0) {
      std::fprintf(stderr, "FATAL coarse Gibbs seed: %ld columns infeasible for the original instance\n", R.coarse_infeasible);
      R.status = "error-coarse";
      return;
    }
    std::vector<double> pi(nr), q(nr);
    std::vector<Candidate> cands;
    const double thr[3] = {1e-2, 1e-3, 1e-4};
    double decBestGap = kInf, decBestLb = -kInf;   // the safeguard's progress measures
    long decStall = 0, decTight = 0;
    double lastNu = kInf;   // nuBar at the RMP duals of the last iteration that had one
    std::vector<double> lastPi;
    bool done = false;
    // the iteration record of root_iters.csv, flushed at the start of the next iteration or after the loop
    CgOptions::IterLog rec;
    bool recPending = false;
    auto flushRec = [&]() {
      if (recPending && o.iter_hook) o.iter_hook(rec);
      recPending = false;
    };
    const double thrZ[3] = {1e-2, 1e-4, 1e-6};
  resume:
    while (!done) {
      flushRec();
      if (timeUp()) { R.status = "timeout"; break; }
      if (R.iters >= o.max_iters) { R.status = "limit"; break; }
      pollPortfolio(false);
      if (prunedNow()) { R.status = "pruned"; break; }
      if (o.age_limit > 0 && R.iters > 0 && !agingFrozen) removeAged();
      const double tl = nowSec();
      if (o.lp_deadline) B->setTimeLimit(std::max(0.01, o.time_limit - elapsed()));
      lp::Status ls = B->solve(true);
      dirty = false;
      if (R.iters == 0) R.t_lp_first = nowSec() - tl;
      R.t_lp += nowSec() - tl;
      R.lp_iters += B->iterations();
      if (ls == lp::Status::Limit && o.lp_deadline) { R.status = "timeout"; break; }   // the slice ended mid-solve
      if (ls != lp::Status::Optimal) { R.status = std::string("lp-") + lp::toString(ls); break; }
      ++R.iters;
      R.z_rmp = B->objective();
      grow();
      if (o.age_limit > 0) ageColumns();
      const auto &y = B->duals();
      for (size_t i = 0; i < n; ++i) pi[i] = eqRows ? y[i] : std::max(0.0, y[i]);
      for (size_t p = 0; p < m; ++p) pi[n + p] = pairs[p].sense == 'L' ? std::min(0.0, y[n + p]) : std::max(0.0, y[n + p]);
      for (size_t k = 0; k < nc; ++k) pi[n + m + k] = std::min(0.0, y[n + m + k]);
      if (na) pi[n + m + nc] = std::max(0.0, y[n + m + nc]);
      // (target stop), before pricing: z_LP <= z_RMP <= T, so no bound of this node can reach
      // T + 1 = UB - fixed; the RMP solution must not use artificials (it is then a solution of the node's master to branch on)
      // (strict-below rule): at a decision node, z_RMP < T - delta means z_LP(node) < T - delta: no
      // LP bound can prune, the stop would branch on an unconverged vertex; continue to convergence under the standard node rules
      if (decision && o.target_below == "converge" && !merleActive && ub > 0 && artUse() <= 1e-9) {
        const double Tn = static_cast<double>(ub - 1 - off);
        if (R.z_rmp < Tn - o.target_below_rel * std::max(1.0, Tn)) {
          if (R.iters == 1) R.z_first = R.z_rmp;
          R.target = Tn;
          if (R.it_T < 0) { R.it_T = R.iters; R.t_at_T = elapsed(); R.z_at_T = R.z_rmp; R.lb_at_T = std::isfinite(R.farley) ? R.farley : R.lb_at_T; }
          R.below_T = 1;
          belowIt0 = R.iters;
          decision = false;
          targetStop = false;
          if (o.log >= 2) std::fprintf(stderr, "cg strict-below: z %.9f < T %.0f - %.3g, converging\n", R.z_rmp, Tn, o.target_below_rel * std::max(1.0, Tn));
        }
      }
      const bool deferT = decision && priced < o.target_min_price;   // price the node's LP before a target stop
      if (targetStop && deferT && !merleActive && ub > 0 && R.z_rmp <= static_cast<double>(ub - 1 - off) + 1e-9 && artUse() <= 1e-9) {
        if (!R.tmp_deferred) { R.tmp_deferred = 1; deferIt = R.iters; }
      } else if (targetStop && !merleActive && ub > 0 && R.z_rmp <= static_cast<double>(ub - 1 - off) + 1e-9 && artUse() <= 1e-9) {
        if (R.iters == 1) R.z_first = R.z_rmp;
        R.target = static_cast<double>(ub - 1 - off);
        if (R.it_T < 0) { R.it_T = R.iters; R.t_at_T = elapsed(); R.z_at_T = R.z_rmp; R.lb_at_T = std::isfinite(R.farley) ? R.farley : R.lb_at_T; }
        R.status = "target";
        break;
      }
      // precision mode at decision nodes once 0 < δ = z_RMP - T < prec_delta (entry: tolerances and objective scale,
      // then the LP is re-solved); ε_acc = min(eps, 0.1 δ / T) at every iteration with δ > 0
      if (decision && o.prec_mode && !merleActive && ub > 0 && ub - 1 - off > 0) {
        const double Tn = static_cast<double>(ub - 1 - off), delta = R.z_rmp - Tn;
        if (!prec && delta > 0 && delta < o.prec_delta) {
          prec = true;
          R.prec = 1;
          R.prec_delta0 = delta;
          precIt0 = R.iters;
          R.prec_lp = B->setPrecision(o.prec_lp_tol, o.prec_scale) ? 1 : 0;
          setEpsAcc(o.prec_eps_force > 0 ? o.prec_eps_force : std::min(o.eps, 0.1 * delta / Tn));
          if (o.log >= 2) std::fprintf(stderr, "cg precision mode: delta %.3g T %.0f eps_acc %.3g lp %d\n", delta, Tn, epsAcc, R.prec_lp);
          if (R.prec_lp) { dirty = true; continue; }
        }
        if (prec && delta > 0) setEpsAcc(o.prec_eps_force > 0 ? o.prec_eps_force : std::min(o.eps, 0.1 * delta / Tn));
      }
      // pricing point
      bool stabilized = false;
      if (o.stab == "wentges-lehmer" || o.stab == "wentges-wc" || o.stab == "wentges-wm1" || o.stab == "wentges-zero") {
        for (size_t i = 0; i < nr; ++i) q[i] = alpha * center[i] + (1 - alpha) * pi[i];
        if (o.centre_fix) clipSigns(q);   // the blended point at the row signs (a no-op when the centre's signs are right)
        stabilized = alpha > 0;
      } else if (o.stab == "entropic") {
        const double ts = nowSec();
        ensureEnsemble();
        if (sEnt == 0) sEnt = std::max(1e-3, freezingOrder(*E, pe, deadline()).s_c);
        AscentOptions ao;
        ao.s0 = sEnt;
        ao.iters = o.entropic_m;
        ao.deadline = deadline();   // the in-out ascent obeys the time limit
        AscentResult A = entropicAscent(*E, pe, U, ao);
        pe = A.last;
        sEnt = A.s;
        R.entropic_s = A.s;
        R.entropic_bound = std::max(R.entropic_bound, A.bound);
        R.farley = std::max(R.farley, A.bound);
        q = pe;
        stabilized = true;
        R.t_entropic += nowSec() - ts;
        if (timeUp()) { R.status = "timeout"; break; }
      } else {
        q = pi;
      }
      const double tp = nowSec();
      cands.clear();
      double nuPi = kInf;     // nuBar at the RMP duals, when an exact call there happens
      const double alphaIt = alpha;
      const char *src = "none";
      if (heur) P->heuristic(q, pi, cands);
      if (!cands.empty()) src = "heur";
      if (cands.empty() && stabilized) { exactAt(q, pi, cands); if (!cands.empty()) src = "stab"; }   // exact at the stabilized point
      if (cands.empty() && stabilized) {                           // misprice: price at pi
        ++R.misprices;
        if (o.stab != "entropic" && o.alpha_auto) alpha = std::max(0.0, alpha - 0.1);
        if (o.stab == "entropic") pe = pi;                         // restart the inner sequence at the outer point
        if (heur) P->heuristic(pi, pi, cands);
      }
      bool certified = false;
      if (cands.empty()) {
        if (!(o.entropic_cert && entropicCertificate(pi, cands))) nuPi = exactAt(pi, pi, cands);
        else certified = cands.empty();
        if (!cands.empty() && !std::strcmp(src, "none")) src = "exact";
      } else if (R.iters % o.bound_every == 0) {
        nuPi = exactAt(pi, pi, cands, !(node && node->sigma_graph));   // on G_σ the periodic bound is the DAG pass
      }
      R.t_pricing += nowSec() - tp;
      ++priced;
      if (timeUp()) { R.status = "timeout"; break; }   // a pricing call stopped at the deadline
      if (std::isfinite(nuPi)) {
        R.nu_bar = nuPi;
        lastNu = nuPi;
        lastPi = pi;
        // Farley (Corollary 5a): pi/(1 + nuBar) is dual feasible, so z_LP >= rhs·pi/(1 + nuBar)
        // (+ the bounded columns' terms); rhs·pi = z_RMP for the plain RMP, not with the du Merle box active
        const double far = farleyAt(pi, nuPi);
        if (R.lb_farley_first < 0) R.lb_farley_first = far;
        R.lb_farley_best = std::max(R.lb_farley_best, far);
        if (far > R.farley) { R.farley = far; R.lb_capped = lastCapped; R.lb_fallback = lastFallback; R.lb_wrongsign = false; }
        rcFix(pi, nuPi);
      }
      if (std::isfinite(R.farley)) R.lb = std::max(R.lb, off + ceilLB(R.farley));
      // the trajectory w.r.t. the improving target T = UB - 1 - fixed
      if (R.iters == 1) R.z_first = R.z_rmp;
      if (std::isnan(R.lb_first) && std::isfinite(R.farley)) R.lb_first = R.farley;
      if (ub > 0) {
        R.target = static_cast<double>(ub - 1 - off);
        if (R.it_T < 0 && R.z_rmp <= R.target + 1e-9) {
          R.it_T = R.iters;
          R.t_at_T = elapsed();
          R.z_at_T = R.z_rmp;
          R.lb_at_T = std::isfinite(R.farley) ? R.farley : std::numeric_limits<double>::quiet_NaN();
        }
      }
      if (std::isfinite(R.farley)) {
        const double gapInt = R.z_rmp - static_cast<double>(ceilLB(R.farley));
        for (int k = 0; k < 3; ++k)
          if (R.it_gap[k] < 0 && gapInt < thr[k]) { R.it_gap[k] = R.iters; R.t_gap[k] = elapsed(); }
        if (o.age_off_gap >= 0 && gapInt < o.age_off_gap) agingFrozen = true;
        for (int k = 0; k < 3; ++k)   // the real gap z_RMP - LB_Lagr
          if (R.it_gapz[k] < 0 && R.z_rmp - R.farley < thrZ[k]) R.it_gapz[k] = R.iters;
      }
      if (o.iter_hook) {
        rec = CgOptions::IterLog();
        rec.iter = R.iters;
        rec.z = R.z_rmp;
        rec.lb = R.farley;
        rec.nu = std::isfinite(nuPi) ? nuPi : std::numeric_limits<double>::quiet_NaN();
        rec.alpha = stabilized ? alphaIt : 0.0;
        rec.t = elapsed();
        rec.pricer = cands.empty() ? "none" : src;
        rec.pi = &pi;
        recPending = true;
      }
      // du Merle: no improving column with the box active -> shrink / recentre / switch off
      if (merleActive && cands.empty()) {
        if (merleUse() > 1e-9 && mDelta > 1e-6) { merleUpdate(pi, mDelta * 0.5, mEps * 0.5); continue; }
        merleOff();
        continue;
      }
      // noise test: a forced "converged" stop (nothing may rely on it)
      if (o.test_stop_iter > 0 && R.iters >= o.test_stop_iter && !merleActive) { R.status = "resolution"; break; }
      // termination
      if (v13 && decision && !merleActive) {   // prune (certified), branch at z_RMP <= T (above), or the safeguard
        if (prunedNow()) { R.status = "pruned"; break; }
        if (cands.empty()) {   // the pricer converged: the 52-bit pass (the DAG pass itself on G_σ; else over cert_graph)
          if (GPc) {
            const double nu52 = cert52(pi, cands);
            if (o.check_hook && std::isfinite(nuPi) && std::isfinite(nu52) && NP)   // (Lemma 15): the window pricer's 30-bit nuBar
              o.check_hook("cert52", std::numeric_limits<double>::quiet_NaN(), nuPi, nu52,
                           static_cast<double>(in.nMax() + static_cast<int64_t>(m) + 1) * 0x1.0p-30, false);
            if (std::isfinite(nu52)) { R.nu_bar = nu52; lastNu = nu52; lastPi = pi; }
            if (prunedNow()) { R.status = "pruned"; break; }
          }
          if (cands.empty()) {   // a deferred target stop whose LP converged at z_RMP <= T ends at target
            R.status = R.tmp_deferred && R.z_rmp <= static_cast<double>(ub - 1 - off) + 1e-9 && artUse() <= 1e-9 ? "target" : "resolution";
            if (R.status == "target") { R.target = static_cast<double>(ub - 1 - off); if (R.it_T < 0) { R.it_T = R.iters; R.t_at_T = elapsed(); R.z_at_T = R.z_rmp; } }
            break;
          }
        }
        const double gapT = R.z_rmp - static_cast<double>(ub - 1 - off);
        const bool lbUp = R.farley > decBestLb + 1e-12;
        // z_RMP within decision_tight_rel T of T and LB not increasing: the tight stall count
        if (o.decision_stall_tight > 0 && gapT < o.decision_tight_rel * static_cast<double>(ub - 1 - off) && !lbUp) ++decTight;
        else decTight = 0;
        if (gapT < decBestGap - 1e-12 || lbUp) { decStall = 0; decBestGap = std::min(decBestGap, gapT); decBestLb = std::max(decBestLb, R.farley); }
        else ++decStall;
        const bool sgTime = o.decision_time > 0 && elapsed() > o.decision_time;
        const bool sgIter = o.decision_iters > 0 && R.iters >= o.decision_iters;
        if (decStall >= o.decision_stall || sgTime || sgIter || (o.decision_stall_tight > 0 && decTight >= o.decision_stall_tight)) {
          R.status = "safeguard";
          R.safeguard_why = decStall >= o.decision_stall ? "stall" : sgTime ? "time" : sgIter ? "iters" : "tight";
          break;
        }
      } else if (v13) {   // pruned first, then the gap, then the early stop
        if (prunedNow()) { R.status = "pruned"; break; }
        if (!merleActive && R.z_rmp - R.farley <= o.gap_tol * std::max(1.0, R.z_rmp)) { R.status = "optimal"; R.gap_stop = true; break; }
        const bool pruneOpen = node && o.early_node == "prune" && ub > 0 && R.lb + 1 >= ub &&
                               R.z_rmp + static_cast<double>(off) > static_cast<double>(ub - 1) + 1e-9;
        if (o.early_stop && !merleActive && !pruneOpen && std::isfinite(R.farley) &&
            ceilLB(R.farley) >= static_cast<int64_t>(std::ceil(R.z_rmp - o.early_tau))) {
          R.status = "early";
          R.early_stop = true;
          break;
        }
        // no column with rc < -eps at the kernel's resolution, gap above gap_tol
        if (cands.empty()) {
          if (std::getenv("LBP_DEBUG_CG"))
            std::fprintf(stderr, "cg debug resolution: z %.9f farley %.9f rhs.pi %.9f nuPi %.3g nr %zu bnd %zu\n", R.z_rmp, R.farley, rhsDot(pi), nuPi, nr, bnd.size());
          R.status = certified ? "certified" : "resolution";
          break;
        }
      } else {
        if (cands.empty()) { R.status = certified ? "certified" : "optimal"; break; }
        if (!merleActive && R.z_rmp - R.farley <= o.gap_tol * std::max(1.0, R.z_rmp)) { R.status = "optimal"; R.gap_stop = true; break; }
        if (prunedNow()) { R.status = "pruned"; break; }
        if (o.early_stop && !merleActive && std::isfinite(nuPi) && ceilBound(R.farley) == ceilBound(R.z_rmp)) {
          R.status = "early";
          R.early_stop = true;
          break;
        }
      }
      // selection
      if (o.selection == "gibbs") {
        std::vector<Candidate> best;
        auto it = std::min_element(cands.begin(), cands.end(), [](const Candidate &a, const Candidate &b) { return a.rc < b.rc; });
        best.push_back(*it);
        gibbsSelection(pi, best);
        cands.swap(best);
      }
      std::stable_sort(cands.begin(), cands.end(), [](const Candidate &a, const Candidate &b) { return a.rc < b.rc; });
      R.trace_rc.push_back(cands.front().rc);
      R.trace_z.push_back(R.z_rmp);
      R.trace_cols.push_back(static_cast<long>(pool.size()));
      int added = 0;
      for (const auto &c : cands) {
        if (o.selection == "bestk" && added >= std::max(o.kmax, o.price_k) && !sigmaK) break;   // sigma-k: its k diverse columns (root_k) all enter; price_k
        if (o.selection == "gibbs" && added >= 51) break;
        const int a = addPattern(c.a, c.source == kKbest ? 1 : 0);   // a k-best extra (price_k_dive: left out of the cover's pool)
        added += a;
        if (c.source == kHarvest) { R.harvest_added += a; rec.harvest += a; }
      }
      rec.cols = added;
      if (added == 0) {   // every candidate already in the RMP: LP tolerance; certify at pi (exact: no heuristic)
        cands.clear();
        nuPi = exactAt(pi, pi, cands, false);
        bool fresh = false;
        for (const auto &c : cands) fresh |= addPattern(c.a) > 0;
        if (!fresh && std::getenv("LBP_DEBUG_CG")) {
          const auto &xx = B->primal();
          const auto &rcl = B->reducedCosts();
          for (const auto &c : cands) {
            const int k = pool.find(c.a);
            const int j = k >= 0 && static_cast<size_t>(k) < lpOf.size() ? lpOf[static_cast<size_t>(k)] : -2;
            std::fprintf(stderr, "cg debug: cand rc %.3e pool %d lp %d x %.3g lprc %.3e zeroUb %d farley %.9f z %.9f rhs.pi %.9f nu %.3g\n", c.rc, k, j,
                         j >= 0 ? xx[static_cast<size_t>(j)] : -1.0, j >= 0 ? rcl[static_cast<size_t>(j)] : 0.0,
                         k >= 0 && static_cast<size_t>(k) < zeroUb.size() ? zeroUb[static_cast<size_t>(k)] : 0, R.farley, R.z_rmp, rhsDot(pi), nuPi);
          }
        }
        if (!fresh && merleActive) {
          if (merleUse() > 1e-9 && mDelta > 1e-6) merleUpdate(pi, mDelta * 0.5, mEps * 0.5);
          else merleOff();
          continue;
        }
        if (!fresh) {
          if (std::isfinite(nuPi)) {
            R.nu_bar = nuPi;
            lastNu = nuPi;
            lastPi = pi;
            { const double fa = farleyAt(pi, nuPi); R.lb_farley_best = std::max(R.lb_farley_best, fa); if (fa > R.farley) { R.farley = fa; R.lb_capped = lastCapped; R.lb_fallback = lastFallback; R.lb_wrongsign = false; } }
            if (std::isfinite(R.farley)) R.lb = std::max(R.lb, off + ceilLB(R.farley));
          }
          if (decision && GPc && !prunedNow()) {   // the 52-bit pass; its columns continue CG
            std::vector<Candidate> c52;
            const double nu52 = cert52(pi, c52);
            if (std::isfinite(nu52)) { R.nu_bar = nu52; lastNu = nu52; lastPi = pi; }
            bool fresh52 = false;
            for (const auto &c : c52) fresh52 |= addPattern(c.a) > 0;
            if (fresh52 && !prunedNow()) continue;
          }
          if (v13 && decision)   // a deferred target stop (target_min_price) with z_RMP <= T ends at target
            R.status = prunedNow() ? "pruned" : R.tmp_deferred && R.z_rmp <= static_cast<double>(ub - 1 - off) + 1e-9 && artUse() <= 1e-9 ? "target" : "resolution";
          else if (v13) R.status = prunedNow() ? "pruned" : (R.z_rmp - R.farley <= o.gap_tol * std::max(1.0, R.z_rmp) ? "optimal" : "resolution");
          else R.status = "optimal";
          break;
        }
      }
      R.cols_added += added;
      if (R.iters == deferIt) R.tmp_cols = added;
      // Wentges alpha: subgradient direction rule (PSUV 2018) at q
      if ((o.stab == "wentges-lehmer" || o.stab == "wentges-wc" || o.stab == "wentges-wm1" || o.stab == "wentges-zero") && o.alpha_auto && stabilized &&
          !cands.empty()) {
        const std::vector<int32_t> &a = cands.front().a;
        double g = 0;
        for (size_t i = 0; i < n; ++i) g += (rhs[i] - U * a[i]) * (pi[i] - q[i]);
        for (size_t p = 0; p < m; ++p) {
          const double t = rowHits(pairs[p], a) ? 1.0 : 0.0;
          g += (rhs[n + p] - U * t) * (pi[n + p] - q[n + p]);
        }
        alpha = g > 0 ? std::max(0.0, alpha - 0.1) : std::min(0.9, alpha + 0.1);
      }
      if (o.log >= 2)
        std::fprintf(stderr, "cg it %ld z %.9f lb %lld farley %.9f nubar %.3g cols %zu alpha %.2f t %.3f\n", R.iters, R.z_rmp,
                     (long long) R.lb, R.farley, R.nu_bar, pool.size(), alpha, elapsed());
    }
    flushRec();
    if (belowIt0 >= 0) R.below_T_iters = R.iters - belowIt0;
    R.alpha_end = alpha;
    // a converged RMP that keeps artificials is infeasible only by a Farkas certificate;
    // a failed test with an improving Farkas column means the LP was not converged: add it and resume column generation
    if (B->numCols() > 0 && (R.status == "optimal" || R.status == "resolution" || R.status == "certified") && !merleActive) {
      if (dirty) {
        if (o.lp_deadline) B->setTimeLimit(0);   // the final re-solve (warm) runs to the end
        if (B->solve(true) != lp::Status::Optimal) R.status = "lp-error";
        dirty = false;
        R.lp_iters += B->iterations();
      }
      double sl = 0;
      if (solvedStatus(R.status)) {
        const auto &x = B->primal();
        for (int j : slackCols) sl += x[static_cast<size_t>(j)];
        for (int j : artCols) sl += x[static_cast<size_t>(j)];
      }
      if (sl > 1e-6 && o.farkas) {
        FarkasResult F = farkasTest();
        R.farkas_why = F.why;
        ++R.farkas_reasons[F.why + (F.certified || F.column.empty() ? "" : legalDense(F.column) ? "+column" : "+illegal-column")];
        if (o.log >= 1)
          std::fprintf(stderr, "cg farkas: artificials %.3g -> %s (bits %d, p.d %.6Lg, max %.6Lg, bb %ld, %.3f s)\n", sl, F.why.c_str(), F.bits, F.pd,
                       F.best, F.bb_nodes, F.t);
        if (F.certified) {
          R.lp_infeasible = true;
          if (o.check_hook) o.check_hook("farkas", static_cast<double>(F.best), static_cast<double>(F.pd), 0, 0, false);
        } else if (!F.column.empty() && farkasRounds < o.farkas_rounds && !timeUp() && legalDense(F.column) && addPattern(F.column) > 0) {
          ++farkasRounds;
          ++R.farkas_cols;
          done = false;
          goto resume;
        }
      }
    }
    // the concurrent portfolio must have finished before the root is decided (its UB)
    if (async) pollPortfolio(true);
    R.ub = ub;
    if (P) {
      R.t_pr_heur = P->stats().t_heuristic;
      R.t_pr_window = P->stats().t_window;
      R.t_pr_kernel = std::max(0.0, P->stats().t_exact - P->stats().t_window);
      R.heuristic_rounds = P->stats().heuristic_rounds;
      R.kbest_capped = P->stats().kbest_capped;
      R.harvest_reported = P->stats().harvest_reported;
      R.window_calls = P->stats().window_calls;
      R.window_dp = P->stats().window_dp;
      R.t_window = P->stats().t_window;
      R.kbest_offered = P->stats().kbest_offered;
    }
    if (GP) {
      R.on_graph = true;
      const GraphPricerStats &gs = GP->stats();
      R.graph_calls = gs.calls;
      R.graph_dp = gs.dp_passes;
      R.graph_bb = gs.bb_nodes;
      R.graph_capped = gs.bb_capped;
      R.pair_capped = gs.bb_capped;
      R.graph_t = gs.t;
      R.graph_max_cutwidth = gs.max_cutwidth;
      R.graph_sum_cutwidth = gs.sum_cutwidth;
      R.graph_sum_mean_cutwidth = gs.sum_mean_cutwidth;
      R.graph_max_bits = gs.max_exact_bits;
      R.graph_scale_bits = gs.calls > 0 ? gs.min_scale_bits : 0;
    }
    if (SP) {
      const SplitPricerStats &ss = SP->stats();
      R.split_calls = ss.calls;
      R.split_nodes = ss.nodes;
      R.split_capped = ss.capped;
      R.split_bigK = ss.big_K;
      R.split_cols = ss.cols;
      R.split_maxK = ss.max_K;
      R.split_sumK = ss.sum_K;
      R.split_t = ss.t;
      R.split_t_dp = ss.t_dp;
      R.split_t_enum = ss.t_enum;
      R.split_fb_kdp = ss.fb_kdp;
      R.split_fb_bb = ss.fb_bb;
      R.split_fb_timeout = ss.fb_timeout;
      R.graph_scale_bits = ss.calls ? ss.min_bits : R.graph_scale_bits;
      R.split_t_cuts = ss.t_cuts;
      R.split_khist.assign(ss.khist, ss.khist + 65);
      R.split_min_bits = ss.min_bits;
      R.kbest_offered = ss.kbest_offered;
    }
    for (const NodePricer *np : {NP.get(), NPh.get()}) {   // the node pricers' time by component
      if (!np) continue;
      const NodePricerStats &s = np->stats();
      R.t_pr_kernel += s.t_kernel;
      R.t_pr_window += s.t_window;
      R.t_pr_fknap += s.t_fknap;
      R.t_pr_dpfb += s.t_dpfb;
      R.t_pr_bb += std::max(0.0, s.t - s.t_kernel - s.t_window - s.t_fknap - s.t_dpfb);
      R.kernel_calls += s.kernel_calls;
      R.bb_nodes += s.bb_nodes;
    }
    if (NPh) R.t_pr_filter += std::max(0.0, R.graph_heur_t - NPh->stats().t);   // the knapsack-first step's membership tests
    for (const GraphPricer *gp : {GP.get(), GPf.get(), GPc.get()})
      if (gp) R.t_pr_graph += gp->stats().t;
    if (NP) {
      R.fknap_calls = NP->stats().fknap_calls;
      R.pair_leaves = NP->stats().leaves;
      R.harvest_reported = NP->stats().harvest_reported;
      R.dp_fallback += NP->stats().dp_calls;
      R.window_dp = NP->stats().window_dp;
      R.pair_capped = NP->stats().bb_capped;
    }
    R.lp_retries = B->retries();
    R.lp_primal = B->primalSolves();
    R.lp_dual = B->dualSolves();
    R.cols_pool = pool.size();
    if (E) R.dp_passes += E->passes();
    if (B->numCols() > 0 && solvedStatus(R.status)) {
      if (dirty) {   // columns removed / added after the last solve: re-solve (warm) for the solution and basis
        if (o.lp_deadline) B->setTimeLimit(0);   // the final re-solve (warm) runs to the end
        if (B->solve(true) != lp::Status::Optimal) R.status = "lp-error";
        dirty = false;
        R.lp_iters += B->iterations();
      }
    }
    if (B->numCols() > 0 && !solvedStatus(R.status) && R.status == "timeout") {   // the LP's columns for a resumed solve
      for (size_t j = static_cast<size_t>(firstPatternLp); j < lpPool.size(); ++j) R.lpCols.push_back(lpPool[j]);
      R.duals = pi;
      R.lpRows = pairs;
      R.lpCuts = cuts;
    }
    if (B->numCols() > 0 && solvedStatus(R.status)) {
      const auto &x = B->primal();
      if (exch.empty()) {
        for (size_t j = 0; j < lpPool.size(); ++j) {
          if (lpPool[j] < 0) continue;
          if (x[j] > 1e-12) R.lambda.emplace_back(lpPool[j], x[j]);
        }
      } else {
        std::vector<std::pair<std::vector<int32_t>, double>> lam;
        for (size_t j = 0; j < lpPool.size(); ++j)
          if (lpPool[j] >= 0 && x[j] > 1e-12) lam.emplace_back(pool.dense(static_cast<size_t>(lpPool[j])), x[j]);
        for (auto &l : recoverExchanges(std::move(lam))) R.lambda.emplace_back(pool.insert(l.first).first, l.second);
      }
      for (int j : slackCols) R.slack += x[static_cast<size_t>(j)];
      for (int j : artCols) R.slack += x[static_cast<size_t>(j)];
      // "no solution" only for a converged LP (no improving column; not an early stop, a prune or a time limit) whose
      // artificials stay above 1e-6 — an early-stopped full-pattern master kept 1.2e-7 on AI-1002 instances with a perfect
      // packing and was declared infeasible
      // artificials left are not a proof (lp_infeasible is set by the Farkas test above, certified only)
      R.art_left = R.slack > 1e-6;
      R.duals = pi;
      R.lpRows = pairs;
      R.lpCuts = cuts;
      // final LP for the children
      for (size_t j = static_cast<size_t>(firstPatternLp); j < lpPool.size(); ++j) R.lpCols.push_back(lpPool[j]);
      for (const auto &X : exch) R.lpExch.push_back({X.i, X.S});
      if (!B->getBasis(R.basisCols, R.basisRows)) { R.basisCols.clear(); R.basisRows.clear(); }
    }
    if (!v13 && R.status == "optimal" && !R.gap_stop && std::isfinite(R.z_rmp))
      R.farley = std::max(R.farley, R.z_rmp / (1 + std::max(0.0, R.nu_bar)));
    if (std::isfinite(R.farley)) R.lb = std::max(R.lb, off + ceilLB(R.farley));
    if (budget && ub > 0) R.lb = std::min(R.lb, ub);   // a bound on OPT: the budget master holds only solutions <= UB - 1
    // item test (Corollary 5) with the last exact call at the RMP duals
    if (std::isfinite(lastNu) && !lastPi.empty() && !(ub > 0 && R.lb >= ub)) itemTest(lastPi, lastNu);
    R.cap = cap;
    if (o.itemfix && R.itemfix_fixed > 0) {   // the item test restricts the master to improving solutions
      for (size_t i = 0; i < n; ++i)
        if (rhs[i] > 0 && cap[i] <= 0) { R.lb = std::max<int64_t>(R.lb, ub); R.status = "pruned"; R.pruned_by_item = 1; }   // item i cannot be covered
    }
    if (prec) R.prec_iters = R.iters - precIt0;
    R.t_total = elapsed() + (node ? 0 : D.t_portfolio + D.t_bounds);   // t_init also holds the column setup, already in elapsed()
  }
};


}  // namespace

CgResult runColGen(const Instance &in, const InitData &D, const CgOptions &o, ColumnPool &pool, const NodeSpec *node,
                   AsyncPortfolio *async) {
  Engine e(in, D, o, pool, node, async);
  e.run();
  return e.R;
}

}  // namespace lbp::cg
