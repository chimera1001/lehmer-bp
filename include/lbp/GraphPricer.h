// GraphPricer.h — the kept graph G and pricing over its paths.
//
// KeptGraph. The compressed layered knapsack graph left by the graph members and the fixing rounds (graphknap.h): vertices
// in topological order (source 0, terminal nv - 1), each with its layer (the types 0 .. layer - 1 are decided before it)
// and its load. An arc spans the layers [layer(tail), layer(head)); an item arc (type t >= 0, k >= 1 copies) has
// t = layer(tail) and takes k copies of t and none of the other types it spans; a skip arc (type -1) takes none. Every
// source-terminal path is a pattern, and distinct paths are distinct patterns (a pattern fixes the load at every layer).
//
// GraphPricer. forceArc >= 0: one more row after the cuts, Σ_{a ∋ e} λ_a >= 1 (the arc test of in
// its dual form), whose dual is a bonus on the arc e.
// max over the paths a of G with a <= cap, a not bounded (column branching) and the node's hard
// Ryan-Foster rules, of  q·a + Σ_rows q_r coef_r(a)  over [items | branching rows | subset-row cuts]:
//   profits p = floor(2^b q) in int64 (b = 52, lowered only if a path value could reach 2^61), so one pass is exact and
//   nuBar = (P* + err) / 2^b - 1 is a rigorous bound (err = N_max + rows + Σ_cuts floor(cap(S)/2): the floor of each term);
//   count rows z_ik (dual at a_i >= k) and hard count caps are arc-local; a pair row (i < j: apart / together / a dual
//   term) needs one bit while open on the layers (i, j]; a subset-row cut on types S (u = 1/2) one parity bit while open
//   on (min S, max S] — the DP state is (vertex, bits of the open rules), so its cost is Σ_layers |G_l| 2^{w(l)}, w the
//   cutwidth. Rules are kept exact in the DP (hard rules first, then by |dual|) while the cutwidth stays <= max_bits
// (default 12); the others are relaxed (dropped with their best value, an upper bound) and resolved by a
//   best-first branch-and-bound that fixes the counts of their types (x_i = 0 | x_i >= 1, x_j = 0 | both >= 1 for a pair
//   rule, x_t = v for a cut's type) until the relaxed value of the best path equals its true value.
// Forced counts (lo >= 1) remove the skip arcs over the type (a path crosses each layer once),.
//   K-best: the DP keeps the K best entries per state (distinct paths); K = max(harvest k, |F| + 1) so the best non-bounded
// path is in the list (s argument on a DAG); harvesting returns the k best paths with rc < -eps.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "lbp/ColGen.h"
#include "lbp/Instance.h"
#include "lbp/Pricer.h"

namespace lbp::cg {

struct KeptGraph {
  struct Arc {
    int32_t tail = 0, head = 0, type = -1, k = 0;
  };
  int32_t n = 0;
  int64_t c = 0;
  std::vector<int32_t> layer;   // per vertex
  std::vector<int64_t> load;    // per vertex
  std::vector<Arc> arcs;        // sorted by tail
  std::vector<int32_t> first;   // CSR: the out arcs of v are arcs[first[v] .. first[v + 1])
  int64_t itemArcs = 0;
  int32_t nv() const { return static_cast<int32_t>(layer.size()); }
  int32_t term() const { return nv() - 1; }
  bool empty() const { return itemArcs == 0; }
  // from graphknap's compressed arcs (item arcs layer t -> t + 1, skip arcs between vertices of one load, the terminal last):
  // layers, loads, CSR, then pruneMerge(); false if the arcs are inconsistent
  bool build(const Instance &, std::vector<Arc> arcs, int32_t nv);
  // keeps the arcs e with keep[e]; drops the arcs on no source-terminal path; merges a vertex whose only out arc is a skip
  // arc into its head (its in arcs then end there). Returns the new graph (arc indices change)
  KeptGraph filter(const std::vector<char> &keep) const;
  // the pattern a (n counts) is a path of G
  bool hasPath(const std::vector<int32_t> &a) const;
  // the arcs of the path of a (false if a is not a path)
  bool pathArcs(const std::vector<int32_t> &a, std::vector<int32_t> &out) const;
  // calls f for every path (tests; at most limit paths)
  void forEachPath(const std::function<void(const std::vector<int32_t> &)> &f, long limit = 1L << 40) const;
  // the patterns of the arcs of one path from arc indices
  std::vector<int32_t> pattern(const std::vector<int32_t> &arcIdx) const;
  size_t bytes() const;
  void pruneMerge();
  // text form (gcheck dumps): "keptgraph 1", n c nv, the layers, the loads, then one "tail head type k" per arc
  bool saveFile(const std::string &path) const;
  bool loadFile(const std::string &path);
};


struct GraphPricerStats {
  long long calls = 0, dp_passes = 0, bb_nodes = 0, bb_capped = 0, harvested = 0;
  int max_cutwidth = 0;          // all active rules (exact and relaxed), the max over layers, the max over calls
  double sum_cutwidth = 0;       // Σ over calls of the call's max cutwidth (mean = sum / calls)
  double sum_mean_cutwidth = 0;  // Σ over calls of the call's mean cutwidth over the layers
  int max_exact_bits = 0;
  int min_scale_bits = 64;       // the smallest profit scale 2^b over the calls (52 unless lowered for range)
  double t = 0;
};

class GraphPricer {
 public:
  // demand: residual d̄ (Ryan-Foster together rules need d̄_i = d̄_j = 1); pairs: the node's pair / count rows; cuts: the
  // node's subset-row cuts (rows after the pairs). harvest: k best paths returned per call (k <= harvestK).
  GraphPricer(const Instance &, std::shared_ptr<const KeptGraph> G, const PricerOptions &, const std::vector<int64_t> &cap,
              const std::vector<PairRow> &pairs, const std::vector<BoundedCol> &bounded, const std::vector<int64_t> &demand,
              const std::vector<SrRow> &cuts = {}, int harvestK = 10, int maxBits = 12, int32_t forceArc = -1);
  // q: the pricing point over [items | pairs | cuts]; y: the RMP duals (candidates' rc); appends the paths with rc < -eps
  ExactInfo exact(const std::vector<double> &q, const std::vector<double> &y, std::vector<Candidate> &out);
  // the exact integer maximum of the last call (P*, scaled by 2^bits) and its argmax path (tests, certificates)
  int64_t lastBest() const { return lastBest_; }
  int lastBits() const { return lastBits_; }
  const std::vector<int32_t> &lastArgmax() const { return lastArg_; }
  bool lastExact() const { return lastExactFlag_; }
  const GraphPricerStats &stats() const { return st_; }
  const KeptGraph &graph() const { return *G_; }
  double reducedCost(const std::vector<int32_t> &a, const std::vector<double> &y) const;
  // benchmarks (graph-bench): the general K-best pass even without rules
  void setForceGeneral(bool b) { forceGeneral_ = b; }
  // benchmarks / tests: the rule-free pass instead of the lean table pass
  void setLegacyFast(bool b) { legacyFast_ = b; }
  // benchmarks / tests: the lean DP instead of the dense DP for the rules
  void setDenseOff(bool b) { denseOff_ = b; }
  // the exact state DP only while Σ_l |G_l| 2^{w(l)} <= budget (default 2e8), lazy B&B for the other rules
  void setDpBudget(double b);
  // (precision mode): the column-acceptance threshold eps (rc < -eps)
  void setEps(double e);

 private:
  struct Impl;
  std::shared_ptr<Impl> im_;
  std::shared_ptr<const KeptGraph> G_;
  GraphPricerStats st_;
  int64_t lastBest_ = 0;
  int lastBits_ = 52;
  std::vector<int32_t> lastArg_;
  bool lastExactFlag_ = true;
  bool forceGeneral_ = false;
  bool legacyFast_ = false;
  bool denseOff_ = false;
};

// longest paths over G with integer per-type profits p (n) and per-type caps (arcs with k > cap dropped): F (source -> v),
// B (v -> terminal); kNeg where unreachable. Returns the best path value (kNeg: no path).
constexpr int64_t kGraphNeg = INT64_MIN / 4;
int64_t graphLongest(const KeptGraph &, const std::vector<int64_t> &p, const std::vector<int64_t> &cap, std::vector<int64_t> *F,
                     std::vector<int64_t> *B, std::vector<int32_t> *argmax = nullptr);

// (root_pricer = sigma-k): one pass of graphLongest with predecessor / successor arcs; for the vertices in decreasing
// order of F(v) + B(v) (the best path through v) the path through v is rebuilt and kept when its pattern is new and its value is
// >= thr, until k patterns. Returns the best path value (kGraphNeg: no path); out: dense patterns, best first.
int64_t graphKDiverse(const KeptGraph &, const std::vector<int64_t> &p, const std::vector<int64_t> &cap, int k, int64_t thr,
                      std::vector<std::vector<int32_t>> &out);

// (with a node's duals): node-local reduced-cost arc fixing on G. pi: a dual vector
// over the items that is feasible for the node's patterns together with the node's row duals (the Farley-scaled duals of an exact
// pass), rowPlus = the sum of the positive row duals, beta = T - LB(pi). A pattern a of an improving solution has
// pi·a >= 1 - beta - rowPlus (Corollary 5; rows relaxed), so an arc is kept iff some source-terminal path through it, within `in`
// (a bitset over G's arcs; null = all) and the caps, has integer value P_F(v) + p_e + P_B(v') >= floor(2^b (1 - beta - rowPlus))
// - N_max - 1 with p = floor(2^b pi) (b = 52, lowered so that every path value stays below 2^61): a superset of the arcs of
// every improving pattern. out: the kept arcs (bitset, AND-ed with `in`); returns their number (-1: no pass).
// lbMag: the magnitude of the terms of LB(pi) = d·pi + rhs·y (Σ |pi_i| d_i + Σ |y_r| |rhs_r|): beta = T - LB is a
// double whose rounding error grows with it, so the threshold is lowered by 1e-12 max(1, lbMag + rowPlus) (keeps a superset).
int64_t rcArcMask(const KeptGraph &G, const std::vector<uint64_t> *in, const std::vector<double> &pi, double rowPlus, double beta,
                  const std::vector<int64_t> &cap, int64_t nmax, std::vector<uint64_t> &out, double lbMag);
inline bool maskHas(const std::vector<uint64_t> &m, size_t e) { return (m[e >> 6] >> (e & 63)) & 1u; }

// (completion counts): f(v) / g(v) = the numbers of source-v / v-terminal paths (one forward and
// one backward pass in the topological order, long double); N[t] = Σ over the item arcs e of type t of f(tail e) g(head e) = the number
// of paths (patterns) holding type t (a path crosses each layer once, so it uses exactly one arc of t's layer, which fixes its count of
// t); total = f(terminal) = the number of paths. Nk (optional): per type and count k, the paths holding exactly k copies.
// cap (optional): arcs with k > cap[type] are not used (as in the path count of 's check)
void graphCompletionCounts(const KeptGraph &, std::vector<long double> &N, long double *total = nullptr,
                           std::vector<std::vector<long double>> *Nk = nullptr, const std::vector<int64_t> *cap = nullptr);

}  // namespace lbp::cg
