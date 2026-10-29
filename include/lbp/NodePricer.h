// NodePricer.h — exact pricing at a tree node.
//
//   max_a  q·a + Σ_p σ_p [a_i >= 1][a_j >= 1]   over patterns a <= cap, w·a <= c, a not bounded (F)
//
// Ryan-Foster rules (hard, exact-coverage subtrees): an 'L' row with residual rhs 0 excludes the
// patterns with both items; a 'G' row with rhs >= 1 on two types of residual demand 1 excludes the
// patterns with exactly one of them. Other pair terms (pair rows with σ_p != 0, both items
// available) are handled exactly by a
// best-first branch-and-bound over the pairs' options ("together / apart"):
//   σ_p > 0: together (force one i and one j in, +σ_p) | free (+0)
//   σ_p < 0: free (+σ_p) | i excluded | j excluded
// σ_p t(a) = max over the options of (value if a meets the option), so the maximum over the
// leaves is exact; a branch-and-bound node is bounded by its kernel optimum plus the decided
// values plus Σ_undecided max(σ, 0). Every node is one exact kernel call (bouknap split + combo,
// harvesting) on the residual capacity; m' pairs cost at most 2^{#pos} 3^{#neg} leaves, typically
// a handful.
// Forbidden / bounded patterns (column branching, policy): the plain kernel first; its
// best is discarded when bounded; with exactF the leaf is re-solved by fknap with K = |F'| + 1
// (F' = the bounded patterns compatible with the leaf, in residual coordinates).
// nuBar is rigorous (scaling lemma per leaf): q·forced + (P* + N_max)/2^k + σ_acc - 1.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "lbp/ColGen.h"
#include "lbp/Pricer.h"

namespace lbp::cg {

struct NodePricerStats {
  long long calls = 0, kernel_calls = 0, fknap_calls = 0, leaves = 0, bb_nodes = 0, dp_calls = 0, window_dp = 0, bb_capped = 0;
  long long harvest_reported = 0;
  double t = 0;
  // time inside t by component — the plain kernel (bouknap), its state-budget DP fallback, fknap (bounded
  // patterns), the window DP; the rest of t is the pair branch-and-bound's own work
  double t_kernel = 0, t_dpfb = 0, t_fknap = 0, t_window = 0;
};

class NodePricer {
 public:
  // demand: the node's residual demands d̄ (Ryan-Foster rules below)
  // lo >= 0: windowed pricing (slack budget, Theorem 6): only patterns with load >= lo (exact-load
  // integer DP over the window when the kernel's best lies below it); polluted = "fknap" | "bb"
  NodePricer(const Instance &, const PricerOptions &, const std::vector<int64_t> &cap, const std::vector<PairRow> &pairs,
             const std::vector<BoundedCol> &bounded, const std::vector<int64_t> &demand, int64_t lo = -1,
             const std::string &polluted = "fknap");
  // q: pricing point over [items | pairs]; y: the RMP duals (candidates' rc are w.r.t. y).
  // exactF: re-solve leaves whose plain best is bounded with fknap (otherwise such a leaf only
  // contributes its plain nuBar and sets bestBounded).
  ExactInfo exact(const std::vector<double> &q, const std::vector<double> &y, std::vector<Candidate> &out, bool exactF);
  bool bestBounded() const { return bestBounded_; }   // last call: the overall best plain pattern was bounded
  bool isBounded(const std::vector<int32_t> &a) const;
  const NodePricerStats &stats() const { return st_; }
  void setEps(double e) { o_.eps = e; }   // (precision mode): the column-acceptance threshold

 private:
  struct Leaf;
  bool small_;
  const Instance &in_;
  PricerOptions o_;
  std::vector<int64_t> cap_, dem_;
  int64_t lo_ = -1;
  bool bb_ = false;
  std::vector<PairRow> pairs_;
  std::vector<std::vector<int32_t>> F_;
  std::unordered_set<uint64_t> Fh_;
  int64_t nmax_;
  bool bestBounded_ = false;
  NodePricerStats st_;
  uint64_t hash(const std::vector<int32_t> &a) const;
  std::vector<uint64_t> key_;
};

}  // namespace lbp::cg
