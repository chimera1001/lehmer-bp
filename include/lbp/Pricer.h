// Pricer.h — pricing for the cutting-stock master.
//
// Integer kernels only: duals are scaled, p_i = floor(2^k q_i), and the
// exact stage returns nuBar(q) = (P* + N_max) / 2^k - 1 >= nu(q) (scaling lemma).
// Every candidate is accepted only by its exact real reduced cost 1 - pi·a < -eps
// with respect to the RMP duals pi (the pricing point q may be a stabilized one).
//   heuristic stage: combo (0/1 over the item types, K-best) and Q sectors (combo
//                    over the types with w <= c/(q+1), q = 1..Q), in parallel
//                    (OpenMP tasks), at 2^coarse_bits when coarse_bits > 0;
//   exact stage:     bouknap (bounded, K-best) or bouknap_solve_split (binary
//                    splitting + combo, best only); on KS_LIMIT (state budget) the
// O(c sum log d) integer DP fallback.
#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "lbp/Instance.h"

namespace lbp::cg {

struct PricerOptions {
  bool combo = true;
  bool sectors = true;
  int Q = 4;
  int K = 20;              // K-best per heuristic pricer (1 = plain combo, best only)
  int K_exact = 20;        // K-best of the exact stage (bouknap)
  int coarse_bits = 0;     // > 0: heuristic stage on floor(2^coarse_bits q)
  int cert_bits = 30;      // exact stage scaling
  bool split = false;      // exact stage by binary splitting + combo (best only)
  double eps = 1e-9;
  int threads = 1;
  size_t mem_budget = 0;   // kernel state budget, 0 = 2 GiB
  // engine of the heuristic K-best lists over 0/1 items: "combo" (combo's K-best mode)
  // or "fknap" (fknap with m_i = 1, nforbid = 0: the same K best distinct 0/1 vectors)
  std::string kbest_engine = "fknap";
  // deterministic effort cap of one heuristic K-best call (DP states); above it the
  // call is abandoned and plain combo's best pattern is used ("up to K-best")
  uint64_t kbest_states = 20000;
  // incumbent harvesting: with split, every improving
  // incumbent of combo on the split instance with rc(pi) < -eps is a candidate too
  // (at most harvest_cap of them per exact call, best rc first)
  bool harvest = false;
  int harvest_cap = 20;
  // node pricer: pair branch-and-bound nodes per call before it stops with the open nodes'
  // best bound as nuBar (valid, not tight; the CG then ends in "resolution" if nothing improves)
  long long pair_bb_cap = 20000;
  // absolute deadline (steady clock, seconds; 0 = none): the node pricer's B&B, the kernels and the window DP stop
  // there and report "not ok"
  double deadline = 0;
  // (K1): columns per exact-load window DP (σ = 0: load exactly M1) and per type-split pricing call.
  // After the forward pass the best pattern whose largest-index chunk is j is read off the choice bits for every chunk j (one backtrack
  // each); up to price_k distinct ones (best first, the argmax included) are offered. 1 = the single column of engine-ablation (no extraction)
  int price_k = 1;
};
// steady-clock seconds (the deadline's clock)
double steadyNow();
// windowed DP above this many cells (types x capacity) is skipped; the plain kernel's bound is used instead
constexpr double kWindowDpMaxCells = 1e8;

enum Source { kCombo = 0, kSector = 1, kExact = 2, kDp = 3, kGibbs = 4, kInit = 5, kHarvest = 6, kWindow = 7, kKbest = 8 };   // kKbest: a k-best extra

struct Candidate {
  std::vector<int32_t> a;
  double rc = 0;           // 1 - pi·a
  int source = kCombo;
};

struct ExactInfo {
  bool ok = false;         // the exact stage produced a valid nuBar
  double nuBar = std::numeric_limits<double>::infinity();
  int64_t Pstar = 0;
  bool fallback = false;   // integer DP fallback used
  bool window = false;     // windowed DP used (exactWindow)
  int64_t bestLoad = -1;   // load of the kernel's optimal pattern
};

struct PricerStats {
  long long heuristic_rounds = 0, combo_calls = 0, sector_calls = 0, exact_calls = 0, dp_calls = 0, kbest_capped = 0;
  long long harvest_reported = 0, harvest_kept = 0, window_calls = 0, window_dp = 0;
  long long kbest_offered = 0;   // extra window-DP columns (beyond the argmax) appended as candidates
  double t_heuristic = 0, t_exact = 0, t_window = 0;
};

class Pricer {
 public:
  Pricer(const Instance &, const PricerOptions &);
  // heuristic stage at q; appends the candidates with rc(pi) < -eps (deterministic order)
  void heuristic(const std::vector<double> &q, const std::vector<double> &pi, std::vector<Candidate> &out);
  // exact stage at q; appends the candidates with rc(pi) < -eps; returns nuBar(q)
  ExactInfo exact(const std::vector<double> &q, const std::vector<double> &pi, std::vector<Candidate> &out);
  // exact pricing restricted to the patterns with load in [lo, M1] (slack budget,
  // 3'(b)/(f)): the plain exact kernel first (q >= 0) and, when its best pattern lies
  // below the window or some q_i < 0 (equality rows), the exact-load integer DP over the window.
  // Returns nuBar over the window (a valid upper bound on max_{a in window} q·a - 1).
  ExactInfo exactWindow(const std::vector<double> &q, const std::vector<double> &pi, int64_t lo, int64_t M1,
                        std::vector<Candidate> &out);
  const PricerStats &stats() const { return st_; }
  int64_t nMax() const { return nmax_; }

 private:
  std::vector<int64_t> scaled(const std::vector<double> &q, int bits) const;
  std::vector<int64_t> scaledSigned(const std::vector<double> &q, int bits) const;
  bool small_;
  const Instance &in_;
  PricerOptions o_;
  int64_t nmax_;
  std::vector<int64_t> mcap_;   // min(d_i, c / w_i)
  PricerStats st_;
};

// Dense bounded-knapsack DP over capacities with integer profits (binary splitting,
// bit-table backtracking): the fallback when combo/bouknap stop on their state
// budget. Returns the optimal value and x (n counts); false on overflow / memory.
bool integerDp(const Instance &, const std::vector<int64_t> &p, std::vector<int64_t> &x, int64_t &z);

// Exact-load variant over a window: max p·x over patterns (x_i <= min(d_i, c / w_i)) with
// load in [lo, hi], profits of any sign. False on overflow / memory or if no pattern has
// a load in the window.
bool integerDpWindow(const Instance &, const std::vector<int64_t> &p, int64_t lo, int64_t hi, std::vector<int64_t> &x,
                     int64_t &z, double deadline = 0, int kAlt = 0, std::vector<std::pair<int64_t, std::vector<int64_t>>> *alts = nullptr);
// (K1): with kAlt > 0, alts != nullptr and lo == hi (exact load), alts receives up to kAlt patterns of load exactly hi other
// than x, each the best pattern whose largest-index chunk (binary splitting, types in index order) is a given chunk j, as (value, x),
// distinct, by value descending; their maximum together with x is z (every pattern has a largest chunk)

// M1 = max{load(a) : a pattern} (exact, bitset subset sum with x_i <= min(d_i, c / w_i)).
int64_t maxPatternLoad(const Instance &);

// Reduced-cost fixing (2). piF = pi / (1 + nuBar) (so piF·a <= 1 for
// every pattern), LB = d·piF, UB the incumbent value.
//  column test: true iff 1 - piF·a > UB - 1 - LB, i.e. a is in no solution of value <= UB - 1;
//  item test:   true iff every pattern with a_i >= k fails the column test (then a_i <= k - 1
//               holds in every solution of value <= UB - 1); one bounded knapsack (bouknap,
//               scaled at 2^bits, rigorous upper bound on piF·a) with item i forced in k times.
bool rcFixColumn(const std::vector<double> &piF, double LB, int64_t UB, const std::vector<int32_t> &a);
bool rcFixItem(const Instance &, const std::vector<double> &piF, double LB, int64_t UB, size_t i, int64_t k, int bits = 30);

}  // namespace lbp::cg
