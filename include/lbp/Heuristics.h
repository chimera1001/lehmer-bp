// Heuristics.h — bin packing upper bounds.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "lbp/Instance.h"

namespace lbp::heur {

// A packing: one count vector (n entries, item types of the instance) per bin.
struct Packing {
  std::vector<std::vector<int32_t>> bins;
  int64_t nbins() const { return static_cast<int64_t>(bins.size()); }
};
// every bin feasible (w·a <= c) and the counts sum to the demands
bool validPacking(const Instance &, const Packing &);

Packing ffd(const Instance &);   // First Fit Decreasing
Packing bfd(const Instance &);   // Best Fit Decreasing
// First Fit over a random item order; ntilde: items with w >= ceil(c/2) are
// first placed in separate bins (FF-ñ, Quiroz et al. 2015). Mean and best bin
// count over `perms` permutations (splitmix64 seed).
struct FfStats { double mean = 0; int64_t best = 0; };
FfStats firstFitRandom(const Instance &, bool ntilde, int perms, uint64_t seed);

// SS-s: repeatedly remove argmax{Z_a(s)} (ties: larger load, then lex)
// from the residual instance. s = +inf is FFD (Theorem 2).
enum class Seed {
  None,       // plain SS-s
  Largest,    // MBS' (Fleszar & Hindi): every bin seeded with the largest residual item
  LargeItems  // subset-sum-ñ style: items with w >= ceil(c/2) seed their own bins first
};
struct SsOptions {
  double s = 1;
  Seed seed = Seed::None;
  // SS-1+: s = 1 + 1/(4 c ln c); the field s is ignored.
  // argmax Z_a(s) is then the max-load pattern of maximal T(a) = sum a_i w_i log w_i.
  bool plus = false;
  double time_limit = 0;        // seconds, 0 = none
  // Engines:
  //  s = inf                      -> FFD (Theorem 2)
  //  s = 1                        -> bitset subset-sum (ssknap_subsetsum_best; exact SS-1 tie order)
  //  SS-1+                        -> ssknap (double) if c * sum_i (floor(log2 d_i)+1) <= dp_budget,
  //                                  else bouknap on the lexicographic integer profits
  //                                  w_i * M + floor(K w_i ln w_i) ("bouknap-lex")
  //  fractional s, c >= large_c   -> bouknap on floor(2^30 (w_i / w_max)^s) ("bouknap-scaled")
  //  other s                      -> ssknap if the DP cost <= dp_budget, else bouknap on w^s for
  //                                  integer s ("bouknap"), on the scaled profits for fractional s
  // bouknap engines return an exact optimum of their integer objective; their tie-breaking is not
  // the SS rule (larger load, then lex).
  double dp_budget = 3e8;
  int64_t large_c = 100000;
};
struct SsResult {
  std::string status = "ok";    // ok | timeout | n/a | error
  std::string engine;           // ssknap | bitset | bouknap | bouknap-scaled | bouknap-lex | ffd
  Packing packing;
  int64_t kernel_calls = 0;
  double seconds = 0;
};
SsResult ssHeuristic(const Instance &, const SsOptions &);
// the order used by SS-1+ for this capacity
double ssPlusOrder(int64_t c);

// One member of a heuristic portfolio.
struct Variant {
  enum Kind { SS, FFD, BFD } kind = SS;
  std::string name;             // e.g. "SS-1.5", "MBS'-2", "subset-sum-n", "FFD"
  SsOptions opt;
};
// default portfolio: SS-1 (bitset), SS-1.5, SS-2, MBS'-1.5,
// MBS'-2, subset-sum-ñ, FFD, BFD.
std::vector<Variant> defaultVariants();
// the default after the drop rule (a variant whose removal never raises the portfolio
// UB on the full benchmark and that costs more than 10 % of the portfolio time is dropped)
std::vector<Variant> measuredVariants();
// "full" = defaultVariants(), "measured" = measuredVariants()
std::vector<Variant> variantsByName(const std::string &name);

// Portfolio: the variants run in parallel (OpenMP, `threads` threads, dynamic schedule);
// UB = min bins over the runs that finished; all distinct patterns of all finished runs, in a
// deterministic order (independent of the thread count).
// stopAt > 0 (staged; stopAt = max(L1, L2)): FFD, BFD and subset-sum-ñ first; the other SS / MBS'
// variants only while UB > stopAt, cheapest first (one thread: one at a time, stopping at UB = stopAt; more
// threads: all of them in parallel). Skipped variants have status "skipped" and seconds -1. UB is the unstaged one.
struct Portfolio {
  int64_t ub = -1;
  int best = -1;                                // index of the first run attaining ub
  std::vector<std::string> names;               // per run
  std::vector<SsResult> runs;
  std::vector<std::vector<int32_t>> patterns;   // distinct, sorted
};
// staged = false with stopAt > 0: the variants in their order V, one at a time with one thread, stopping at
// UB = stopAt (more threads: all in parallel, no stop)
Portfolio runPortfolio(const Instance &, const std::vector<Variant> &, double time_limit_each, int threads, int64_t stopAt = -1,
                       bool staged = true);
// the default portfolio
Portfolio portfolio(const Instance &, double time_limit_each, int threads);
// SS-s for each s in `ss` and each seed rule in `seeds`
Portfolio portfolio(const Instance &, const std::vector<double> &ss, const std::vector<Seed> &seeds,
                    double time_limit_each, int threads);

}  // namespace lbp::heur
