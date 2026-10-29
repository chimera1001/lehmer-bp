// Bounds.h — lower bounds L1, L2 and the Lehmer bound/duals (
// extended in).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "lbp/Instance.h"

namespace lbp::bounds {

int64_t L1(const Instance &);   // ceil(W / c)
int64_t L2(const Instance &);   // Martello–Toth L2 with the alpha loop

// Lehmer bound (Theorem 3): LB(s) = ceil(sum d_i w_i^s / M_s), M_s = max_a Z_a(s),
// valid for s >= 1, with an upper bound Mbar_s >= M_s computed by:
//   s = 1                         -> bitset subset sum (exact max load)            "bitset"
//   DP cost c*sum(log2 d+1) <= dp -> ssknap, double, Mbar = z (1 + 1e-9)           "ssknap"
//   integer s, w^s fits int64     -> bouknap on w^s (exact)                         "bouknap"
//   otherwise                     -> bouknap on floor(2^30 (w/w_max)^s), Mbar from the
//                                    scaling lemma (P* + 2 N_max) / 2^30            "bouknap-scaled"
// status: ok | error.
struct LehmerLB {
  double s = 1;
  double Ms = 0;          // Mbar_s in units of w_max^s
  double ratio = 0;       // sum d (w/w_max)^s / Mbar_s  (= d·pi^(s))
  int64_t lb = 0;         // ceil(ratio) (rounded down by a relative 1e-9 first)
  std::string status = "ok";
  std::string engine;
};
LehmerLB lehmerBound(const Instance &, double s, double dp_budget = 3e8);

// LB_Leh over a grid of s >= 1 (default {1, 1.5, 2, 3, 4, 6}); best = largest lb
// (smallest s on ties).
struct LehmerBounds {
  std::vector<LehmerLB> grid;
  int64_t lb = 0;
  double best_s = 1;
};
LehmerBounds lehmerBounds(const Instance &, const std::vector<double> &grid = {1, 1.5, 2, 3, 4, 6},
                          double dp_budget = 3e8);

// Lehmer duals: pi^(s)_i = w_i^s / Mbar_s, dual feasible for the master LP
// (pi^(s)·a <= 1 for every pattern a). The starting dual of is the
// pi^(s*) with s* maximizing d·pi^(s) over the grid; w/c is the
// classical centre (= pi^(1) with M_1 replaced by c).
std::vector<double> lehmerDual(const Instance &, const LehmerLB &);
struct StartDual {
  std::vector<double> pi;
  double s = 1;
  double dpi = 0;         // d·pi
  std::string engine;
};
StartDual bestLehmerDual(const Instance &, const std::vector<double> &grid = {1, 1.5, 2, 3, 4, 6});
std::vector<double> wcDual(const Instance &);

}  // namespace lbp::bounds
