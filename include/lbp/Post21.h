// Post21.h —: the post-solve passes of a bp run (own time columns, never counted in time_s).
//
// ensemblePass ("entropic column generation and the Lehmer side"): the pattern ensemble (all nonzero patterns
// a <= d, w·a <= c; the sum-product knapsack of) at the root's converged duals π* (clipped at 0) for s in {1, 10, 100, 1000}:
// log N, F(s), the entropic nuBar_s = F(s)/s - 1, E_{P_s}[v] - 1, H(P_s), Var_{P_s}(v), the Gibbs-identity residual (F - s F' - H with
// F' by a central difference, relative), the sandwich E[v] <= v* <= F(s)/s against the exact kernel's v* (30-bit interval), the
// Lehmer sandwich of Theorem 7(4), the entropic master bound d·π/(1 + nuBar_s) against z_LP and the exact Farley bound (Theorem 7(iv)),
// exp H(P_1000) against the exact count N* of patterns tight at π* (enumeration, capped at 1e9 / the time cap); at the
// duals of root iterations 1, 10, 100 (predicted improving probability vs the observed rate of `samples` exact samples, seeded per instance, 5 σ one-sided); the cost
// ratio of one pass to one exact kernel call; identity (6)0's coarse relaxation bound (g = ceil(c / 2000)) against z_LP; with oneshot
// Theorem 10 (the restricted master over m escort samples at an entropic-ascent iterate against its bound). One CSV row per (point, s)
// (point = pistar | it1 | it10 | it100 | coarse | oneshot); R.x21 gets the summary columns and th_{l81,t82,t83,c84,t88,l810}_*.
// The pass stops at `cap` seconds (passes are estimated first; a pass that would exceed the cap is skipped and logged).
//
// theoremPass: with σ = M1 (UB - 1) - W (final UB, 0 <= σ < M1) the σ-graph (graphFinish, σ-mode member) has as
// many source-terminal paths as there are patterns a <= min(d, c/w) with load >= M1 - σ (counted by enumknap in exact integer mode),
// checked when that count is <= 1e6; R.x21 gets th_p67v_* and the counts.
#pragma once

#include <string>

#include "lbp/BranchPrice.h"
#include "lbp/Instance.h"

namespace lbp::bp {

struct EnsembleOptions {
  double cap = 30;          // seconds for the whole pass
  std::string csv;          // ensemble.csv of this run (empty: no rows)
  bool oneshot = false;     // Theorem 10
  int samples = 1000;       // samples per (point, s); seeds per instance; a violation is a shortfall below 5 σ
  uint64_t seed = 1;
};
void ensemblePass(const Instance &, BpResult &, const EnsembleOptions &);
void theoremPass(const Instance &, BpResult &, double cap);

}  // namespace lbp::bp
