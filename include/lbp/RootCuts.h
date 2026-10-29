// RootCuts.h — rank-1 (subset-row) cuts at the root, diagnostic only.
//
// After the root CG (early stop off), rounds of: separation of subset-row cuts over triples S of item types in the
// fractional support,
//     Σ_a floor(½ Σ_{i∈S} a_i) λ_a <= floor(½ Σ_{i∈S} d_i)
// (valid for every integer solution with exact coverage; every packing becomes one with the same number of bins by
// deleting surplus copies, so the bound below is valid for z*), and column generation with the cut duals γ <= 0 until
// no column prices out. Pricing (cutPrice): max over the proper patterns of p·a + Σ_c q_c floor(½ s_c(a)) with integer
// profits p = floor(2^30 π) and penalties q = ceil(2^30 γ) <= 0 — a depth-first branch-and-bound over the types of the
// active cuts (counts from the largest down) whose bound is the exact penalty-free value of the remaining types (a DP
// table over the cut types, the other types by one bounded-knapsack DP over the capacity, reconstructed at the leaf);
// penalties only decrease with more items, so the bound is valid, and the search is exact (the "pair-B&B pricer with
// cut penalties" option of, with the cut terms in place of the pair terms). With ν̄ = (upper + N_max) / 2^30 - 1 (the
// scaling lemma) the Lagrangian bound with cuts LB = (d·π + r·γ) / (1 + max(0, ν̄)) is valid at every exact call
// (budget identity with cuts). Separation: the at most per_round most violated triples (violation > viol_tol) of
// the at most cand_types types with the largest fractional coverage; at most max_active cuts are in the LP (cuts with
// zero dual and positive slack are dropped first). No branching, no tree.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lbp/Instance.h"

namespace lbp::bp {

struct RootCutsOptions {
  double time_limit = 600;
  int rounds = 20, per_round = 50, max_active = 12, cand_types = 120;
  double viol_tol = 1e-4;
  long pricer_nodes = 20000000;   // B&B nodes per exact pricing call (then the bound is the penalty-free optimum, still valid)
  long heur_nodes = 20000;        // heuristic pricing within a round: capped search, up to heur_cols improving columns
  int heur_cols = 10;
  double cut_time = 120;          // cap of the cut phase (after the root CG), s; 0 = none
  // stall rule: stop after stall_rounds consecutive rounds whose z_RMP rise is < stall_tol (0: off)
  int stall_rounds = 2;
  double stall_tol = 1e-10;
  int64_t ub_override = -1;       // tests
};

struct RootCutsResult {
  std::string status = "error";   // ok | proof (ceil(LB) >= UB) | timeout | pruned (max(L1, L2) = UB) | error
  int64_t l1 = 0, l2 = 0, ub = -1;
  double z_lp = 0, lb_lp = 0;     // the cut-free root: z_RMP and LB_Lagr
  double z_cuts = 0, lb_cuts = 0; // the RMP with cuts at the end; the best valid bound with cuts
  long cuts_added = 0, rounds = 0, active_end = 0, cg_iters = 0, pricing_calls = 0, pricer_capped = 0;
  double max_viol_first = 0;      // the largest violation found in the first separation
  double t_root = 0, t_cuts = 0, t_total = 0;
  // the certificate (52-bit exact pricing, exact integer Farley bound): the best certified bound, whether a proof was
  // certified, calls, capped calls, time; exact (30-bit) calls in the rounds
  bool stalled = false;           // the stall rule ended the rounds
  long double lb_cert = -1e300L;
  bool proof_cert = false;
  long cert_calls = 0, cert_capped = 0, exact_calls = 0;
  double t_cert = 0;
  std::vector<std::vector<int32_t>> int_bins;   // an integral cut-LP solution (a packing), else empty
  std::vector<double> pi_best;    // item duals of the best bound with cuts, scaled by 1 / (1 + nuBar) (empty: no exact call
  long cuts_at_best = 0;          // improved on lb_cuts' initial value); every a with reduced cost <= T - lb_cuts at the
                                  // point has pi_best·a >= 1 - (T - lb_cuts) (the cut terms are <= 0): a graph member
};

// the cut rounds as a resumable search (one round = column generation with the current cuts to convergence,
// then separation and the new cuts). step(tEnd) runs one round with tEnd as its deadline (a safeguard, steady clock) and
// returns false once the loop has ended (proof, stall, no violated triple, round limit, timeout, error); then R.status is set
// (the certificate at the last converged duals included, as cutRounds). R.ub and the initial R.lb_cuts / R.z_cuts must be set.
class CutRounds {
 public:
  CutRounds(const Instance &, std::vector<std::vector<int32_t>> cols, const RootCutsOptions &, RootCutsResult &R);
  ~CutRounds();
  bool step(double tEnd);
  bool finished() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

// the cut rounds alone on a given column set (the root's LP columns and support), until tEnd (steady clock, s);
// R.ub and the initial R.lb_cuts / R.z_cuts must be set; counters are added to R
void cutRounds(const Instance &, std::vector<std::vector<int32_t>> cols, const RootCutsOptions &, double tEnd, RootCutsResult &R);
// status "proof" only when the 52-bit certificate proves ceil(LB) >= UB (lb_cert); lb_cuts is the 30-bit Farley bound

RootCutsResult rootCuts(const Instance &, const RootCutsOptions &);

// the exact pricer (tests): max over a (0 <= a_i <= cap_i, w·a <= c) of p·a + Σ_c q_c floor(½ Σ_{i∈S_c} a_i),
// p_i >= 0, q_c <= 0. Returns false (and upper = the penalty-free optimum) when nodeLimit is hit.
struct SrCut {
  std::vector<int> S;
  int64_t rhs = 0;
};
bool cutPrice(const Instance &, const std::vector<int64_t> &cap, const std::vector<int64_t> &p, const std::vector<SrCut> &cuts,
              const std::vector<int64_t> &q, long nodeLimit, std::vector<int32_t> &best, int64_t &value, int64_t &upper);

}  // namespace lbp::bp
