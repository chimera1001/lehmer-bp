// SplitPricer.h — type-split pricing at σ = 0 nodes.
//
// max_a q·a + Σ_rows q_r hit_r(a) + Σ_cuts q_c floor(Σ_{i∈S_c} u_ci a_i)
//   over the full patterns a (load w·a = M1, Theorem 6) with a <= cap and the node's hard Ryan-Foster rules
//
// (the pattern space of NodePricer with lo = M1; pair / count rows and Ryan-Foster rules exactly as NodePricer.h). Per call,
// K = the types of the rows with a term (hard rules, nonzero duals) and of the cuts with a nonzero dual, R = the other types
// with cap > 0. With p = floor(2^b q) (b = 52, lowered only if a pattern value could reach 2^59):
//   B(l) = max{p_R·a_R : w_R·a_R = l, a_R <= cap_R}, one exact-load bounded-knapsack DP over R (binary splitting, choice bits,
//          AVX-512 when available), l = 0 .. M1;
//   the K-subpatterns are enumerated depth first (types in increasing index, counts from the cap down) with the bound
//   V + Σ_{undecided rows} max(0, r_r) + H_d(M1 - L), H_d the exact-load table of the remaining K types (items and positive
//   count steps only) on top of B — a relaxation (cut terms <= 0 and the negative row terms dropped), and H_d = -inf when no
//   completion of exact load exists; a leaf is worth V + B(M1 - L).
// The k best leaves (distinct a_K) give k distinct columns (their completions recovered from the choice bits); the best leaf is
// the exact integer maximum P*, so nuBar = (P* + err) / 2^b - 1 with err = N_max + #rows + Σ_cuts floor(cap(S)/2) is the 52-bit
// certificate of Lemma 15 (no second pass); err counts floor(u·cap_S) per cut. An effort cap on the enumeration nodes keeps nuBar rigorous: the unexplored
// subtrees contribute their bounds (capped calls are counted). Bounded (column-branching) patterns are not handled: the
// caller uses NodePricer at such nodes.
// exactFull() is the exact pass after a capped call — the K-DP with state (load, the open pair rules' "first type
// taken" bits, the open cuts' residues Σ m a mod q: 1 bit for u = ½, 2 bits for q = 3) over the K types in order, its leaves completed by B (exact, one column), when its
// state count Σ_d (M1 + 1) 2^{open(d)} is <= kdp_max = 4e6; otherwise the same depth-first B&B over the K-subpatterns with B as
// the completion oracle without the node cap (bounded only by the deadline of PricerOptions; at the deadline the call stays
// capped: its bound is the open subtrees', valid).
// (K1, price_k > 1 in PricerOptions): after the leaves' columns, for the best leaves (at most 4, best first) the R part is
// varied: for every R chunk j the best completion of load M1 - L whose largest chunk is j (chunk j + the B table before j, read off the
// choice bits by one backtrack); improving ones (rc(y) < -eps) are appended, best first, until the call has price_k columns. The
// certificate (nuBar from the best leaf) is unchanged.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "lbp/ColGen.h"
#include "lbp/Pricer.h"

namespace lbp::cg {

struct SplitPricerStats {
  long long calls = 0, dp_chunks = 0, nodes = 0, leaves = 0, capped = 0, big_K = 0, cols = 0;
  int max_K = 0;
  double sum_K = 0;                   // Σ over calls of |K| (mean = sum / calls)
  double t = 0, t_dp = 0, t_enum = 0;
  int min_bits = 64;
  long long fb_calls = 0, fb_kdp = 0, fb_bb = 0, fb_timeout = 0;   // exact passes, by kind, stopped at the deadline
  double t_fb = 0, kdp_states = 0;
  double t_cuts = 0;                  // time of the calls with at least one cut dual (cut-aware pricing)
  long long khist[65] = {0};          // |K| per call (64 = larger)
  long long kbest_offered = 0;        // R-DP chunk-best completions appended (improving at y) beyond the leaves
};

class SplitPricer {
 public:
  // demand: the node's residual demands d̄ (Ryan-Foster together rules need d̄_i = d̄_j = 1); M1: the pattern load (σ = 0);
  // kBest: columns per call; nodeCap: enumeration nodes per call
  SplitPricer(const Instance &, const PricerOptions &, const std::vector<int64_t> &cap, const std::vector<PairRow> &pairs,
              const std::vector<int64_t> &demand, const std::vector<SrRow> &cuts, int64_t M1, int kBest = 10,
              long long nodeCap = 5000000);
  // q: the pricing point over [items | pairs | cuts]; y: the RMP duals (candidates' rc); appends the improving columns
  ExactInfo exact(const std::vector<double> &q, const std::vector<double> &y, std::vector<Candidate> &out);
  // the exact pass: force 0 = the K-DP when its state count <= 4e6, else the uncapped B&B; 1 = the K-DP; 2 = the B&B
  ExactInfo exactFull(const std::vector<double> &q, const std::vector<double> &y, std::vector<Candidate> &out, int force = 0);
  const std::string &lastFallback() const { return lastFb_; }   // "kdp" | "bb" | "" (the last call was not an exact pass)
  void setEps(double e) { o_.eps = e; }
  const SplitPricerStats &stats() const { return st_; }
  // the last call: the exact integer maximum (scaled by 2^lastBits), its argmax (empty: no full pattern), capped
  int64_t lastBest() const { return lastBest_; }
  int lastBits() const { return lastBits_; }
  const std::vector<int32_t> &lastArgmax() const { return lastArg_; }
  bool lastCapped() const { return lastCapped_; }
  int lastK() const { return lastK_; }
  const std::vector<int> &lastKTypes() const { return lastKt_; }
  // all columns of the last call (the k best leaves, improving or not; tests)
  const std::vector<std::vector<int32_t>> &lastColumns() const { return lastCols_; }
  double reducedCost(const std::vector<int32_t> &a, const std::vector<double> &y) const;

 private:
  ExactInfo solve(const std::vector<double> &q, const std::vector<double> &y, std::vector<Candidate> &out, int mode);
  std::string lastFb_;
  const Instance &in_;
  PricerOptions o_;
  std::vector<int64_t> cap_, dem_;
  std::vector<PairRow> pairs_;
  std::vector<SrRow> cuts_;
  int64_t M1_ = 0, nmax_ = 0;
  int kBest_ = 10;
  long long nodeCap_ = 5000000;
  SplitPricerStats st_;
  int64_t lastBest_ = 0;
  int lastBits_ = 52, lastK_ = 0;
  bool lastCapped_ = false;
  std::vector<int32_t> lastArg_;
  std::vector<int> lastKt_;
  std::vector<std::vector<int32_t>> lastCols_;
  // workspace (reused across calls)
  std::vector<int64_t> Bbuf_;             // B with 8 pad elements in front (aligned blocks), size M1 + 1 + 16
  std::vector<uint8_t> bits_;             // choice bits, one row of (M1 + 16) / 8 bytes per chunk
  std::vector<std::vector<int64_t>> H_;
};

}  // namespace lbp::cg
