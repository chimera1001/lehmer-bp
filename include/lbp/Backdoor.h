// Backdoor.h — backdoor peeling at σ = 0, learned reserved sets (spec;
// reference algorithm: with rollout = false, beam = 3, maxD = 6 this code takes its decisions).
//
// Question (as Xred.h): does the residual multiset R pack into L bins of load exactly C? "Large": 2 w > C (at most one per bin).
// Hypothesis H(D, E), for a reserved multiset D ⊆ R (copies of small weights) and a set E of exempt large weights: in the perfect packing
// sought, the bin of every large item whose weight is not in E holds no item of D. The reserved cascade (learn.fast_cascade +
// learn3.propagate), a large anchor a ∉ E at a time, larger weights first, one rule per anchor weight per sweep:
//   X1  an unreserved item x with w_a + w_x = C: fix {a, x}
//   E   no completion of a in R \ D (exact DP): a's weight joins E (its completions may use D; the rules below no longer apply to it); more
//       than maxexempt weights in one sweep sequence reject D (the prototype's count: a fresh set per cascade call, the budget reduced by
//       the weights exempted by earlier calls of the same propagate)
//   X2  a full triple {a, x, y} of unreserved items such that a has no completion in (R \ D) \ {a, x, y} (the subset-sum count mod a
//       61-bit prime as a filter, every zero confirmed by an exact bitset DP): fix {a, x, y}
//   U   (at a stall of X1 / X2) the largest a ∉ E with exactly one completion in R \ D (as a multiset of weights; the bounded-multiset
//       count as a filter, confirmed by enumeration): fix it; then the sweeps again
//   stop as soon as |R| <= kernel (the kernel's own large items are never peeled under the hypothesis).
// Lemma (conditional exchange; test_backdoor "lemma"): if a perfect packing exists in which the bins of the large items not in E avoid D,
// one exists that contains every bin the cascade fixed, with the same property for the items left. Proof: X1 / X2 are Lemma R1's exchange
// restricted to R \ D — a's bin {a} ∪ S has S ⊆ R \ D (the hypothesis), S holds x or y (no completion avoids both); swapping S \ {x} with y
// (S with x for X1) moves items of weight < C / 2 (no large item, no item of D) into y's bin, so a large item's bin there still avoids D;
// U holds in every such packing; E only shrinks the hypothesis. The cascade proposes packings, it never proves infeasibility: a packing it
// leads to is checked bin by bin on the original items (the complete certificate).
//
// Learning D at a stall (|R| > kernel; learn4.conflict_children, learn3.children, learn4.solve):
//   conflict triples: every large a with free copies, every full triple {a, x, y} of free items whose count of completions avoiding x, y
//   (N - N_x - N_y + 1 mod p) is in [1, maxconf]; the max_triples smallest (count, a, x, y) are enumerated exactly (more than maxconf:
//   dropped); per conflicting completion the reserve sets of one weight that make it impossible (f_w - m_w + 1 <= 3 copies, never a, x, y),
//   combined over the completions (|H| <= 4, <= 400 combinations); at most maxcand candidates (fewest conflicts, then smallest |H|);
//   + the "few" candidates: the two anchors with the fewest (2..maxconf) completions, the sets killing all but one completion;
//   score of H = the bins the cascade with D ∪ H fixes (from the stall); rollout (on): the rollout set (the best rollout_k by score, every
// positive single-item reserve —) continues greedily with the best child for rollout_depth stalls and scores the total;
//   depth first over the best `beam` children with a positive score, |D| <= maxD;
//   at |R| <= kernel: xsearch (Xred.h, no hypothesis, complete) on the residual (reserved items included); a packing is expanded with the
//   fixed bins and checked; none (or capped) -> backtrack.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "lbp/Xred.h"

namespace lbp::bp {

struct BackdoorOptions {
  double time = 30;              // the budget (s)
  int kernel = 60;               // κ: the cascade stops at |R| <= kernel
  int maxconf = 12;              // conflict triples / few anchors: 1 (2) .. maxconf completions
  int maxcand = 150;             // conflict candidates per stall
  int max_triples = 200;         // conflict triples enumerated per stall
  int few_anchors = 2;           // anchors of the "few" candidates
  int combos = 400;              // reserve-set combinations kept per triple
  int maxH = 4;                  // |H| per candidate
  int beam = 5;
  int maxD = 8;
  int maxexempt = 4;
  bool rollout = true;
  int rollout_k = 5;             // children rolled out (by score), plus every positive single-item reserve
  int rollout_depth = 1;         // greedy continuation: stalls after the child's own
  int rollout_singles = 5;       // positive single-item reserves rolled out beyond the first rollout_k
  double mem_gb = 4;             // the children's states kept per expansion (the others are recomputed when needed)
  double finish_s = 5;           // xsearch cap per residual (s)
  long long finish_nodes = 1000000;
  bool cache = true;             // expansions cached by state (off: every node re-evaluated, as the prototype; the reproduction test)
  bool verbose = false;          // a line per search node (the prototype's verbose output) into BackdoorResult::lines
};

struct BackdoorCand {           // a root candidate (the detail log)
  std::vector<int64_t> H;       // weights (with repeats)
  long conf = -1;               // conflict count of its triple (-1: a "few" candidate)
  long score = -1;              // bins fixed by the cascade with D ∪ H (-1: rejected; -2: not evaluated, |D ∪ H| > maxD)
  long rollout = -1;            // rollout total (-1: no rollout)
  int rank = 0;                 // rank after the ordering (1 = explored first; 0: not explored)
};

struct BackdoorResult {
  std::string status = "none";            // found | none (search exhausted) | limit (time) | rejected (D = ∅ rejected) | bad (W != L C) |
                                          // size (C > 2^24)
  std::vector<std::vector<XItem>> bins;   // found: a perfect packing of the input items (checked: weights, loads, the items' types)
  std::vector<int64_t> D;                 // found: the reserved weights (with repeats, increasing)
  std::vector<int> ranks;                 // found: per level, the rank of the child taken (1 = best)
  std::vector<long> scores, runner_up;    // per level: the child's score (bins its cascade fixes), the best other child's
  std::vector<long> step_bins;            // per level: the bins its cascade fixed
  long evals = 0, nodes = 0, rollouts = 0, rollout_evals = 0, finishes = 0, finish_found = 0, cache_hits = 0;
  long base_bins = 0, depth = 0, resid = -1, exempt_max = 0;
  long long xs_nodes = 0;                 // xsearch nodes on the residual of the packing found
  long false_zeros = 0, false_ones = 0, exact_dps = 0, rules_x1 = 0, rules_x2 = 0, rules_u = 0, exempts = 0, rejects = 0;
  double t = 0, t_finish = 0, t_children = 0, t_score = 0, t_rollout = 0;
  std::vector<BackdoorCand> root;         // the root's candidates, in evaluation order
  std::vector<std::string> lines;         // verbose: one line per search node
};

// items: the multiset (classes by weight; equal weights are interchangeable); W(items) must equal L C
BackdoorResult backdoorRun(const std::vector<XItem> &items, int64_t C, int64_t L, const BackdoorOptions &o);

// the reserved cascade alone (tests): from items with the reserved weights D (copies), kernel / maxexempt as in o. Returns false when D is
// rejected; else the bins fixed, the residual (weights) and the exempt weights
bool backdoorCascade(const std::vector<int64_t> &items, const std::vector<int64_t> &D, int64_t C, const BackdoorOptions &o,
                     std::vector<std::vector<int64_t>> &bins, std::vector<int64_t> &residual, std::vector<int64_t> &exempt);

}  // namespace lbp::bp
