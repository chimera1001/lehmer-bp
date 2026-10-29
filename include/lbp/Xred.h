// Xred.h — exchange reductions at σ = 0: a perfect-packing presolve (review REFEREE-REPORT-D13, Lemmas R1-R2,
// Algorithm 1; da Silva et al. 2026, Thm 3).
//
// Question: can the residual multiset R of items be packed into L bins of load exactly C (a perfect packing)? Items are kept as
// classes (weight, the original types it is made of: X3 merges items); equal classes are interchangeable. Rules (all proved in the
// report; "completion of a" = a sub-multiset of R \ {a} of weight C - w_a):
//   X0 dead item       a has no completion: no perfect packing
//   X1 exchange |Q|=1  w_a + w_x = C (or w_a = C): fix the bin {a, x} ({a})
//   X2 exchange |Q|=2,3  {a} ∪ Q full and, for every pair {x, y} ⊆ Q, a has no completion avoiding both: fix {a} ∪ Q (Lemma R1)
//   X3 forced pair     a has a completion but none avoiding every item of weight w_x: merge a with one such item (Lemma R2(a))
//   X4 unique pattern  a lies in exactly one full multiset {a} ∪ S: fix it (Lemma R2(b))
// X1, X2 preserve the existence of a perfect packing; X0, X3, X4 hold in every perfect packing. X1 / X2 are not valid under branching
// rules (the swap of the proof can break them): node mode (forbid != null) runs X0, X3, X4 only, the completion tests excluding the
// items the node's apart rules forbid next to the anchor (a relaxation of the node's pattern space, so every "no completion" holds there).
//
// Counts: subset-sum counts of R modulo two 61-bit primes (Π (1 + z^w) truncated at C; removing an item divides by (1 + z^w)). A count
// != 0 mod p proves a completion; 0 mod both primes is only a candidate, confirmed by an exact bitset subset-sum DP before any rule is
// applied (a non-confirmed zero is a "false zero", logged). X4's candidate is a count = 1 mod both primes, confirmed exactly by the
// multiset test (with k_u - 1 copies of each weight u of the found completion S available, a has no completion).
// Every applied rule is written to the log (one line, the exact DP query that justified it); XCheck.h re-verifies a log independently.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace lbp::bp {

struct XItem {
  int64_t w = 0;
  std::vector<int32_t> types;   // the original types of its items (one entry per original item, sorted)
};

struct XredOptions {
  long long work = 1000000000LL;   // cap on the word operations (count updates, lattice terms, DP words, pair candidates)
  double time = 60;                // cap (s); <= 0: none
  bool exchange = true;            // X1, X2 (root only)
  int qmax = 3;                    // X2: |Q| <= qmax (2 or 3)
  bool log = true;                 // keep the rule lines
  bool forcing = true;             // X3, X4 (tests: false, with exchange = false: X0 only)
};

struct XredResult {
  std::string verdict = "open";    // nopacking (X0) | packing (R empty: the fixed bins are a perfect packing) | open
  std::string cap = "none";        // none | work | time | size (C too large for the count arrays) | bad (W != L C)
  long x0 = 0, x1 = 0, x2 = 0, x2q3 = 0, x3 = 0, x4 = 0;
  long false_zeros = 0, false_ones = 0, exact_dps = 0;
  long long work = 0;
  double t = 0;
  std::vector<std::vector<XItem>> fixed;   // the fixed bins
  std::vector<XItem> residual;             // R at the end (merged items included)
  std::vector<std::string> lines;          // the rule lines (log)
  bool changed() const { return x1 + x2 + x2q3 + x3 + x4 > 0; }
};

// forbid(a, b): node mode, true when the node's rules forbid b in a's bin (null: root mode). L = the number of bins (W(R) = L C).
XredResult xredRun(const std::vector<XItem> &items, int64_t C, int64_t L, const XredOptions &opt,
                   const std::function<bool(const XItem &, const XItem &)> *forbid = nullptr);

// the residual decided by the exact-cover DFS (ExactCover.h, run to completion unless timeLimit > 0 or nodeLimit > 0 ends it): status found |
// infeasible | limit; found: the bins of the residual (items)
struct XredDecision {
  std::string status = "limit";
  long long nodes = 0;
  double t = 0;
  std::vector<std::vector<XItem>> bins;
};
XredDecision xredDecide(const std::vector<XItem> &residual, int64_t C, int64_t L, double timeLimit, long long nodeLimit = 0);

// xsearch: a complete search for a perfect packing with the reductions at every node. A node is a plain
// instance "does R have a perfect packing into L bins of load C?" (no branching rules), so X0-X4 (X1, X2 included) run to a fixpoint;
// then blocker branching when an anchor a, a full triple {a, x, y} where X2 fails and a blocker set S (|S| <= 2: a has
// no completion in R \ {a, x, y} \ S, exact DP) exist — children: "apart" (fix {a, x, y}: if a's bin avoids S, every completion of a in it
// holds x or y and Lemma R1's exchange gives a packing with {a, x, y}) and "a merged with s" for each s in S (a's bin holds s); smallest S,
// larger anchors first — else the item a with the fewest completions (the subset-sum count of R \ {a} at C - w_a, in floating point — the
// modular residues do not order; ties: the larger weight): one child per distinct completion of a (up to equal weights), fixing {a} ∪ S.
// Both are complete. One engine serves the whole search: removals and merges update the counts incrementally and are undone from a
// journal on backtracking. Failed residuals are memoised by two 64-bit Zobrist hashes of the weight multiset.
// Caps: time, nodes, trace lines. The trace (rule lines per node, the branchings, every child bin, memo hits) is the certificate of an
// "infeasible" verdict: XCheck.h re-verifies it (each node's rules, the completion enumeration, memo hits by exact multiset comparison).
struct XsearchOptions {
  double time = 60;                // s (<= 0: none)
  long long nodes = 1000000;       // node cap (<= 0: none)
  long long trace_lines = 4000000; // trace cap (an infeasible verdict needs its whole trace)
  long long work = 1000000000LL;   // per-node fixpoint work cap
  bool all_rules = true;           // tests: false = X0 only at the nodes (the branching and the memo do the work)
  bool blocker = true;             // blocker branching before the fewest-completions branching
  bool diag = false;               // E1d: record the first descent (the first child everywhere: "apart" at blocker nodes)
  // the floating counts drift. Fixed:
  // clamped at zero, recomputed from the residual at every fewest-completions branching and every nf_period nodes. legacy_counts (tests
  // only): the old behaviour (no refresh, no clamp)
  int nf_period = 64;
  bool legacy_counts = false;
  bool keep_trace = false;         // tests: keep the trace of a capped search (the deterministic-restart test of tools-after-portfolio's slices)
  long long blocker_work = 200000000LL;   // per-node cap on the blocker search's word operations (then fewest-completions)
};
struct XsearchResult {
  std::string status = "limit";    // found | infeasible | limit
  std::string cap = "none";        // none | time | nodes | trace
  long long nodes = 0, memo_hits = 0, branch_children = 0, rules = 0;
  long long blocker_branches = 0, blocker1 = 0, blocker2 = 0, mrv_branches = 0, blocker_work_capped = 0;
  double t_fix = 0, t_blocker = 0, t_mrv = 0;   // time in the nodes' fixpoints, the blocker searches, the MRV anchor + reach tables
  // E1d (diag): the first descent — its depth, why it ended (dead | mrv | found | memo | cap) with the detail (dead: the item's weight and
  // rank among the residual's items, largest = 1; mrv: the anchor's weight and completion count), each blocker branch on it ("w_a:S"),
  // the triplets (3-item bins) and the large items (2 w >= C) it fixed (rule bins and "apart" bins), and the residual at its end: size,
  // the large items left with their completion counts (floating subset-sum counts)
  int d_depth = -1;
  std::string d_end = "-", d_detail;
  std::vector<std::string> d_steps;
  long d_tri = 0, d_large_fixed = 0, d_res_size = -1, d_res_large = -1;
  std::vector<std::pair<int64_t, double>> d_res_large_counts;   // (weight, completion count), the large items left
  double d_mrv_used = 0, d_mrv_fresh = 0;   // a descent ending at a fewest-completions branching: the anchor's count as used, and recomputed
  long long nf_refreshes = 0;
  int max_depth = 0;
  double t = 0;
  std::vector<std::vector<XItem>> bins;   // found: a perfect packing of the input residual
  std::vector<std::string> trace;         // infeasible: the search tree (see XCheck.h)
};
XsearchResult xsearch(const std::vector<XItem> &residual, int64_t C, int64_t L, const XsearchOptions &opt);

// formatting shared by the log writer and XCheck: "w:t1.t2.t3"
std::string xitemStr(const XItem &a);

}  // namespace lbp::bp
