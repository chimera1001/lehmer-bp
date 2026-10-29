// ExactCover.h — the exact residual finish of a dive.
//
// Decide whether items (distinct weights w with counts) can be packed into `bins` bins of load exactly `load` each (at σ = 0 an
// improving completion of a dive is such a perfect packing of the residual, Theorem 6). Depth first, one bin at a time: the bin
// is opened by the smallest remaining item (every bin is identical, so this item's bin can be chosen first), and its other items
// are chosen over the types from the largest down (counts within the remaining ones), pruned by subset-sum feasibility — a bitset of
// the loads reachable with the types below the current one (recomputed per bin) must contain the load still missing. Complete bins
// recurse; a failure backtracks into the bin's other completions. Stops at the time limit (status limit).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace lbp::bp {

struct ExactCoverResult {
  std::string status = "limit";                 // found | infeasible | limit
  std::vector<std::vector<int32_t>> bins;       // found: per bin the counts over the given types
  long long nodes = 0;
  long long ops = 0;                            // 64-bit word operations of the subset-sum tables (deterministic work measure)
  double t = 0;
};

// w: distinct positive weights; cnt: their counts; total weight must equal bins * load (else infeasible at once)
// nodeLimit > 0: also stop after that many search nodes (deterministic effort cap)
// (PPS re-cover): prio (per input type, may be null) chooses the item that opens each bin — the
// remaining type of the smallest prio (ties: the smaller weight); null = the smallest remaining item. Any remaining item may
// open the next bin (the bins are identical and the item is in one of them), so the search stays complete. timeLimit < 0: no clock
ExactCoverResult exactCover(const std::vector<int64_t> &w, const std::vector<int64_t> &cnt, int64_t load, int64_t bins, double timeLimit,
                            long long nodeLimit = 0, const std::vector<double> *prio = nullptr);

}  // namespace lbp::bp
