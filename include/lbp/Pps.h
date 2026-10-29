// Pps.h — the perfect-packing search (PPS) of.
//
// Setting: a σ = 0 instance (W = L M1, M1 the largest pattern load) and a packing of L + j bins (j >= 1; the solver's incumbent has
// j = 1). Every bin load is <= M1 and the slacks M1 - load sum to exactly j M1 (Theorem 6), spread over the m non-full bins N. Goal:
// every non-empty bin full (m = 0: a perfect packing; empty bins are dropped as they appear). Moves (each keeps a valid packing):
//   merge   b1, b2 in N: a subset of items(b1) ∪ items(b2) of weight exactly M1 (bitset subset-sum, random reconstruction) becomes a
//           full bin, the rest a bin of slack s1 + s2 (dropped when empty): m -= 1 or 2; when no pair merges, consolidate: the largest
//           subset of weight in (max(l1, l2), M1] whose rest fits — Σ load^2 rises strictly (Falkenauer's fitness), the slack gathers;
//   shift   b in N, f full: a subset of items(b) ∪ items(f) of weight M1 that contains an item of b becomes the full bin, the rest the
//           non-full bin (same slack s_b): the slack moves to other items; the pair (b, f) is tabu for the next tabu moves;
// re-cover (and its partial form): B = N' ∪ {k full bins}, N' ⊆ N with slacks summing to S <= M1 (N' = as much
//           of N as fits, or 2 .. 4 random bins of N), k uniform in 0 .. k_max, at most items_max items; the full bins are random, or (when
//           full patterns are given: always) the bins holding the other items of a random full pattern through a random item of N'
//           (pattern-guided: the residual holds that pattern). The items of B weigh |B| M1 - S
//           (checked at every call: l106). S = M1 (N' = N when j = 1): an exact cover of them by |B| - 1 full bins is a perfect packing
// that agrees with the packing outside B. S < M1: an exact cover of them plus one dummy item of weight S by |B|
//           bins of load M1 leaves every bin of B full except the dummy's, whose slack is S: m drops by |N'| - 1 (the same argument as
// ). ExactCover: the opener of each bin is the remaining type with the fewest full completions in the residual
//           (exact counts by one counting DP and its deconvolution, modulo 2^64, exact below 2^64 sub-multisets; a type without a
//           completion: infeasible at once), dfs_nodes search nodes.
// Schedule: merges first (every pair of N, random order); when none exists, shift moves on random (b, f) until a merge exists again;
// a re-cover every recover_every moves and after shift_cap shifts without a merge (N' = as much of N as fits when it is the whole of N's
// slack M1, else alternately maximal and random 2 .. 4); Luby restarts (restart_unit x luby(i) moves) from a random seed among the
// better half by m (the incumbent, the portfolio's other UB-packings, the engine's other UB-packings: dives, restarts); the first state
// is the seed with the fewest non-full bins.
// Work clock (deterministic, model seconds): 64-bit word operations of the subset-sum and cover tables x kWordSec + moves x kMoveSec;
// run() stops at a work-clock target (honest slices) or at a wall deadline (threads mode). Every packing it reports is a valid
// perfect packing (checked here; the caller certifies it again through its incumbent rule).
#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "lbp/Instance.h"

namespace lbp::bp {

struct PpsOptions {
  int k_max = 4;                  // full bins added to N in a re-cover (uniform 0 .. k_max)
  int items_max = 60;             // residual items of a re-cover at most
  long long dfs_nodes = 200000;   // exact-cover search nodes per re-cover
  long shift_cap = 200;           // shift moves without a merge before a forced re-cover
  long recover_every = 50;        // moves between re-covers
  long restart_unit = 2000;       // Luby unit (moves)
  int tabu = 8;                   // moves a shifted (b, f) pair stays tabu
  uint64_t seed = 1;
  bool validate = false;          // tests: the whole state is checked after every move (PpsStats::invalid)
};

struct PpsStats {
  long long moves = 0, merges = 0, merge_tries = 0, shifts = 0, shift_tries = 0, shift_fail = 0, consolidations = 0;
  long long recovers = 0, recover_found = 0, recover_infeasible = 0, recover_capped = 0, recover_zero = 0, recover_items = 0;
  long long recover_partial = 0, recover_partial_ok = 0, recover_skipped = 0;   // re-covers with S < M1 (dummy) / of them successful / no N'
  long long recover_items_max = 0, restarts = 0, dfs_nodes = 0, word_ops = 0;
  long long l106_checks = 0, l106_viol = 0;   // the re-cover residual weighs (|B| - 1) M1
  long long validated = 0, invalid = 0;       // tests (PpsOptions::validate): states checked / found invalid
  int m_start = -1, m_min = 1 << 30, m_end = -1, seeds = 0, seed_m_min = 1 << 30, seed_m_max = -1;
  long long recover_guided = 0, recover_guided_ok = 0, patterns = 0;   // pattern-guided re-covers / successful; patterns given
  std::string found_by;                       // merge | recover | seed ("" = not found)
  double work_found = -1, t = 0;              // work clock at the packing; wall seconds inside run()
  std::vector<std::pair<double, int>> m_events;   // (work clock, m): the start, every new minimum, every restart (<= 200 entries)
  long long recover_infeasible_by_size[8] = {0};  // infeasible re-covers by residual items: <=10, <=20, ..., <=60, <=70, more
};

class Pps {
 public:
  Pps(const Instance &, int64_t M1, const PpsOptions &);
  // a packing (dense count vectors) with every load <= M1 that covers d; surplus copies are removed; accepted iff it then has
  // at least L + 1 non-empty bins (L = W / M1; at most maxBinsOver more) and is not already a seed
  bool addSeed(const std::vector<std::vector<int32_t>> &bins);
  bool ready() const { return ok_ && !seeds_.empty(); }
  // full patterns (load M1; sparse (type, count)) that guide the re-cover's choice of full bins: half of the re-covers add, for random
  // items x of N', the bins holding the other items of a random pattern through x's type (the residual then contains that pattern)
  void setPatterns(std::vector<std::vector<std::pair<int32_t, int32_t>>> pats);
  // runs until the work clock reaches workEnd (model seconds), a perfect packing, or the steady-clock deadline (0 = none)
  bool run(double workEnd, double deadline = 0);
  bool found() const { return found_; }
  std::vector<std::vector<int32_t>> packing() const;   // the perfect packing: L bins (dense counts over the instance's types)
  const PpsStats &stats() const { return st_; }
  double work() const { return work_; }
  int m() const;
  // model seconds per 64-bit word operation and per move
  static constexpr double kWordSec = 0.4e-9, kMoveSec = 0.2e-6;

 private:
  struct Bin {
    std::vector<int32_t> items;   // item copies (ids into w_ / type_)
    int64_t load = 0;
  };
  bool subsetSum(const std::vector<int32_t> &U, int64_t lo, int64_t hi, int32_t mustItem, std::vector<char> &take, int64_t &got);
  bool merge();
  bool shift();
  bool recover(bool maximal);
  void dropEmpty();
  void validate(const char *where);
  void restart();
  void setState(const std::vector<Bin> &b);
  void noteM();
  void finishFound(const char *by);
  long luby(long i) const;

  const Instance &in_;
  int64_t M1_ = 0, L_ = 0;
  bool ok_ = false, found_ = false;
  PpsOptions o_;
  std::vector<int64_t> w_;        // per item copy
  std::vector<int32_t> type_;     // per item copy
  std::vector<std::vector<int32_t>> copies_;   // per type: its item ids
  std::vector<std::vector<Bin>> seeds_;
  std::vector<uint64_t> seedHash_;
  std::vector<Bin> bins_;
  std::mt19937_64 rng_;
  double work_ = 0;
  long long movesAtRestart_ = 0, nextRecover_ = 0, shiftsNoMerge_ = 0;
  long restartIdx_ = 0, seedTurn_ = 0;
  bool mergeBlocked_ = false, recoverMax_ = true;
  std::vector<std::pair<int64_t, long long>> tabu_;   // (bin-pair key, expiry move)
  std::vector<std::vector<uint64_t>> reach_;          // subset-sum workspace
  std::vector<Bin> result_;
  PpsStats st_;
  std::vector<std::vector<std::pair<int32_t, int32_t>>> pats_;
  std::vector<std::vector<int32_t>> patsOf_;   // per type: the patterns holding it
  bool guideTurn_ = false;
};

}  // namespace lbp::bp
