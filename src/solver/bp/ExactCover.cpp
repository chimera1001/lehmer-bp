// ExactCover.cpp — see ExactCover.h.
#include "lbp/ExactCover.h"

#include <algorithm>
#include <chrono>
#include <numeric>

namespace lbp::bp {
namespace {

__extension__ typedef __int128 i128;

double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Search {
  std::vector<int64_t> w;          // ascending
  std::vector<int64_t> rem;        // remaining counts
  int64_t load = 0;
  size_t m = 0;
  std::vector<std::vector<int32_t>> bins;   // complete bins (counts over the sorted types)
  long long nodes = 0;
  double deadline = 0;
  long long nodeLimit = 0;
  bool timeout = false;
  long long ops = 0;
  std::vector<double> prio;        // per sorted type (empty: the smallest remaining item opens)

  bool late() {
    ++nodes;
    if (nodeLimit > 0 && nodes > nodeLimit) timeout = true;
    if (deadline > 0 && (nodes & 1023) == 0 && nowSec() > deadline) timeout = true;
    return timeout;
  }
  static bool test(const std::vector<uint64_t> &b, int64_t r) { return (b[static_cast<size_t>(r) >> 6] >> (r & 63)) & 1u; }

  // the bin's types j, j-1, ..., 0: count of type j, then the rest; reach[j] = the loads reachable with types 0 .. j-1
  bool fill(std::vector<int32_t> &x, const std::vector<std::vector<uint64_t>> &reach, long j, int64_t r, int64_t binsLeft) {
    if (late()) return false;
    if (r == 0) {
      bins.push_back(x);
      if (solve(binsLeft - 1)) return true;
      bins.pop_back();
      return false;
    }
    if (j < 0) return false;
    const size_t t = static_cast<size_t>(j);
    const int64_t kmax = std::min(rem[t], r / w[t]);
    for (int64_t k = kmax; k >= 0; --k) {
      const int64_t r2 = r - k * w[t];
      if (r2 > 0 && !test(reach[t], r2)) continue;
      x[t] += static_cast<int32_t>(k);
      rem[t] -= k;
      const bool ok = fill(x, reach, j - 1, r2, binsLeft);
      x[t] -= static_cast<int32_t>(k);
      rem[t] += k;
      if (ok) return true;
      if (timeout) return false;
    }
    return false;
  }

  bool solve(int64_t binsLeft) {
    size_t s = 0;
    while (s < m && rem[s] == 0) ++s;
    if (s == m) return binsLeft == 0;
    if (!prio.empty())   // the remaining type of the smallest priority opens the bin (ties: the smaller weight, ascending order)
      for (size_t j = s + 1; j < m; ++j)
        if (rem[j] > 0 && prio[j] < prio[s]) s = j;
    if (binsLeft <= 0 || late()) return false;
    --rem[s];
    const int64_t need = load - w[s];
    const size_t words = static_cast<size_t>(need >> 6) + 1;
    std::vector<std::vector<uint64_t>> reach(m + 1, std::vector<uint64_t>(words, 0));
    reach[0][0] = 1;
    for (size_t j = 0; j < m; ++j) {   // bounded copies: shift-or once per copy
      reach[j + 1] = reach[j];
      std::vector<uint64_t> cur = reach[j];
      for (int64_t c = 0; c < rem[j] && (c + 1) * w[j] <= need; ++c) {
        const int64_t sh = w[j];
        const size_t ws = static_cast<size_t>(sh >> 6), bs = static_cast<size_t>(sh & 63);
        std::vector<uint64_t> nx(words, 0);
        for (size_t q = words; q-- > ws;) {
          uint64_t v = cur[q - ws] << bs;
          if (bs && q - ws >= 1) v |= cur[q - ws - 1] >> (64 - bs);
          nx[q] = v;
        }
        cur.swap(nx);
        for (size_t q = 0; q < words; ++q) reach[j + 1][q] |= cur[q];
        ops += static_cast<long long>(2 * words);
      }
      ops += static_cast<long long>(words);
    }
    std::vector<int32_t> x(m, 0);
    x[s] = 1;
    bool ok = need == 0 ? (bins.push_back(x), solve(binsLeft - 1) || (bins.pop_back(), false))
                        : fill(x, reach, static_cast<long>(m) - 1, need, binsLeft);
    ++rem[s];
    return ok;
  }
};

}  // namespace

ExactCoverResult exactCover(const std::vector<int64_t> &w, const std::vector<int64_t> &cnt, int64_t load, int64_t bins, double timeLimit,
                            long long nodeLimit, const std::vector<double> *prio) {
  ExactCoverResult R;
  const double t0 = nowSec();
  const size_t m = w.size();
  std::vector<size_t> ord(m);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return w[a] < w[b]; });
  Search S;
  S.load = load;
  i128 tot = 0;
  for (size_t k = 0; k < m; ++k) {
    const size_t i = ord[k];
    if (cnt[i] <= 0) continue;
    if (w[i] <= 0 || w[i] > load) { R.status = "infeasible"; R.t = nowSec() - t0; return R; }
    S.w.push_back(w[i]);
    S.rem.push_back(cnt[i]);
    if (prio) S.prio.push_back((*prio)[i]);
    tot += static_cast<i128>(w[i]) * cnt[i];
  }
  std::vector<size_t> back;   // sorted position -> input index
  for (size_t k = 0; k < m; ++k) if (cnt[ord[k]] > 0) back.push_back(ord[k]);
  S.m = S.w.size();
  if (tot != static_cast<i128>(bins) * load || bins < 0) { R.status = "infeasible"; R.t = nowSec() - t0; return R; }
  S.deadline = timeLimit >= 0 ? t0 + timeLimit : 0;   // < 0 = no clock
  S.nodeLimit = nodeLimit;
  const bool ok = S.solve(bins);
  R.nodes = S.nodes;
  R.ops = S.ops + S.nodes;
  if (ok) {
    R.status = "found";
    for (const auto &b : S.bins) {
      std::vector<int32_t> a(m, 0);
      for (size_t k = 0; k < b.size(); ++k) a[back[k]] += b[k];
      R.bins.push_back(std::move(a));
    }
  } else {
    R.status = S.timeout ? "limit" : "infeasible";
  }
  R.t = nowSec() - t0;
  return R;
}

}  // namespace lbp::bp
