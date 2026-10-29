// Fit.cpp — FFD, BFD, First Fit / FF-ñ over random orders, packing validation.
#include <algorithm>
#include <numeric>
#include <set>

#include "lbp/Heuristics.h"

namespace lbp::heur {
namespace {

__extension__ typedef __int128 i128;

std::vector<size_t> byWeightDesc(const Instance &in) {
  std::vector<size_t> o(in.n());
  std::iota(o.begin(), o.end(), size_t{0});
  std::stable_sort(o.begin(), o.end(), [&](size_t a, size_t b) { return in.w[a] > in.w[b]; });
  return o;
}

uint64_t splitmix(uint64_t &s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

}  // namespace

bool validPacking(const Instance &in, const Packing &P) {
  std::vector<int64_t> used(in.n(), 0);
  for (const auto &b : P.bins) {
    if (b.size() != in.n()) return false;
    i128 load = 0;
    for (size_t i = 0; i < in.n(); ++i) {
      if (b[i] < 0) return false;
      load += (i128) b[i] * in.w[i];
      used[i] += b[i];
    }
    if (load > in.c) return false;
  }
  for (size_t i = 0; i < in.n(); ++i)
    if (used[i] != in.d[i]) return false;
  return true;
}

Packing ffd(const Instance &in) {
  Packing P;
  std::vector<int64_t> res;   // residual capacity per bin
  for (size_t i : byWeightDesc(in)) {
    size_t start = 0;   // identical copies never fit into a bin they skipped
    for (int64_t k = 0; k < in.d[i]; ++k) {
      size_t b = start;
      while (b < res.size() && res[b] < in.w[i]) ++b;
      if (b == res.size()) { res.push_back(in.c); P.bins.emplace_back(in.n(), 0); }
      res[b] -= in.w[i];
      P.bins[b][i]++;
      start = b;
    }
  }
  return P;
}

Packing bfd(const Instance &in) {
  Packing P;
  std::multiset<std::pair<int64_t, size_t>> res;   // (residual, bin)
  for (size_t i : byWeightDesc(in)) {
    for (int64_t k = 0; k < in.d[i]; ++k) {
      auto it = res.lower_bound({in.w[i], 0});
      size_t b;
      int64_t r;
      if (it == res.end()) { b = P.bins.size(); P.bins.emplace_back(in.n(), 0); r = in.c; }
      else { b = it->second; r = it->first; res.erase(it); }
      P.bins[b][i]++;
      res.insert({r - in.w[i], b});
    }
  }
  return P;
}

FfStats firstFitRandom(const Instance &in, bool ntilde, int perms, uint64_t seed) {
  std::vector<size_t> items;
  for (size_t i = 0; i < in.n(); ++i) items.insert(items.end(), static_cast<size_t>(in.d[i]), i);
  const int64_t half = (in.c + 1) / 2;   // ceil(c/2)
  FfStats st;
  double sum = 0;
  uint64_t s = seed;
  std::vector<int64_t> res;
  for (int r = 0; r < perms; ++r) {
    for (size_t k = items.size(); k > 1; --k) std::swap(items[k - 1], items[splitmix(s) % k]);
    res.clear();
    if (ntilde)
      for (size_t i : items) if (in.w[i] >= half) res.push_back(in.c - in.w[i]);
    for (size_t i : items) {
      if (ntilde && in.w[i] >= half) continue;
      size_t b = 0;
      while (b < res.size() && res[b] < in.w[i]) ++b;
      if (b == res.size()) res.push_back(in.c);
      res[b] -= in.w[i];
    }
    int64_t nb = static_cast<int64_t>(res.size());
    sum += static_cast<double>(nb);
    st.best = r == 0 ? nb : std::min(st.best, nb);
  }
  st.mean = perms > 0 ? sum / perms : 0;
  return st;
}

}  // namespace lbp::heur
