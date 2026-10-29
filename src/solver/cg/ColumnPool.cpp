// ColumnPool.cpp — see ColumnPool.h.
#include "lbp/ColumnPool.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "lbp/Lehmer.h"

namespace lbp::cg {
namespace {
uint64_t splitmix64(uint64_t x) {
  uint64_t z = x + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
}  // namespace

ColumnPool::ColumnPool(const Instance &in)
    : in_(in), key_(in.n()), blocks_(new std::unique_ptr<Column[]>[kBlocks]), kx_(new std::unique_ptr<std::atomic<uint8_t>[]>[kBlocks]) {
  for (size_t i = 0; i < in.n(); ++i) key_[i] = splitmix64(0xC01D5EEDULL + i);
}

ColumnPool::~ColumnPool() = default;

uint64_t ColumnPool::hashOf(const std::vector<int32_t> &a) const {
  uint64_t h = 0;
  for (size_t i = 0; i < a.size(); ++i) h += static_cast<uint64_t>(a[i]) * key_[i];
  return h;
}

int ColumnPool::findLocked(const std::vector<int32_t> &a, uint64_t h) const {
  auto it = byHash_.find(h);
  if (it == byHash_.end()) return -1;
  for (int k : it->second) {
    const Column &c = (*this)[static_cast<size_t>(k)];
    size_t q = 0;
    bool same = true;
    for (size_t i = 0; i < a.size() && same; ++i) {
      int32_t v = (q < c.entries.size() && c.entries[q].first == static_cast<int32_t>(i)) ? c.entries[q++].second : 0;
      same = v == a[i];
    }
    if (same && q == c.entries.size()) return k;
  }
  return -1;
}

int ColumnPool::find(const std::vector<int32_t> &a) const {
  const uint64_t h = hashOf(a);
  std::shared_lock<std::shared_mutex> lk(mu_);
  return findLocked(a, h);
}

std::pair<int, bool> ColumnPool::insert(const std::vector<int32_t> &a) {
  const uint64_t h = hashOf(a);
  {
    std::shared_lock<std::shared_mutex> lk(mu_);
    const int k = findLocked(a, h);
    if (k >= 0) return {k, false};
  }
  Column c;   // built outside the lock (Lehmer values)
  c.hash = h;
  lehmer::Pattern P;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] == 0) continue;
    c.entries.emplace_back(static_cast<int32_t>(i), a[i]);
    c.load += in_.w[i] * a[i];
    c.count += a[i];
    if (c.jmax < 0 || in_.w[i] > in_.w[static_cast<size_t>(c.jmax)]) c.jmax = static_cast<int32_t>(i);
    P.add(static_cast<double>(in_.w[i]), a[i]);
  }
  if (!c.entries.empty()) {
    const lehmer::Grid G;
    for (size_t g = 0; g < G.s.size() && g < c.K.size(); ++g) c.K[g] = lehmer::K(P, G.s[g]);
    c.rigidity = lehmer::rigidity(P, static_cast<double>(in_.c));
  }
  std::unique_lock<std::shared_mutex> lk(mu_);
  int k = findLocked(a, h);   // another thread may have inserted it meanwhile
  if (k >= 0) return {k, false};
  const size_t idx = size_.load(std::memory_order_relaxed);
  if ((idx >> kShift) >= kBlocks) {
    std::fprintf(stderr, "FATAL column pool full (%zu columns)\n", idx);
    std::abort();
  }
  if (!blocks_[idx >> kShift]) {
    blocks_[idx >> kShift].reset(new Column[kMask + 1]);
    kx_[idx >> kShift].reset(new std::atomic<uint8_t>[kMask + 1]);
    for (size_t q = 0; q <= kMask; ++q) kx_[idx >> kShift][q].store(0, std::memory_order_relaxed);
  }
  blocks_[idx >> kShift][idx & kMask] = std::move(c);
  byHash_[h].push_back(static_cast<int>(idx));
  size_.store(idx + 1, std::memory_order_release);
  return {static_cast<int>(idx), true};
}

std::vector<int32_t> ColumnPool::dense(size_t i) const {
  std::vector<int32_t> a(in_.n(), 0);
  for (const auto &e : (*this)[i].entries) a[static_cast<size_t>(e.first)] = e.second;
  return a;
}

double ColumnPool::value(size_t i, const std::vector<double> &pi) const {
  double v = 0;
  for (const auto &e : (*this)[i].entries) v += pi[static_cast<size_t>(e.first)] * e.second;
  return v;
}

}  // namespace lbp::cg
