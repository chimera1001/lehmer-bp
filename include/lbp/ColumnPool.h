// ColumnPool.h — global column pool.
// A column is a pattern (sparse count vector over the instance's item types)
// with its 64-bit hash, load, count, largest item type j(a), Lehmer grid values
// K_a(S) and rigidity R_omega(a). Insertion deduplicates (hash, then full comparison).
//
// Thread safety: columns are immutable once
// inserted and live in fixed blocks that never move, so operator[] / size() are
// lock-free; insert() and find() take an internal reader-writer lock. The per-RMP
// state of a column (LP index, age, reduced-cost mark) lives in the CG engine.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "lbp/Instance.h"

namespace lbp::cg {

struct Column {
  std::vector<std::pair<int32_t, int32_t>> entries;   // (type, count), types increasing
  uint64_t hash = 0;
  int64_t load = 0;
  int32_t count = 0;
  int32_t jmax = -1;                                  // type of the largest item
  std::array<double, 8> K{};                          // K_a(s) on the grid {0, .5, 1, 1.5, 2, 3, 4, 6}
  double rigidity = 0;                                // R_omega(a), omega uniform on [1, 2]
};

class ColumnPool {
 public:
  explicit ColumnPool(const Instance &);
  ~ColumnPool();
  ColumnPool(const ColumnPool &) = delete;
  ColumnPool &operator=(const ColumnPool &) = delete;
  // insert a dense count vector (n entries); returns (index, true if new)
  std::pair<int, bool> insert(const std::vector<int32_t> &dense);
  int find(const std::vector<int32_t> &dense) const;   // -1 if absent
  size_t size() const { return size_.load(std::memory_order_acquire); }
  const Column &operator[](size_t i) const { return blocks_[i >> kShift][i & kMask]; }
  std::vector<int32_t> dense(size_t i) const;
  double value(size_t i, const std::vector<double> &pi) const;   // pi·a over the item rows
  uint64_t hashOf(const std::vector<int32_t> &dense) const;
  const Instance &instance() const { return in_; }
  // (price_k_dive): the column entered the pool only as a k-best extra of a pricing call (beyond the kmax best); cleared when a
  // call offers it among its kmax best or anyone else inserts it
  void setKExtra(size_t i, bool v) { kx_[i >> kShift][i & kMask].store(v ? 1 : 0, std::memory_order_relaxed); }
  bool kExtra(size_t i) const { return kx_[i >> kShift][i & kMask].load(std::memory_order_relaxed) != 0; }

 private:
  static constexpr size_t kShift = 12, kMask = (size_t{1} << kShift) - 1, kBlocks = size_t{1} << 14;   // 6.7e7 columns
  int findLocked(const std::vector<int32_t> &a, uint64_t h) const;
  const Instance &in_;
  std::vector<uint64_t> key_;
  std::unique_ptr<std::unique_ptr<Column[]>[]> blocks_;
  std::unique_ptr<std::unique_ptr<std::atomic<uint8_t>[]>[]> kx_;
  std::atomic<size_t> size_{0};
  std::unordered_map<uint64_t, std::vector<int>> byHash_;
  mutable std::shared_mutex mu_;
};

}  // namespace lbp::cg
