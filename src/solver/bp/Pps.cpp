// Pps.cpp — see Pps.h.
#include "lbp/Pps.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>

#include "lbp/ExactCover.h"

namespace lbp::bp {
namespace {

__extension__ typedef __int128 i128;

double steadySec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline bool bitAt(const std::vector<uint64_t> &b, int64_t r) { return (b[static_cast<size_t>(r) >> 6] >> (r & 63)) & 1u; }

}  // namespace

Pps::Pps(const Instance &in, int64_t M1, const PpsOptions &o) : in_(in), M1_(M1), o_(o), rng_(0x9E3779B97F4A7C15ULL ^ (o.seed * 0x100000001B3ULL)) {
  const size_t n = in.n();
  copies_.resize(n);
  i128 W = 0;
  for (size_t i = 0; i < n; ++i) {
    for (int64_t k = 0; k < in.d[i]; ++k) {
      copies_[i].push_back(static_cast<int32_t>(w_.size()));
      w_.push_back(in.w[i]);
      type_.push_back(static_cast<int32_t>(i));
    }
    W += static_cast<i128>(in.w[i]) * in.d[i];
  }
  ok_ = M1 > 0 && W % M1 == 0;
  L_ = ok_ ? static_cast<int64_t>(W / M1) : 0;
}

int Pps::m() const {   // the non-full non-empty bins (empty bins are dropped by dropEmpty)
  int k = 0;
  for (const auto &b : bins_) k += b.load < M1_ && !b.items.empty();
  return k;
}

void Pps::dropEmpty() {
  const size_t before = bins_.size();
  bins_.erase(std::remove_if(bins_.begin(), bins_.end(), [](const Bin &b) { return b.items.empty(); }), bins_.end());
  if (bins_.size() != before) tabu_.clear();   // bin indices changed
}

bool Pps::addSeed(const std::vector<std::vector<int32_t>> &bins) {
  if (!ok_) return false;
  const size_t n = in_.n();
  std::vector<std::vector<int32_t>> B = bins;
  std::vector<int64_t> cov(n, 0);
  for (const auto &b : B) {
    if (b.size() != n) return false;
    int64_t l = 0;
    for (size_t i = 0; i < n; ++i) { if (b[i] < 0) return false; cov[i] += b[i]; l += static_cast<int64_t>(b[i]) * in_.w[i]; }
    if (l > M1_) return false;
  }
  for (size_t i = 0; i < n; ++i) {
    if (cov[i] < in_.d[i]) return false;
    for (size_t q = B.size(); q-- > 0 && cov[i] > in_.d[i];) {   // surplus copies out (from the last bins)
      const int32_t take = static_cast<int32_t>(std::min<int64_t>(B[q][i], cov[i] - in_.d[i]));
      B[q][i] -= take;
      cov[i] -= take;
    }
  }
  std::vector<Bin> S;
  std::vector<size_t> next(n, 0);
  for (const auto &b : B) {
    Bin x;
    for (size_t i = 0; i < n; ++i)
      for (int32_t k = 0; k < b[i]; ++k) { x.items.push_back(copies_[i][next[i]++]); x.load += in_.w[i]; }
    if (!x.items.empty()) S.push_back(std::move(x));
  }
  if (static_cast<int64_t>(S.size()) < L_ + 1) return false;
  int64_t slack = 0;
  for (const auto &x : S) slack += M1_ - x.load;
  if (slack != (static_cast<int64_t>(S.size()) - L_) * M1_) return false;   // Theorem 6 at σ = 0 (an exact cover of weight L M1)
  // identity of the packing: the sorted multiset of its bins' type signatures
  std::vector<uint64_t> hb;
  for (const auto &x : S) {
    std::vector<int32_t> t;
    for (int32_t it : x.items) t.push_back(type_[static_cast<size_t>(it)]);
    std::sort(t.begin(), t.end());
    uint64_t h = 1469598103934665603ULL;
    for (int32_t v : t) { h ^= static_cast<uint64_t>(v) + 0x9E3779B97F4A7C15ULL; h *= 1099511628211ULL; }
    hb.push_back(h);
  }
  std::sort(hb.begin(), hb.end());
  uint64_t H = 7;
  for (uint64_t h : hb) { H ^= h; H *= 1099511628211ULL; }
  if (std::find(seedHash_.begin(), seedHash_.end(), H) != seedHash_.end()) return false;
  seedHash_.push_back(H);
  seeds_.push_back(S);
  ++st_.seeds;
  int ms = 0;
  for (const auto &x : S) ms += x.load < M1_;
  st_.seed_m_min = std::min(st_.seed_m_min, ms);
  st_.seed_m_max = std::max(st_.seed_m_max, ms);
  if (bins_.empty() || (st_.moves == 0 && ms < m())) {   // the start: the seed with the fewest non-full bins
    setState(S);
    st_.m_start = m();
    st_.m_min = 1 << 30;
    st_.m_events.clear();
    noteM();
  }
  return true;
}

// tests: every item copy in exactly one bin, loads exact and <= M1, Σ slack = (non-empty bins - L) M1 (Theorem 6)
void Pps::validate(const char *where) {
  ++st_.validated;
  std::vector<int> seen(w_.size(), 0);
  bool ok = true;
  int64_t slack = 0, nonEmpty = 0;
  for (const auto &b : bins_) {
    int64_t l = 0;
    for (int32_t it : b.items) { if (it < 0 || static_cast<size_t>(it) >= w_.size()) { ok = false; continue; } ++seen[static_cast<size_t>(it)]; l += w_[static_cast<size_t>(it)]; }
    ok &= l == b.load && l <= M1_;
    if (!b.items.empty()) { ++nonEmpty; slack += M1_ - l; }
  }
  for (int v : seen) ok &= v == 1;
  ok &= slack == (nonEmpty - L_) * M1_;
  if (!ok) { ++st_.invalid; std::fprintf(stderr, "pps: invalid state after %s\n", where); }
}

void Pps::setPatterns(std::vector<std::vector<std::pair<int32_t, int32_t>>> pats) {
  pats_ = std::move(pats);
  patsOf_.assign(in_.n(), {});
  for (size_t q = 0; q < pats_.size(); ++q)
    for (const auto &e : pats_[q]) if (e.first >= 0 && static_cast<size_t>(e.first) < in_.n() && e.second > 0) patsOf_[static_cast<size_t>(e.first)].push_back(static_cast<int32_t>(q));
  st_.patterns = static_cast<long long>(pats_.size());
}

void Pps::setState(const std::vector<Bin> &b) {
  bins_ = b;
  mergeBlocked_ = false;
  shiftsNoMerge_ = 0;
  tabu_.clear();
}

void Pps::noteM() {
  const int k = m();
  if (k < st_.m_min) {
    st_.m_min = k;
    if (st_.m_events.size() < 200) st_.m_events.emplace_back(work_, k);
  }
  st_.m_end = k;
}

long Pps::luby(long x) const {   // the Luby sequence 1, 1, 2, 1, 1, 2, 4, 1, ... (x >= 0; MiniSat's form)
  long size = 1, seq = 0;
  while (size < x + 1) { ++seq; size = 2 * size + 1; }
  while (size - 1 != x) { size = (size - 1) >> 1; --seq; x = x % size; }
  return 1L << seq;
}

// a subset of U (item ids) whose weight is the largest reachable value in [lo, hi] (lo == hi: exactly that weight) and that contains
// mustItem (>= 0) — bitset subset-sum over the prefixes of a random order, reconstructed backwards with a random choice where both
// options are feasible; take[k] for U[k], got = its weight
bool Pps::subsetSum(const std::vector<int32_t> &U, int64_t lo, int64_t hi, int32_t mustItem, std::vector<char> &take, int64_t &got) {
  take.assign(U.size(), 0);
  std::vector<size_t> ord;
  size_t mustPos = U.size();
  for (size_t k = 0; k < U.size(); ++k) {
    if (U[k] == mustItem && mustPos == U.size()) { mustPos = k; continue; }
    ord.push_back(k);
  }
  int64_t base = 0;
  if (mustItem >= 0) {
    if (mustPos == U.size()) return false;
    base = w_[static_cast<size_t>(mustItem)];
    take[mustPos] = 1;
  }
  const int64_t tlo = std::max<int64_t>(0, lo - base), thi = hi - base;
  if (thi < 0 || tlo > thi) return false;
  std::shuffle(ord.begin(), ord.end(), rng_);
  const size_t words = static_cast<size_t>(thi >> 6) + 1, K = ord.size();
  if (reach_.size() < K + 1) reach_.resize(K + 1);
  for (size_t k = 0; k <= K; ++k) reach_[k].assign(words, 0);
  reach_[0][0] = 1;
  for (size_t k = 0; k < K; ++k) {
    const int64_t wv = w_[static_cast<size_t>(U[ord[k]])];
    const std::vector<uint64_t> &a = reach_[k];
    std::vector<uint64_t> &b = reach_[k + 1];
    b = a;
    if (wv <= thi) {
      const size_t ws = static_cast<size_t>(wv >> 6), bs = static_cast<size_t>(wv & 63);
      for (size_t q = words; q-- > ws;) {
        uint64_t v = a[q - ws] << bs;
        if (bs && q - ws >= 1) v |= a[q - ws - 1] >> (64 - bs);
        b[q] |= v;
      }
    }
    st_.word_ops += static_cast<long long>(2 * words);
    work_ += static_cast<double>(2 * words) * kWordSec;
  }
  int64_t t = -1;
  for (int64_t v = thi; v >= tlo; --v)
    if (bitAt(reach_[K], v)) { t = v; break; }
  work_ += static_cast<double>((thi - std::max<int64_t>(tlo, t)) / 64 + 1) * kWordSec;
  if (t < 0) return false;
  int64_t r = t;
  for (size_t k = K; k-- > 0;) {
    const int64_t wv = w_[static_cast<size_t>(U[ord[k]])];
    const bool skip = bitAt(reach_[k], r), tk = r >= wv && bitAt(reach_[k], r - wv);
    const bool doTake = tk && (!skip || (rng_() & 1u));
    if (doTake) { take[ord[k]] = 1; r -= wv; }
  }
  if (r != 0) { std::fprintf(stderr, "FATAL pps: subset-sum reconstruction\n"); std::abort(); }
  got = t + base;
  return true;
}

// merge (exact: a subset of b1 ∪ b2 of weight M1) over every pair of N; failing that, consolidate: the pair whose union has a subset of
// weight in (max(l1, l2), M1] with the rest <= M1, the largest such subset — Σ load^2 rises strictly (Falkenauer's fitness), so the
// consolidations end; their reconstruction is random
bool Pps::merge() {
  std::vector<int32_t> N;
  for (size_t b = 0; b < bins_.size(); ++b) if (bins_[b].load < M1_ && !bins_[b].items.empty()) N.push_back(static_cast<int32_t>(b));
  std::vector<std::pair<int32_t, int32_t>> pairs;
  for (size_t a = 0; a < N.size(); ++a)
    for (size_t b = a + 1; b < N.size(); ++b) pairs.emplace_back(N[a], N[b]);
  std::shuffle(pairs.begin(), pairs.end(), rng_);
  std::vector<char> take;
  for (int pass = 0; pass < 2; ++pass) {   // 0: exact merges; 1: consolidations
    for (const auto &pr : pairs) {
      ++st_.merge_tries;
      Bin &b1 = bins_[static_cast<size_t>(pr.first)], &b2 = bins_[static_cast<size_t>(pr.second)];
      const int64_t W12 = b1.load + b2.load;
      int64_t lo = pass == 0 ? M1_ : std::max({b1.load, b2.load, W12 - M1_}) + 1, hi = M1_;
      if (pass == 0 && W12 < M1_) continue;
      if (lo > hi) continue;
      std::vector<int32_t> U = b1.items;
      U.insert(U.end(), b2.items.begin(), b2.items.end());
      int64_t got = 0;
      if (!subsetSum(U, lo, hi, -1, take, got)) continue;
      Bin A, Bb;
      for (size_t k = 0; k < U.size(); ++k) {
        Bin &x = take[k] ? A : Bb;
        x.items.push_back(U[k]);
        x.load += w_[static_cast<size_t>(U[k])];
      }
      b1 = std::move(A);
      b2 = std::move(Bb);
      ++(pass == 0 ? st_.merges : st_.consolidations);
      if (o_.validate) validate(pass == 0 ? "merge" : "consolidate");
      ++st_.moves;
      work_ += kMoveSec;
      dropEmpty();
      noteM();
      if (m() == 0) finishFound(pass == 0 ? "merge" : "consolidate");
      return true;
    }
  }
  return false;
}

bool Pps::shift() {
  ++st_.moves;
  ++st_.shift_tries;
  work_ += kMoveSec;
  std::vector<int32_t> N, F;
  for (size_t b = 0; b < bins_.size(); ++b) if (!bins_[b].items.empty()) (bins_[b].load < M1_ ? N : F).push_back(static_cast<int32_t>(b));
  if (N.empty() || F.empty()) { ++st_.shift_fail; return false; }
  const int32_t b = N[rng_() % N.size()];
  int32_t f = -1;
  const int64_t key0 = static_cast<int64_t>(b) * static_cast<int64_t>(bins_.size());
  for (int tries = 0; tries < 8 && f < 0; ++tries) {
    const int32_t c = F[rng_() % F.size()];
    bool tb = false;
    for (const auto &t : tabu_) tb |= t.first == key0 + c && t.second > st_.moves;
    if (!tb) f = c;
  }
  if (f < 0) { ++st_.shift_fail; return false; }
  Bin &B = bins_[static_cast<size_t>(b)], &Fb = bins_[static_cast<size_t>(f)];
  std::vector<int32_t> U = B.items;
  U.insert(U.end(), Fb.items.begin(), Fb.items.end());
  std::vector<int32_t> cand = B.items;
  std::shuffle(cand.begin(), cand.end(), rng_);
  std::vector<char> take;
  for (int32_t x : cand) {
    int64_t got = 0;
    if (!subsetSum(U, M1_, M1_, x, take, got)) continue;
    Bin A, R2;
    for (size_t k = 0; k < U.size(); ++k) {
      Bin &y = take[k] ? A : R2;
      y.items.push_back(U[k]);
      y.load += w_[static_cast<size_t>(U[k])];
    }
    Fb = std::move(A);
    B = std::move(R2);
    ++st_.shifts;
    ++shiftsNoMerge_;
    mergeBlocked_ = false;
    tabu_.erase(std::remove_if(tabu_.begin(), tabu_.end(), [&](const std::pair<int64_t, long long> &t) { return t.second <= st_.moves; }), tabu_.end());
    tabu_.emplace_back(key0 + f, st_.moves + o_.tabu);
    if (o_.validate) validate("shift");
    return true;
  }
  ++st_.shift_fail;
  ++shiftsNoMerge_;
  return false;
}

bool Pps::recover(bool maximal) {
  ++st_.moves;
  work_ += kMoveSec;
  std::vector<int32_t> N, F;
  for (size_t b = 0; b < bins_.size(); ++b) {
    if (bins_[b].items.empty()) continue;
    (bins_[b].load < M1_ ? N : F).push_back(static_cast<int32_t>(b));
  }
  if (N.size() < 2) { ++st_.recover_skipped; return false; }
  // N': as much of N as fits (slack S <= M1, items <= items_max; maximal), or 2 .. 4 random bins of N
  std::shuffle(N.begin(), N.end(), rng_);
  const size_t want = maximal ? N.size() : 2 + static_cast<size_t>(rng_() % 3);
  std::vector<int32_t> B;
  int64_t S = 0;
  size_t items = 0;
  for (int32_t b : N) {
    if (B.size() >= want) break;
    const Bin &x = bins_[static_cast<size_t>(b)];
    if (S + (M1_ - x.load) > M1_ || static_cast<int>(items + x.items.size()) > o_.items_max) continue;
    B.push_back(b);
    S += M1_ - x.load;
    items += x.items.size();
  }
  if (B.size() < 2) { ++st_.recover_skipped; return false; }
  ++st_.recovers;
  const bool partial = S < M1_;
  if (partial) ++st_.recover_partial;
  const size_t nN = B.size();
  const int k = static_cast<int>(rng_() % static_cast<uint64_t>(o_.k_max + 1));
  const bool guided = !pats_.empty();   // E0 probe: every successful re-cover on AI-201/402/600 roots was pattern-guided
  if (guided) {   // the bins of the other items of random full patterns through random items of N'
    ++st_.recover_guided;
    std::vector<int32_t> binOf(w_.size(), -1);
    for (size_t b = 0; b < bins_.size(); ++b) for (int32_t it : bins_[b].items) binOf[static_cast<size_t>(it)] = static_cast<int32_t>(b);
    std::vector<char> inB(bins_.size(), 0);
    for (int32_t b : B) inB[static_cast<size_t>(b)] = 1;
    std::vector<int32_t> nItems;
    for (size_t q = 0; q < nN; ++q) for (int32_t it : bins_[static_cast<size_t>(B[q])].items) nItems.push_back(it);
    for (int tries = 0; tries < 4 * (k + 1) && static_cast<int>(B.size() - nN) < k; ++tries) {
      const int32_t x = nItems[rng_() % nItems.size()];
      const auto &cand = patsOf_[static_cast<size_t>(type_[static_cast<size_t>(x)])];
      if (cand.empty()) continue;
      const auto &pat = pats_[static_cast<size_t>(cand[rng_() % cand.size()])];
      std::vector<int32_t> add;
      size_t addItems = 0;
      for (const auto &e : pat) {   // a copy of each other type of the pattern, in a full bin not yet in B
        int32_t need = e.second - (e.first == type_[static_cast<size_t>(x)] ? 1 : 0);
        for (int32_t c : copies_[static_cast<size_t>(e.first)]) {
          if (need <= 0) break;
          const int32_t b = binOf[static_cast<size_t>(c)];
          if (b < 0 || inB[static_cast<size_t>(b)] || bins_[static_cast<size_t>(b)].load < M1_) { if (b >= 0 && inB[static_cast<size_t>(b)]) --need; continue; }
          if (std::find(add.begin(), add.end(), b) == add.end()) { add.push_back(b); addItems += bins_[static_cast<size_t>(b)].items.size(); }
          --need;
        }
      }
      if (add.empty() || static_cast<int>(items + addItems) > o_.items_max) continue;
      for (int32_t b : add) { B.push_back(b); inB[static_cast<size_t>(b)] = 1; }
      items += addItems;
    }
  } else {
    std::shuffle(F.begin(), F.end(), rng_);
    for (int32_t f : F) {
      if (static_cast<int>(B.size() - nN) >= k) break;
      const size_t sz = bins_[static_cast<size_t>(f)].items.size();
      if (static_cast<int>(items + sz) > o_.items_max) continue;
      B.push_back(f);
      items += sz;
    }
  }
  // the residual by type (+ the dummy item of weight S when S < M1)
  std::vector<int32_t> rt;   // residual types (instance indices; -1: the dummy alone)
  std::vector<int64_t> wv, cnt;
  std::vector<int32_t> slot(in_.n(), -1);
  i128 wsum = 0;
  for (int32_t b : B)
    for (int32_t it : bins_[static_cast<size_t>(b)].items) {
      const int32_t t = type_[static_cast<size_t>(it)];
      if (slot[static_cast<size_t>(t)] < 0) { slot[static_cast<size_t>(t)] = static_cast<int32_t>(rt.size()); rt.push_back(t); wv.push_back(in_.w[static_cast<size_t>(t)]); cnt.push_back(0); }
      ++cnt[static_cast<size_t>(slot[static_cast<size_t>(t)])];
      wsum += w_[static_cast<size_t>(it)];
    }
  ++st_.l106_checks;   // (and its partial form): the items of B weigh |B| M1 - S
  if (wsum + S != static_cast<i128>(B.size()) * M1_) { ++st_.l106_viol; return false; }
  int dummy = -1;   // the residual slot holding the dummy
  if (partial) {
    for (size_t j = 0; j < rt.size(); ++j) if (wv[j] == S) dummy = static_cast<int>(j);
    if (dummy < 0) { dummy = static_cast<int>(rt.size()); rt.push_back(-1); wv.push_back(S); cnt.push_back(0); }
    ++cnt[static_cast<size_t>(dummy)];
  }
  const int64_t nb = partial ? static_cast<int64_t>(B.size()) : static_cast<int64_t>(B.size()) - 1;
  st_.recover_items += static_cast<long long>(items);
  st_.recover_items_max = std::max<long long>(st_.recover_items_max, static_cast<long long>(items));
  // full completions per residual type: C = Π_t (1 + z^w_t + ... + z^{r_t w_t}) over loads <= M1 (mod 2^64, exact below 2^64
  // sub-multisets), C_{-t} by deconvolution, N_t = C(M1) - C_{-t}(M1)
  const size_t L1 = static_cast<size_t>(M1_) + 1, mt = rt.size();
  std::vector<uint64_t> C(L1, 0), Dv(L1, 0), tmp(L1, 0);
  C[0] = 1;
  for (size_t j = 0; j < mt; ++j) {
    tmp = C;
    for (int64_t q = 1; q <= cnt[j]; ++q) {
      const size_t sh = static_cast<size_t>(q * wv[j]);
      if (sh >= L1) break;
      for (size_t l = sh; l < L1; ++l) tmp[l] += C[l - sh];
    }
    C.swap(tmp);
  }
  std::vector<double> prio(mt, 0);
  bool zero = false;
  for (size_t j = 0; j < mt; ++j) {
    for (size_t l = 0; l < L1; ++l) {
      uint64_t v = C[l];
      for (int64_t q = 1; q <= cnt[j]; ++q) {
        const size_t sh = static_cast<size_t>(q * wv[j]);
        if (sh > l) break;
        v -= Dv[l - sh];
      }
      Dv[l] = v;
    }
    const uint64_t Nt = C[L1 - 1] - Dv[L1 - 1];
    prio[j] = static_cast<double>(Nt);
    zero |= Nt == 0;
  }
  {
    long long ops = 0;
    for (size_t j = 0; j < mt; ++j) ops += static_cast<long long>(L1) * (2 * cnt[j] + 2);
    st_.word_ops += ops;
    work_ += static_cast<double>(ops) * kWordSec;
  }
  auto bucket = [&]() { return std::min<size_t>(7, items == 0 ? 0 : (items - 1) / 10); };
  if (zero) {   // an item without a full completion inside the residual: no exact cover
    ++st_.recover_zero;
    ++st_.recover_infeasible;
    ++st_.recover_infeasible_by_size[bucket()];
    return false;
  }
  const ExactCoverResult X = exactCover(wv, cnt, M1_, nb, -1.0, o_.dfs_nodes, &prio);
  st_.dfs_nodes += X.nodes;
  st_.word_ops += X.ops;
  work_ += static_cast<double>(X.ops) * kWordSec;
  if (X.status == "found") {
    ++st_.recover_found;
    if (partial) ++st_.recover_partial_ok;
    if (guided) ++st_.recover_guided_ok;
    // the cover's bins replace B (S = M1: the last slot becomes empty; S < M1: the dummy's bin keeps the slack S); copies of each type
    // are handed out in order, one copy of the dummy's slot is the dummy
    std::vector<std::vector<int32_t>> pool(mt);
    for (int32_t b : B)
      for (int32_t it : bins_[static_cast<size_t>(b)].items) pool[static_cast<size_t>(slot[static_cast<size_t>(type_[static_cast<size_t>(it)])])].push_back(it);
    if (partial) pool[static_cast<size_t>(dummy)].push_back(-1);   // the dummy, handed out last of its slot
    std::vector<size_t> nx(mt, 0);
    bool dummySeen = false;
    for (size_t q = 0; q < B.size(); ++q) {
      Bin x;
      if (q < X.bins.size())
        for (size_t j = 0; j < mt; ++j)
          for (int32_t c = 0; c < X.bins[q][j]; ++c) {
            const int32_t it = pool[j][nx[j]++];
            if (it < 0) { dummySeen = true; continue; }
            x.items.push_back(it);
            x.load += w_[static_cast<size_t>(it)];
          }
      bins_[static_cast<size_t>(B[q])] = std::move(x);
    }
    if (partial && !dummySeen) {   // every copy of the dummy's slot is handed out (the cover's counts are exact)
      std::fprintf(stderr, "FATAL pps: partial re-cover lost its dummy\n");
      std::abort();
    }
    dropEmpty();
    if (o_.validate) validate(partial ? "partial" : "recover");
    noteM();
    if (m() == 0) finishFound(partial ? "partial" : "recover");
    return true;
  }
  if (X.status == "infeasible") {
    ++st_.recover_infeasible;
    ++st_.recover_infeasible_by_size[bucket()];
  } else {
    ++st_.recover_capped;
  }
  return false;
}

void Pps::restart() {
  ++st_.restarts;
  ++restartIdx_;
  movesAtRestart_ = st_.moves;
  // a random seed among the better half by m (at least one): restarts from seeds with the slack spread over most bins never helped
  std::vector<std::pair<int, size_t>> byM;
  for (size_t q = 0; q < seeds_.size(); ++q) {
    int mq = 0;
    for (const auto &x : seeds_[q]) mq += x.load < M1_;
    byM.emplace_back(mq, q);
  }
  std::stable_sort(byM.begin(), byM.end());
  const size_t half = std::max<size_t>(1, (byM.size() + 1) / 2);
  const size_t s = byM[static_cast<size_t>(rng_() % half)].second;
  setState(seeds_[s]);
  if (o_.validate) validate("restart");
  if (st_.m_events.size() < 200) st_.m_events.emplace_back(work_, -m());   // a restart: (work, -m of the seed)
  noteM();
}

void Pps::finishFound(const char *by) {
  const size_t n = in_.n();
  result_.clear();
  std::vector<int64_t> cov(n, 0);
  bool okp = true;
  for (const auto &b : bins_) {
    if (b.items.empty()) continue;
    int64_t l = 0;
    for (int32_t it : b.items) { l += w_[static_cast<size_t>(it)]; ++cov[static_cast<size_t>(type_[static_cast<size_t>(it)])]; }
    okp &= l == b.load && l == M1_;
    result_.push_back(b);
  }
  for (size_t i = 0; i < n; ++i) okp &= cov[i] == in_.d[i];
  okp &= static_cast<int64_t>(result_.size()) == L_;
  if (!okp) { std::fprintf(stderr, "FATAL pps: the reported perfect packing is invalid (%s)\n", by); std::abort(); }
  found_ = true;
  st_.found_by = by;
  st_.work_found = work_;
}

std::vector<std::vector<int32_t>> Pps::packing() const {
  std::vector<std::vector<int32_t>> out;
  for (const auto &b : result_) {
    std::vector<int32_t> a(in_.n(), 0);
    for (int32_t it : b.items) ++a[static_cast<size_t>(type_[static_cast<size_t>(it)])];
    out.push_back(std::move(a));
  }
  return out;
}

bool Pps::run(double workEnd, double deadline) {
  if (!ready() || found_) return found_;
  const double t0 = steadySec();
  if (bins_.empty()) restart();
  if (m() == 0) finishFound("seed");
  long long it = 0;
  while (!found_ && work_ < workEnd) {
    if (deadline > 0 && (++it & 15) == 0 && steadySec() > deadline) break;
    if (st_.moves - movesAtRestart_ >= o_.restart_unit * luby(restartIdx_)) { restart(); continue; }
    if (st_.moves >= nextRecover_ || shiftsNoMerge_ >= o_.shift_cap) {
      nextRecover_ = st_.moves + o_.recover_every;
      shiftsNoMerge_ = 0;
      // the whole of N's slack fits -> maximal; else alternately maximal and random 2.. 4
      int64_t sN = 0;
      for (const auto &b : bins_) if (!b.items.empty()) sN += M1_ - b.load;
      const bool maximal = sN <= M1_ || recoverMax_;
      recoverMax_ = !recoverMax_;
      if (recover(maximal)) { mergeBlocked_ = false; if (found_) break; }
      continue;
    }
    if (!mergeBlocked_) {
      if (merge()) { shiftsNoMerge_ = 0; continue; }
      mergeBlocked_ = true;
    }
    shift();
  }
  st_.t += steadySec() - t0;
  return found_;
}

}  // namespace lbp::bp
