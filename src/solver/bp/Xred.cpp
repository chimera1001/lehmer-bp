// Xred.cpp — see Xred.h.
#include "lbp/Xred.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <unordered_map>

#include "lbp/ExactCover.h"

namespace lbp::bp {
namespace {

double nowSec() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__extension__ typedef unsigned __int128 u128;
constexpr uint64_t kP[2] = {(1ULL << 61) - 1, 2305843009213693921ULL};   // two 61-bit primes
inline uint64_t addm(uint64_t a, uint64_t b, uint64_t p) { const uint64_t s = a + b; return s >= p ? s - p : s; }
inline uint64_t subm(uint64_t a, uint64_t b, uint64_t p) { return a >= b ? a - b : a + p - b; }
inline uint64_t mulm(uint64_t a, uint64_t b, uint64_t p) { return static_cast<uint64_t>(static_cast<u128>(a) * b % p); }

// multiply / divide a count array A[0..len) by (1 + z^w) mod p (in place)
void mulPoly(uint64_t *A, int64_t len, int64_t w, uint64_t p) {
  for (int64_t t = len - 1; t >= w; --t) A[t] = addm(A[t], A[t - w], p);
}
void divPoly(uint64_t *A, int64_t len, int64_t w, uint64_t p) {
  for (int64_t t = w; t < len; ++t) A[t] = subm(A[t], A[t - w], p);
}

typedef std::vector<std::pair<int64_t, int64_t>> WList;   // (weight, copies)

struct Cls {
  XItem it;
  int64_t m = 0;
};

struct Engine {
  int64_t C, L;
  XredOptions o;
  const std::function<bool(const XItem &, const XItem &)> *forbid;
  XredResult &R;
  double t0;
  bool stopped = false;
  std::vector<Cls> cls;
  std::map<std::pair<int64_t, std::vector<int32_t>>, size_t> clsIdx;
  std::vector<int64_t> cnt;                 // items per weight (0..C)
  std::set<int64_t, std::greater<int64_t>> ws;   // the distinct weights present, decreasing
  std::vector<uint64_t> N[2];               // subset-sum counts of R mod kP
  std::vector<uint64_t> inv[2];             // modular inverses 1..K (binomials of X3's (1 + z^w)^-m)
  std::vector<long double> Nf;              // xsearch: the same counts in floating point (MRV order only; empty: not kept)
  bool journal = false;                     // xsearch: record every removal / insertion (undo on backtracking)
  std::vector<std::pair<char, size_t>> jr;  // ('R' | 'I', class)

  Engine(int64_t c, int64_t l, const XredOptions &op, const std::function<bool(const XItem &, const XItem &)> *f, XredResult &r)
      : C(c), L(l), o(op), forbid(f), R(r), t0(nowSec()) {}

  bool capped() {
    if (stopped) return true;
    if (R.work >= o.work) { R.cap = "work"; stopped = true; }
    else if (o.time > 0 && nowSec() - t0 > o.time) { R.cap = "time"; stopped = true; }
    return stopped;
  }
  void line(const std::string &s) { if (o.log) R.lines.push_back(s); }

  // ---- the multiset
  void cntAdd(int64_t w, int64_t d) {
    const int64_t before = cnt[static_cast<size_t>(w)];
    cnt[static_cast<size_t>(w)] += d;
    if (before == 0 && d > 0) ws.insert(w);
    if (cnt[static_cast<size_t>(w)] == 0) ws.erase(w);
  }
  size_t addClass(const XItem &it, int64_t m) {
    auto key = std::make_pair(it.w, it.types);
    auto f = clsIdx.find(key);
    size_t k;
    if (f == clsIdx.end()) {
      k = cls.size();
      cls.push_back({it, 0});
      clsIdx.emplace(key, k);
    } else {
      k = f->second;
    }
    cls[k].m += m;
    cntAdd(it.w, m);
    return k;
  }
  void countsMul(int64_t w) {
    if (w > C) return;
    for (int q = 0; q < 2; ++q) mulPoly(N[q].data(), C + 1, w, kP[q]);
    if (!Nf.empty())
      for (int64_t t = C; t >= w; --t) Nf[static_cast<size_t>(t)] += Nf[static_cast<size_t>(t - w)];
    R.work += 2 * (C + 1 - w);
  }
  void countsDiv(int64_t w) {
    if (w > C) return;
    for (int q = 0; q < 2; ++q) divPoly(N[q].data(), C + 1, w, kP[q]);
    if (!Nf.empty())
      for (int64_t t = w; t <= C; ++t) Nf[static_cast<size_t>(t)] -= Nf[static_cast<size_t>(t - w)];
    R.work += 2 * (C + 1 - w);
  }
  void removeOne(size_t k) {
    --cls[k].m;
    cntAdd(cls[k].it.w, -1);
    countsDiv(cls[k].it.w);
    if (journal) jr.emplace_back('R', k);
  }
  size_t insertOne(const XItem &it) {
    const size_t k = addClass(it, 1);
    countsMul(it.w);
    if (journal) jr.emplace_back('I', k);
    return k;
  }
  // the floating counts recomputed from the residual (O(|R| C)): the incremental divisions drift by cancellation
  void refreshFloating() {
    if (Nf.empty()) return;
    std::fill(Nf.begin(), Nf.end(), 0.0L);
    Nf[0] = 1;
    for (const auto &c : cls)
      for (int64_t r = 0; r < c.m; ++r)
        for (int64_t t = C; t >= c.it.w; --t) Nf[static_cast<size_t>(t)] += Nf[static_cast<size_t>(t - c.it.w)];
  }
  // a's completion count (item subsets of R \ {a} of weight C - w) from a floating count array (clamped at zero unless raw)
  long double floatCount(const std::vector<long double> &A, int64_t w, bool raw) const {
    const int64_t s = C - w;
    if (s < 0) return 0;
    if (s == 0) return 1;
    long double c;
    if (w > s) c = A[static_cast<size_t>(s)];
    else {
      std::vector<long double> Bf(A.begin(), A.begin() + s + 1);
      for (int64_t t = w; t <= s; ++t) Bf[static_cast<size_t>(t)] -= Bf[static_cast<size_t>(t - w)];
      c = Bf[static_cast<size_t>(s)];
    }
    return raw ? c : std::max<long double>(0, c);
  }
  void undoTo(size_t mark) {   // reverse the journal down to mark (the counts are updated incrementally: O(C) per item)
    while (jr.size() > mark) {
      const auto e = jr.back();
      jr.pop_back();
      if (e.first == 'R') { ++cls[e.second].m; cntAdd(cls[e.second].it.w, 1); countsMul(cls[e.second].it.w); }
      else { --cls[e.second].m; cntAdd(cls[e.second].it.w, -1); countsDiv(cls[e.second].it.w); }
    }
  }

  // ---- the anchor's base: counts of R \ {a} \ F(a) on [0, s] (F: the items the node forbids next to a)
  struct Base {
    const uint64_t *b[2] = {nullptr, nullptr};
    std::vector<uint64_t> own[2];
    int64_t s = 0;
    WList U;                         // {a} ∪ F(a) by weight (for the exact DP)
    std::vector<int64_t> forbW;      // F(a) by weight (node mode; empty at the root)
    WList implicitU;                 // divisions left to the lattice (a small anchor: s / w_a <= 256) instead of an O(s) explicit division
  };
  int64_t forbAt(const Base &B, int64_t w) const { return B.forbW.empty() ? 0 : B.forbW[static_cast<size_t>(w)]; }
  void baseFor(size_t a, Base &B) {
    struct Tm { Engine &E; double t; ~Tm() { E.tBase += nowSec() - t; ++E.nBase; } } tm{*this, nowSec()};
    const int64_t wa = cls[a].it.w;
    B.s = C - wa;
    B.U.clear();
    B.U.emplace_back(wa, 1);
    B.forbW.clear();
    WList fl;
    if (forbid) {
      B.forbW.assign(static_cast<size_t>(C + 1), 0);
      for (size_t k = 0; k < cls.size(); ++k) {
        if (cls[k].m <= 0) continue;
        if (!(*forbid)(cls[a].it, cls[k].it)) continue;
        const int64_t m = cls[k].m - (k == a ? 1 : 0);   // a itself is removed once already
        if (m <= 0) continue;
        B.forbW[static_cast<size_t>(cls[k].it.w)] += m;
        fl.emplace_back(cls[k].it.w, m);
      }
      R.work += static_cast<long long>(cls.size());
      for (const auto &f : fl) B.U.push_back(f);
    }
    const int64_t s = B.s;
    B.implicitU.clear();
    if (s < 0) return;
    if (fl.empty() && wa <= s && s / wa <= 256) {   // the anchor's division joins the lattice of every query (few terms): no O(s) copy
      B.b[0] = N[0].data();
      B.b[1] = N[1].data();
      B.implicitU.emplace_back(wa, 1);
      return;
    }
    bool direct = wa > s;
    for (const auto &f : fl) direct &= f.first > s;
    for (int q = 0; q < 2; ++q) {
      if (direct) { B.b[q] = N[q].data(); continue; }
      B.own[q].assign(N[q].begin(), N[q].begin() + s + 1);
      if (wa <= s) divPoly(B.own[q].data(), s + 1, wa, kP[q]);
      for (const auto &f : fl)
        if (f.first <= s)
          for (int64_t r = 0; r < f.second; ++r) divPoly(B.own[q].data(), s + 1, f.first, kP[q]);
      B.b[q] = B.own[q].data();
    }
    if (!direct) {
      ++nBaseExplicit;
      long long ops = 2 * (s + 1);
      for (const auto &f : fl) if (f.first <= s) ops += 2 * (s + 1) * f.second;
      R.work += ops;
    }
  }

  // [z^s] base · Π_{(w,m) ∈ U} (1 + z^w)^-m mod both primes: the lattice sum Σ_k Π (-1)^k_u C(m_u + k_u - 1, k_u) base[s - Σ k_u w_u]
  void ensureInv(int64_t K) {
    for (int q = 0; q < 2; ++q) {
      auto &I = inv[q];
      if (static_cast<int64_t>(I.size()) > K) continue;
      const uint64_t p = kP[q];
      size_t from = I.size();
      if (from < 2) { I.assign(2, 1); from = 2; }
      I.resize(static_cast<size_t>(K) + 1);
      for (size_t i = from; i <= static_cast<size_t>(K); ++i) I[i] = subm(0, mulm(p / i, I[p % i], p), p);
    }
  }
  // unit: c = (1, 1) (every multiplicity so far 1): the multiplications are skipped (the common case: the terms are ±base[...])
  void lattice(const Base &B, const std::pair<int64_t, int64_t> *U, size_t nU, size_t j, int64_t rem, const uint64_t c[2], bool unit, bool neg, uint64_t acc[2]) {
    if (j == nU) {
      ++R.work;
      for (int q = 0; q < 2; ++q) {
        const uint64_t v = unit ? B.b[q][rem] : mulm(c[q], B.b[q][rem], kP[q]);
        acc[q] = neg ? subm(acc[q], v, kP[q]) : addm(acc[q], v, kP[q]);
      }
      return;
    }
    const int64_t w = U[j].first, m = U[j].second;
    uint64_t bin[2] = {1, 1};
    for (int64_t k = 0; k * w <= rem; ++k) {
      if (m == 1) { lattice(B, U, nU, j + 1, rem - k * w, c, unit, neg ^ (k & 1), acc); continue; }
      if (k > 0)
        for (int q = 0; q < 2; ++q) bin[q] = mulm(mulm(bin[q], static_cast<uint64_t>(m + k - 1) % kP[q], kP[q]), inv[q][static_cast<size_t>(k)], kP[q]);
      if (k == 0) { lattice(B, U, nU, j + 1, rem, c, unit, neg, acc); continue; }
      const uint64_t c2[2] = {unit ? bin[0] : mulm(c[0], bin[0], kP[0]), unit ? bin[1] : mulm(c[1], bin[1], kP[1])};
      lattice(B, U, nU, j + 1, rem - k * w, c2, false, neg ^ (k & 1), acc);
    }
  }
  // the implicit divisions done explicitly (once per base: when a query's lattice would exceed ~2 (s + 1) terms)
  void materialize(Base &B) {
    if (B.implicitU.empty()) return;
    for (int q = 0; q < 2; ++q) {
      B.own[q].assign(N[q].begin(), N[q].begin() + B.s + 1);
      for (const auto &u : B.implicitU)
        for (int64_t r = 0; r < u.second; ++r) divPoly(B.own[q].data(), B.s + 1, u.first, kP[q]);
      B.b[q] = B.own[q].data();
    }
    R.work += 2 * (B.s + 1);
    B.implicitU.clear();
  }
  // returns false (out = 0) when the lattice would exceed coefLimit terms: the caller treats the query as unknown and decides by the exact DP
  // (the counts are a filter only); skipped queries are not false zeros
  double coefLimit = 4096;
  long long coefSkipped = 0;
  bool coef(Base &B, const WList &U0, uint64_t out[2]) {
    double est = 1;
    for (const auto &u : U0) if (u.first <= B.s) est *= static_cast<double>(B.s / u.first + 1);
    if (!B.implicitU.empty()) {   // the lattice size with the implicit divisions: materialize the base when it is larger than one division
      double e2 = est;
      for (const auto &u : B.implicitU) e2 *= static_cast<double>(B.s / u.first + 1);
      if (e2 > 2.0 * static_cast<double>(B.s + 1)) materialize(B);
      else est = e2;
    }
    if (est > coefLimit) { out[0] = out[1] = 0; ++coefSkipped; return false; }
    // the query's divisions + the base's implicit ones (same weight: multiplicities add), larger weights first; a stack buffer (no allocation)
    std::pair<int64_t, int64_t> buf[16];
    std::vector<std::pair<int64_t, int64_t>> big;
    std::pair<int64_t, int64_t> *U = buf;
    size_t nU = 0;
    if (U0.size() + B.implicitU.size() > 16) { big.resize(U0.size() + B.implicitU.size()); U = big.data(); }
    auto add = [&](const std::pair<int64_t, int64_t> &u) {
      if (u.first > B.s || u.second <= 0) return;
      for (size_t i = 0; i < nU; ++i) if (U[i].first == u.first) { U[i].second += u.second; return; }
      U[nU++] = u;
    };
    for (const auto &u : U0) add(u);
    for (const auto &u : B.implicitU) add(u);
    std::sort(U, U + nU, [](const std::pair<int64_t, int64_t> &x, const std::pair<int64_t, int64_t> &y) { return x.first > y.first; });
    int64_t K = 0;
    for (size_t i = 0; i < nU; ++i) if (U[i].second > 1) K = std::max(K, B.s / U[i].first + 1);
    if (K > 0) ensureInv(K);
    out[0] = out[1] = 0;
    const uint64_t one[2] = {1, 1};
    lattice(B, U, nU, 0, B.s, one, true, false, out);
    return true;
  }

  // ---- exact bounded subset sum over R minus U (by weight): is s reachable? (find: one sub-multiset, by weight)
  WList avail(int64_t s, const WList &U) const {
    WList A;
    for (int64_t w : ws) {
      if (w > s) continue;
      int64_t a = cnt[static_cast<size_t>(w)];
      for (const auto &u : U) if (u.first == w) a -= u.second;
      if (a > 0) A.emplace_back(w, a);
    }
    return A;
  }
  static void shiftOr(std::vector<uint64_t> &b, int64_t sh) {
    const size_t words = b.size(), ws_ = static_cast<size_t>(sh >> 6), bs = static_cast<size_t>(sh & 63);
    for (size_t q = words; q-- > ws_;) {
      uint64_t v = b[q - ws_] << bs;
      if (bs && q - ws_ >= 1) v |= b[q - ws_ - 1] >> (64 - bs);
      b[q] |= v;
    }
  }
  bool exactHas(int64_t s, const WList &U, WList *find = nullptr) {
    struct Tm { Engine &E; double t; ~Tm() { E.tExact += nowSec() - t; ++E.nExact; } } tm{*this, nowSec()};
    ++R.exact_dps;
    if (s < 0) return false;
    if (s == 0) return true;
    const size_t words = static_cast<size_t>(s >> 6) + 1;
    std::vector<uint64_t> b(words, 0);
    b[0] = 1;
    const uint64_t topMask = (s & 63) == 63 ? ~0ULL : ((1ULL << ((s & 63) + 1)) - 1);
    std::vector<std::pair<int64_t, int64_t>> chunks;   // (weight, copies)
    for (const auto &a : avail(s, U))
      for (int64_t k = 1, left = a.second; left > 0; k *= 2) {
        const int64_t t = std::min(k, left);
        chunks.emplace_back(a.first, t);
        left -= t;
      }
    if (!find) {
      for (const auto &ch : chunks) {
        const int64_t sh = ch.first * ch.second;
        if (sh > s) continue;
        shiftOr(b, sh);
        b[words - 1] &= topMask;
        R.work += static_cast<long long>(words);
        if ((b[static_cast<size_t>(s >> 6)] >> (s & 63)) & 1) return true;
      }
      return (b[static_cast<size_t>(s >> 6)] >> (s & 63)) & 1;
    }
    // find: the forward pass stops at the first chunk after which s is reachable (later chunks are not needed); one checkpoint per 32
    // chunks; the backtracking recomputes a segment's snapshots from its checkpoint (memory traffic ~1/32 of a snapshot per chunk)
    constexpr size_t kSeg = 32;
    std::vector<std::vector<uint64_t>> ckpt;   // ckpt[g] = the reach before chunk g * kSeg
    size_t last = chunks.size();
    for (size_t j = 0; j < chunks.size(); ++j) {
      if (j % kSeg == 0) ckpt.push_back(b);
      const int64_t sh = chunks[j].first * chunks[j].second;
      if (sh <= s) {
        shiftOr(b, sh);
        b[words - 1] &= topMask;
        R.work += static_cast<long long>(words);
      }
      if ((b[static_cast<size_t>(s >> 6)] >> (s & 63)) & 1) { last = j; break; }
    }
    if (last == chunks.size()) return false;
    find->clear();
    int64_t r = s;
    std::vector<std::vector<uint64_t>> seg;
    for (long g = static_cast<long>(last / kSeg); g >= 0 && r > 0; --g) {
      const size_t c0 = static_cast<size_t>(g) * kSeg, c1 = std::min(last + 1, c0 + kSeg);
      seg.assign(c1 - c0, std::vector<uint64_t>());
      std::vector<uint64_t> cur = ckpt[static_cast<size_t>(g)];
      for (size_t j = c0; j < c1; ++j) {   // seg[j - c0] = the reach before chunk j
        seg[j - c0] = cur;
        const int64_t sh = chunks[j].first * chunks[j].second;
        if (sh <= s) { shiftOr(cur, sh); cur[words - 1] &= topMask; }
        R.work += static_cast<long long>(words);
      }
      for (size_t j = c1; j-- > c0 && r > 0;) {
        const auto &pr = seg[j - c0];
        if ((pr[static_cast<size_t>(r >> 6)] >> (r & 63)) & 1) continue;   // reachable without this chunk
        r -= chunks[j].first * chunks[j].second;
        find->emplace_back(chunks[j].first, chunks[j].second);
      }
    }
    std::map<int64_t, int64_t> agg;
    for (const auto &f : *find) agg[f.first] += f.second;
    find->assign(agg.rbegin(), agg.rend());
    return true;
  }

  // ---- choosing items
  // the first class of weight w with an item left (excluding `skip` copies of class `ex`), allowed next to anchor a (node mode)
  int pick(int64_t w, int ex, int64_t skip, int anchor = -1) const {
    for (size_t k = 0; k < cls.size(); ++k) {
      if (cls[k].it.w != w) continue;
      const int64_t m = cls[k].m - (static_cast<int>(k) == ex ? skip : 0);
      if (m <= 0) continue;
      if (anchor >= 0 && forbid && (*forbid)(cls[static_cast<size_t>(anchor)].it, cls[k].it)) continue;
      return static_cast<int>(k);
    }
    return -1;
  }
  // anchors in decreasing weight: root mode one class per weight, node mode every class
  std::vector<size_t> anchors() const {
    std::vector<size_t> A;
    for (size_t k = 0; k < cls.size(); ++k) if (cls[k].m > 0) A.push_back(k);
    std::stable_sort(A.begin(), A.end(), [&](size_t a, size_t b) { return cls[a].it.w > cls[b].it.w; });
    if (!forbid) {
      std::vector<size_t> B;
      for (size_t k : A) if (B.empty() || cls[B.back()].it.w != cls[k].it.w) B.push_back(k);
      return B;
    }
    return A;
  }
  static std::string wl(const WList &U) {
    std::string s;
    for (const auto &u : U) s += (s.empty() ? "" : ",") + std::to_string(u.first) + (u.second > 1 ? "x" + std::to_string(u.second) : "");
    return s;
  }
  // fix a bin of classes (one item each, in order); log
  void fixBin(const std::vector<size_t> &ks, const std::string &rule, const std::string &why) {
    std::vector<XItem> bin;
    std::string items;
    for (size_t k : ks) {
      bin.push_back(cls[k].it);
      items += (items.empty() ? "" : " ") + xitemStr(cls[k].it);
      removeOne(k);
    }
    R.fixed.push_back(std::move(bin));
    line(rule + " bin " + items + (why.empty() ? "" : " ; " + why));
  }

  // ---- the rules
  bool zero(const uint64_t q[2]) const { return q[0] == 0 && q[1] == 0; }

  // X0 over every anchor; true: a dead item (verdict nopacking)
  bool x0pass() {
    for (size_t a : anchors()) {
      if (capped()) return false;
      if (cls[a].m <= 0) continue;
      Base B;
      baseFor(a, B);
      if (B.s <= 0) continue;
      uint64_t q[2];
      coef(B, {}, q);
      if (!zero(q)) continue;
      if (!exactHas(B.s, B.U)) {
        ++R.x0;
        line("X0 a " + xitemStr(cls[a].it) + " ; s " + std::to_string(B.s) + " none in R-{a}" + (B.U.size() > 1 ? "-F" : ""));
        R.verdict = "nopacking";
        return true;
      }
      ++R.false_zeros;
    }
    return false;
  }

  bool x1pass() {
    bool ch = false;
    for (bool again = true; again;) {
      again = false;
      for (int64_t w : std::vector<int64_t>(ws.begin(), ws.end())) {
        if (capped()) return ch;
        if (cnt[static_cast<size_t>(w)] <= 0) continue;
        if (w == C) {
          while (cnt[static_cast<size_t>(w)] > 0) { fixBin({static_cast<size_t>(pick(w, -1, 0))}, "X1", ""); ++R.x1; ch = true; }
          continue;
        }
        const int64_t wx = C - w;
        if (wx <= 0 || wx > C) continue;
        while (cnt[static_cast<size_t>(w)] > 0 && cnt[static_cast<size_t>(wx)] > (wx == w ? 1 : 0)) {
          const int a = pick(w, -1, 0);
          const int x = pick(wx, a, 1);
          fixBin({static_cast<size_t>(a), static_cast<size_t>(x)}, "X1", "");
          ++R.x1;
          ch = again = true;
        }
      }
    }
    return ch;
  }

  // availability of the multiset {w: k} together (weights may repeat)
  // are the items {w1, w2, ...} (weights, repeats = copies) all in R? (no allocation: the hot path of the X2 / blocker scans)
  bool have(std::initializer_list<int64_t> wl) const {
    for (auto i = wl.begin(); i != wl.end(); ++i) {
      if (*i <= 0 || *i > C) return false;
      int64_t k = 0;
      for (auto j = wl.begin(); j != wl.end(); ++j) k += *j == *i;
      if (cnt[static_cast<size_t>(*i)] < k) return false;
    }
    return true;
  }
  bool availAll(const WList &need) const {
    std::map<int64_t, int64_t> m;
    for (const auto &u : need) m[u.first] += u.second;
    for (const auto &kv : m) if (kv.first > C || cnt[static_cast<size_t>(kv.first)] < kv.second) return false;
    return true;
  }
  // one completion of anchor a (weights), cached per anchor weight while its items are all still in R (root mode: no forbidden items);
  // a candidate filter only (X2 |Q| = 3, X3): every cached completion is re-validated by availability before use
  std::map<int64_t, WList> c1cache;
  bool completionOf(size_t a, const Base &B, WList &C1) {
    const int64_t wa = cls[a].it.w;
    if (!forbid) {
      auto f = c1cache.find(wa);
      if (f != c1cache.end()) {
        WList need = f->second;
        need.emplace_back(wa, 1);
        if (availAll(need)) { C1 = f->second; return true; }
      }
    }
    if (!exactHas(B.s, merged(B.U), &C1)) return false;
    if (!forbid) c1cache[wa] = C1;
    return true;
  }
  static WList merged(WList U) {
    std::map<int64_t, int64_t> m;
    for (const auto &u : U) m[u.first] += u.second;
    return WList(m.rbegin(), m.rend());
  }

  // X2 (|Q| = 2, then 3): the first confirmed rule is applied, then the sweep restarts from the largest anchor
  bool x2once(int qsize) {
    const std::vector<int64_t> W(ws.begin(), ws.end());   // unchanged during the scan (a fix returns)
    for (size_t a : anchors()) {
      if (capped()) return false;
      const int64_t wa = cls[a].it.w, s = C - wa;
      if (s <= 0) continue;
      Base B;
      baseFor(a, B);
      if (qsize == 2) {
        for (int64_t wx : W) {
          if (2 * wx < s) break;
          if (wx >= s) continue;
          const int64_t wy = s - wx;
          ++R.work;
          if (!have({wa, wx, wy})) continue;
          uint64_t q[2];
          const bool known = coef(B, merged({{wx, 1}, {wy, 1}}), q);
          if (known && !zero(q)) continue;
          const WList U = merged({{wa, 1}, {wx, 1}, {wy, 1}});
          if (exactHas(s, U)) { if (known) ++R.false_zeros; continue; }
          const int x = pick(wx, static_cast<int>(a), 1);
          std::vector<size_t> ks = {a};
          int y = -1;   // avoiding the copies a and x take
          for (size_t k = 0; k < cls.size() && y < 0; ++k) {
            if (cls[k].it.w != wy) continue;
            const int64_t m = cls[k].m - (k == a ? 1 : 0) - (static_cast<int>(k) == x ? 1 : 0);
            if (m > 0) y = static_cast<int>(k);
          }
          ks.push_back(static_cast<size_t>(x));
          ks.push_back(static_cast<size_t>(y));
          ++R.x2;
          fixBin(ks, "X2", "s " + std::to_string(s) + " none in R-{" + wl(U) + "}");
          return true;
        }
      } else {
        // |Q| = 3: every completion of a holds two items of Q, so one completion C1 does: the candidates are a pair of C1's items and the
        // third weight s - w_u - w_v (O(|C1|^2) instead of every pair of weights)
        WList C1;
        if (!completionOf(a, B, C1)) continue;   // a dead item (X0's case)
        std::vector<int64_t> c1;
        for (const auto &u : C1) for (int64_t r = 0; r < u.second; ++r) c1.push_back(u.first);
        std::set<std::array<int64_t, 3>> cand;
        for (size_t i1 = 0; i1 < c1.size(); ++i1)
          for (size_t i2 = i1 + 1; i2 < c1.size(); ++i2) {
            const int64_t w3 = s - c1[i1] - c1[i2];
            if (w3 <= 0) continue;
            std::array<int64_t, 3> q = {c1[i1], c1[i2], w3};
            std::sort(q.begin(), q.end(), std::greater<int64_t>());
            cand.insert(q);
          }
        for (auto it = cand.rbegin(); it != cand.rend(); ++it) {   // larger weights first
          const int64_t wx = (*it)[0], wy = (*it)[1], wz = (*it)[2];
          {
            ++R.work;
            if (wz > C || cnt[static_cast<size_t>(wz)] == 0) continue;
            if (!have({wa, wx, wy, wz})) continue;
            if (capped()) return false;
            const int64_t pr[3][2] = {{wx, wy}, {wx, wz}, {wy, wz}};
            bool all = true, known = true;
            for (int p = 0; p < 3 && all; ++p) {
              uint64_t q[2];
              const bool k = coef(B, merged({{pr[p][0], 1}, {pr[p][1], 1}}), q);
              known &= k;
              all = !k || zero(q);
            }
            if (!all) continue;
            bool exact = true;
            for (int p = 0; p < 3 && exact; ++p) exact = !exactHas(s, merged({{wa, 1}, {pr[p][0], 1}, {pr[p][1], 1}}));
            if (!exact) { if (known) ++R.false_zeros; continue; }
            // the items: a, then x, y, z avoiding the copies already taken
            std::vector<size_t> ks = {a};
            for (int64_t w : {wx, wy, wz}) {
              for (size_t k = 0; k < cls.size(); ++k) {
                if (cls[k].it.w != w) continue;
                int64_t m = cls[k].m;
                for (size_t t : ks) m -= t == k ? 1 : 0;
                if (m > 0) { ks.push_back(k); break; }
              }
            }
            ++R.x2q3;
            fixBin(ks, "X2", "s " + std::to_string(s) + " none in R-{" + wl(merged({{wa, 1}, {wx, 1}, {wy, 1}})) + "}, R-{" +
                                 wl(merged({{wa, 1}, {wx, 1}, {wz, 1}})) + "}, R-{" + wl(merged({{wa, 1}, {wy, 1}, {wz, 1}})) + "}");
            return true;
          }
        }
      }
    }
    return false;
  }
  bool x2pass() {
    bool ch = false;
    while (!capped()) {
      if (x2once(2)) { ch = true; continue; }
      const double t3 = nowSec();
      const bool f3 = o.qmax >= 3 && x2once(3);
      tQ3 += nowSec() - t3;
      if (f3) { ch = true; continue; }
      break;
    }
    return ch;
  }

  // X3: merge a with one item of weight w_x when a has a completion but none avoiding every item of weight w_x
  bool x3once() {
    for (size_t a : anchors()) {
      if (capped()) return false;
      const int64_t wa = cls[a].it.w, s = C - wa;
      if (s <= 0) continue;
      Base B;
      baseFor(a, B);
      uint64_t q0[2];
      coef(B, {}, q0);
      if (zero(q0)) {   // X0 candidate: settled exactly here as well
        if (!exactHas(s, B.U)) {
          ++R.x0;
          line("X0 a " + xitemStr(cls[a].it) + " ; s " + std::to_string(s) + " none in R-{a}" + (B.U.size() > 1 ? "-F" : ""));
          R.verdict = "nopacking";
          return true;
        }
        ++R.false_zeros;
        continue;
      }
      // partners: root mode every weight w_x (items of equal weight are interchangeable); node mode every allowed class (equal weights
      // with other types are not: the test removes the class's items only, so a's bin holds an item of that class in every packing)
      // a forced partner lies in every completion, so in one completion C1: only C1's weights are candidates
      WList C1;
      if (!completionOf(a, B, C1)) continue;   // (q0 != 0: a completion exists)
      std::set<int64_t> c1w;
      for (const auto &u : C1) c1w.insert(u.first);
      std::vector<std::pair<int64_t, int>> partners;   // (w_x, class or -1)
      if (!forbid) {
        for (int64_t wx : ws) if (wx <= s && c1w.count(wx)) partners.emplace_back(wx, -1);
      } else {
        for (size_t k = 0; k < cls.size(); ++k)
          if (cls[k].m - (k == a ? 1 : 0) > 0 && cls[k].it.w <= s && c1w.count(cls[k].it.w) && !(*forbid)(cls[a].it, cls[k].it))
            partners.emplace_back(cls[k].it.w, static_cast<int>(k));
        std::stable_sort(partners.begin(), partners.end(), [](const std::pair<int64_t, int> &p, const std::pair<int64_t, int> &q) { return p.first > q.first; });
      }
      for (const auto &pt : partners) {
        const int64_t wx = pt.first;
        const int64_t al = pt.second < 0 ? cnt[static_cast<size_t>(wx)] - forbAt(B, wx) - (wx == wa ? 1 : 0)   // allowed items of weight w_x in R \ {a}
                                         : cls[static_cast<size_t>(pt.second)].m - (static_cast<size_t>(pt.second) == a ? 1 : 0);
        if (al <= 0) continue;
        uint64_t q[2];
        const bool known = coef(B, {{wx, al}}, q);
        if (known && !zero(q)) continue;
        WList U = B.U;
        U.emplace_back(wx, al);
        if (exactHas(s, merged(U))) { if (known) ++R.false_zeros; continue; }
        const int x = pt.second >= 0 ? pt.second : pick(wx, static_cast<int>(a), 1, static_cast<int>(a));
        if (x < 0) continue;   // cannot happen (al > 0)
        ++R.x3;
        const std::string why = "s " + std::to_string(s) + " none in R-{a}" + (B.U.size() > 1 ? "-F" : "") + "-all(" + std::to_string(wx) + ")";
        if (wa + wx == C) {
          fixBin({a, static_cast<size_t>(x)}, "X3", why);
        } else {
          XItem m;
          m.w = wa + wx;
          m.types = cls[a].it.types;
          m.types.insert(m.types.end(), cls[static_cast<size_t>(x)].it.types.begin(), cls[static_cast<size_t>(x)].it.types.end());
          std::sort(m.types.begin(), m.types.end());
          line("X3 merge " + xitemStr(cls[a].it) + " " + xitemStr(cls[static_cast<size_t>(x)].it) + " ; " + why);
          removeOne(a);
          removeOne(static_cast<size_t>(x));
          insertOne(m);
        }
        return true;
      }
    }
    return false;
  }
  bool x3pass() {
    bool ch = false;
    while (!capped() && R.verdict != "nopacking" && x3once()) ch = true;
    return ch;
  }

  // X4: a lies in exactly one full multiset {a} ∪ S (candidate: count = 1 mod both primes; exact: the multiset test)
  bool x4once() {
    for (size_t a : anchors()) {
      if (capped()) return false;
      const int64_t wa = cls[a].it.w, s = C - wa;
      if (s <= 0) continue;
      Base B;
      baseFor(a, B);
      uint64_t q[2];
      coef(B, {}, q);
      if (!(q[0] == 1 && q[1] == 1)) continue;
      WList S;
      if (!exactHas(s, merged(B.U), &S)) { ++R.false_ones; continue; }
      bool unique = true;
      for (const auto &u : S) {
        if (!unique) break;
        // allowed copies of weight u in R \ {a}: leave k_u - 1 of them
        const int64_t al = cnt[static_cast<size_t>(u.first)] - forbAt(B, u.first) - (u.first == wa ? 1 : 0);
        WList U = B.U;
        U.emplace_back(u.first, al - (u.second - 1));
        unique = !exactHas(s, merged(U));
      }
      if (!unique) { ++R.false_ones; continue; }
      if (forbid) {   // node mode: every weight of S must have its allowed items in one class (else the class in a's bin is not determined)
        bool single = true;
        for (const auto &u : S) {
          int c1 = -1;
          for (size_t k = 0; k < cls.size() && single; ++k) {
            if (cls[k].it.w != u.first || cls[k].m - (k == a ? 1 : 0) <= 0 || (*forbid)(cls[a].it, cls[k].it)) continue;
            if (c1 < 0) c1 = static_cast<int>(k);
            else single = false;
          }
        }
        if (!single) continue;
      }
      std::vector<size_t> ks = {a};
      for (const auto &u : S)
        for (int64_t r = 0; r < u.second; ++r) {
          int got = -1;
          for (size_t k = 0; k < cls.size() && got < 0; ++k) {
            if (cls[k].it.w != u.first) continue;
            if (forbid && (*forbid)(cls[a].it, cls[k].it)) continue;
            int64_t m = cls[k].m;
            for (size_t t : ks) m -= t == k ? 1 : 0;
            if (m > 0) got = static_cast<int>(k);
          }
          if (got < 0) { std::fprintf(stderr, "FATAL xred X4: no item of weight %lld left\n", (long long) u.first); std::abort(); }
          ks.push_back(static_cast<size_t>(got));
        }
      ++R.x4;
      fixBin(ks, "X4", "s " + std::to_string(s) + " unique S {" + wl(S) + "}");
      return true;
    }
    return false;
  }
  bool x4pass() {
    bool ch = false;
    while (!capped() && x4once()) ch = true;
    return ch;
  }

  void run(const std::vector<XItem> &items) {
    if (init(items)) fixpoint();
  }
  bool init(const std::vector<XItem> &items, bool floating = false) {
    cnt.assign(static_cast<size_t>(C + 1), 0);
    __extension__ typedef __int128 i128x;
    i128x W = 0;
    for (const auto &it : items) {
      if (it.w <= 0 || it.w > C) { R.cap = "bad"; return false; }
      W += it.w;
    }
    if (W != static_cast<i128x>(L) * C) { R.cap = "bad"; return false; }
    std::map<std::pair<int64_t, std::vector<int32_t>>, int64_t> agg;
    for (const auto &it : items) ++agg[{it.w, it.types}];
    for (auto it = agg.rbegin(); it != agg.rend(); ++it) {
      XItem x;
      x.w = it->first.first;
      x.types = it->first.second;
      addClass(x, it->second);
    }
    for (int q = 0; q < 2; ++q) { N[q].assign(static_cast<size_t>(C + 1), 0); N[q][0] = 1; }
    if (floating) { Nf.assign(static_cast<size_t>(C + 1), 0.0L); Nf[0] = 1; }
    for (const auto &c : cls)
      for (int64_t r = 0; r < c.m; ++r) countsMul(c.it.w);
    return true;
  }
  // X0 -> X1 -> X2 -> X3 -> X4 until no change (or a cap); R.verdict = nopacking on a dead item
  double tp[5] = {0, 0, 0, 0, 0};   // time per rule pass (diagnostics: LBP_XRED_PROF)
  double tBase = 0, tExact = 0, tQ3 = 0;
  long long nBase = 0, nExact = 0, nBaseExplicit = 0;
  void fixpoint() {
    double t;
    while (!capped()) {
      if (ws.empty()) break;
      t = nowSec();
      const bool dead = x0pass();
      tp[0] += nowSec() - t;
      if (dead) return;
      bool ch = false;
      if (o.exchange && !forbid) {
        t = nowSec();
        ch |= x1pass();
        tp[1] += nowSec() - t;
        t = nowSec();
        ch |= x2pass();
        tp[2] += nowSec() - t;
      }
      if (o.forcing) {
        t = nowSec();
        ch |= x3pass();
        tp[3] += nowSec() - t;
        if (R.verdict == "nopacking") return;
        t = nowSec();
        ch |= x4pass();
        tp[4] += nowSec() - t;
      }
      if (!ch) break;
    }
  }
};

}  // namespace

std::string xitemStr(const XItem &a) {
  std::string s = std::to_string(a.w) + ":";
  for (size_t k = 0; k < a.types.size(); ++k) s += (k ? "." : "") + std::to_string(a.types[k]);
  return s;
}

XredResult xredRun(const std::vector<XItem> &items, int64_t C, int64_t L, const XredOptions &opt,
                   const std::function<bool(const XItem &, const XItem &)> *forbid) {
  XredResult R;
  const double t0 = nowSec();
  if (C <= 0 || C > (int64_t{1} << 27)) {   // the count arrays: 2 x (C + 1) words (+ the inverses)
    R.cap = "size";
    R.residual = items;
    R.t = nowSec() - t0;
    return R;
  }
  Engine E(C, L, opt, forbid, R);
  E.run(items);
  if (R.cap == "bad") { R.residual = items; R.t = nowSec() - t0; return R; }
  for (const auto &c : E.cls)
    for (int64_t r = 0; r < c.m; ++r) R.residual.push_back(c.it);
  std::stable_sort(R.residual.begin(), R.residual.end(), [](const XItem &a, const XItem &b) { return a.w > b.w; });
  if (R.verdict != "nopacking" && R.residual.empty()) R.verdict = "packing";
  R.t = nowSec() - t0;
  return R;
}

XredDecision xredDecide(const std::vector<XItem> &residual, int64_t C, int64_t L, double timeLimit, long long nodeLimit) {
  XredDecision D;
  const double t0 = nowSec();
  std::map<int64_t, std::vector<const XItem *>, std::greater<int64_t>> byW;
  for (const auto &it : residual) byW[it.w].push_back(&it);
  std::vector<int64_t> w, c;
  for (const auto &kv : byW) { w.push_back(kv.first); c.push_back(static_cast<int64_t>(kv.second.size())); }
  const ExactCoverResult E = exactCover(w, c, C, L, timeLimit > 0 ? timeLimit : -1.0, nodeLimit);
  D.status = E.status;
  D.nodes = E.nodes;
  if (E.status == "found") {
    std::vector<size_t> next(w.size(), 0);
    for (const auto &b : E.bins) {
      std::vector<XItem> bin;
      for (size_t k = 0; k < w.size(); ++k)
        for (int32_t r = 0; r < b[k]; ++r) bin.push_back(*byW[w[k]][next[k]++]);
      D.bins.push_back(std::move(bin));
    }
  }
  D.t = nowSec() - t0;
  return D;
}

}  // namespace lbp::bp

// ---------------------------------------------------------------- xsearch (see Xred.h)
namespace lbp::bp {
namespace {

uint64_t mix64(uint64_t x) {
  uint64_t z = x + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// one Engine for the whole search: every removal / merge updates the counts incrementally and is undone from its journal on backtracking
struct Searcher {
  int64_t C, L0;
  XsearchOptions o;
  XsearchResult &S;
  XredResult RR;          // the engine's counters, rule lines and fixed bins (truncated on backtracking)
  Engine E;
  double t0;
  bool stop = false;
  std::set<std::pair<uint64_t, uint64_t>> failed;
  std::map<std::pair<uint64_t, uint64_t>, long long> failedId;
  std::vector<std::vector<XItem>> path;   // the bins fixed on the current path (rules + branchings)
  bool dFirst = true;                     // diag: still on the first descent
  void noteBin(const std::vector<XItem> &b) {
    if (b.size() == 3) ++S.d_tri;
    for (const auto &x : b) if (2 * x.w >= C) { ++S.d_large_fixed; break; }
  }
  long double freshCount(int64_t w) const {   // a's completion count from counts recomputed from the residual (the reference)
    std::vector<long double> A(static_cast<size_t>(C + 1), 0.0L);
    A[0] = 1;
    for (const auto &c : E.cls)
      for (int64_t r = 0; r < c.m; ++r)
        for (int64_t t = C; t >= c.it.w; --t) A[static_cast<size_t>(t)] += A[static_cast<size_t>(t - c.it.w)];
    return E.floatCount(A, w, false);
  }
  void dEnd(const std::string &why, const std::string &detail) {   // the first descent ends here: the residual and its large items
    if (!o.legacy_counts) { E.refreshFloating(); ++S.nf_refreshes; }
    dFirst = false;
    S.d_end = why;
    S.d_detail = detail;
    long n = 0, large = 0;
    for (int64_t w : E.ws) {
      const int64_t m = E.cnt[static_cast<size_t>(w)];
      n += m;
      if (2 * w < C) continue;
      large += m;
      const long double c = E.floatCount(E.Nf, w, o.legacy_counts);
      for (int64_t r = 0; r < m; ++r) S.d_res_large_counts.emplace_back(w, static_cast<double>(c));
    }
    S.d_res_size = n;
    S.d_res_large = large;
  }

  static XredOptions eo(const XsearchOptions &op) {
    XredOptions x;
    x.exchange = x.forcing = op.all_rules;
    x.time = op.time;
    x.work = op.work;
    return x;
  }
  Searcher(int64_t c, int64_t l, const XsearchOptions &op, XsearchResult &s) : C(c), L0(l), o(op), S(s), E(c, l, eo(op), nullptr, RR), t0(nowSec()) {
    E.t0 = t0;
    E.journal = true;
  }
  void tr(const std::string &l) {
    if (stop) return;
    S.trace.push_back(l);
    if (o.trace_lines > 0 && static_cast<long long>(S.trace.size()) > o.trace_lines) { stop = true; S.cap = "trace"; }
  }
  bool capped() {
    if (stop) return true;
    if (o.time > 0 && nowSec() - t0 > o.time) { stop = true; S.cap = "time"; }
    else if (o.nodes > 0 && S.nodes >= o.nodes) { stop = true; S.cap = "nodes"; }
    return stop;
  }
  std::pair<uint64_t, uint64_t> zob() const {
    uint64_t a = 0, b = 0;
    for (int64_t w : E.ws)
      for (int64_t k = 1; k <= E.cnt[static_cast<size_t>(w)]; ++k) {
        const uint64_t key = static_cast<uint64_t>(w) * 0x100000001B3ULL + static_cast<uint64_t>(k);
        a ^= mix64(key);
        b ^= mix64(key ^ 0xA5A5A5A5DEADBEEFULL);
      }
    return {a, b};
  }
  // a class of weight w with an item left after the copies already taken in `taken`
  int pickAvoid(int64_t w, const std::vector<size_t> &taken) const {
    for (size_t k = 0; k < E.cls.size(); ++k) {
      if (E.cls[k].it.w != w) continue;
      int64_t m = E.cls[k].m;
      for (size_t t : taken) m -= t == k ? 1 : 0;
      if (m > 0) return static_cast<int>(k);
    }
    return -1;
  }

  // blocker: an anchor a and a full triple {a, x, y} (X2 fails: a has a completion C1 avoiding x, y) with a set S of one or two items such that
  // a has no completion in R \ {a, x, y} \ S (exact DP). Smallest |S| first (pass 1: |S| = 1 over every anchor; pass 2: |S| = 2), larger anchors
  // first. S = {s}: s in C1; S = {s, t}: s in C1, t in a completion C2 avoiding x, y, s (any blocker meets every such completion)
  struct Blk { size_t a = 0; int64_t wx = 0, wy = 0; std::vector<int64_t> s; };
  // completions of the blocker search, cached by the removed weights (sorted, <= 5) while still available (re-validated before each use; a
  // filter only: every blocker is confirmed by the exact DP); allocation-free on the hot path
  struct Key5 {
    std::array<int64_t, 5> w{};
    bool operator==(const Key5 &o) const { return w == o.w; }
  };
  struct Key5H {
    size_t operator()(const Key5 &k) const {
      uint64_t h = 1469598103934665603ULL;
      for (int64_t x : k.w) h = (h ^ static_cast<uint64_t>(x)) * 1099511628211ULL;
      return static_cast<size_t>(h);
    }
  };
  std::unordered_map<Key5, WList, Key5H> compCache;
  // the removed items rm[0..nr) (a = rm[0]); a completion of a in R \ rm into out
  bool completion(const int64_t *rm, int nr, WList &out) {
    Key5 key;
    for (int i = 0; i < nr; ++i) key.w[static_cast<size_t>(i)] = rm[i];
    std::sort(key.w.begin() + 1, key.w.begin() + nr, std::greater<int64_t>());   // the anchor stays first (the target is C - w_a)
    auto f = compCache.find(key);
    if (f != compCache.end()) {
      bool ok = true;
      const WList &c = f->second;
      for (size_t i = 0; i < c.size() && ok; ++i) {   // count of weight c[i] needed: in c + in rm
        int64_t need = c[i].second;
        for (int j = 0; j < nr; ++j) need += rm[j] == c[i].first;
        ok = E.cnt[static_cast<size_t>(c[i].first)] >= need;
      }
      for (int j = 0; j < nr && ok; ++j) {
        int64_t need = 0;
        for (int i = 0; i < nr; ++i) need += rm[i] == rm[j];
        for (const auto &u : c) need += u.first == rm[j] ? u.second : 0;
        ok = E.cnt[static_cast<size_t>(rm[j])] >= need;
      }
      if (ok) { out = c; return true; }
    }
    WList U;
    for (int i = 0; i < nr; ++i) U.emplace_back(rm[i], 1);
    if (!E.exactHas(C - rm[0], U, &out)) return false;
    compCache[key] = out;
    return true;
  }
  bool findBlocker(Blk &b) {
    const long long w0 = RR.work;
    for (int pass = 1; pass <= 2; ++pass) {
      for (size_t a : E.anchors()) {
        if (capped() || (o.blocker_work > 0 && RR.work - w0 > o.blocker_work)) { if (!stop) S.blocker_work_capped++; return false; }
        const int64_t wa = E.cls[a].it.w, s = C - wa;
        if (s <= 0) continue;
        Engine::Base B;
        E.baseFor(a, B);
        for (int64_t wx : E.ws) {
          if (2 * wx < s) break;
          if (wx >= s) continue;
          const int64_t wy = s - wx;
          if (!E.have({wa, wx, wy})) continue;
          const int64_t r0[3] = {wa, wx, wy};
          WList C1;
          if (!completion(r0, 3, C1)) continue;   // X2 applies here (the node's fixpoint was capped): not a blocker case
          for (const auto &u : C1) {
            if (pass == 1) {
              uint64_t q[2];
              const bool known = E.coef(B, {{wx, 1}, {wy, 1}, {u.first, 1}}, q);
              if (known && !E.zero(q)) continue;
              if (E.exactHas(s, {{wa, 1}, {wx, 1}, {wy, 1}, {u.first, 1}})) { if (known) ++RR.false_zeros; continue; }
              b.a = a; b.wx = wx; b.wy = wy; b.s = {u.first};
              return true;
            }
            const int64_t r1[4] = {wa, wx, wy, u.first};
            WList C2;
            if (!completion(r1, 4, C2)) continue;
            for (const auto &t : C2) {
              if (!E.have({wa, wx, wy, u.first, t.first})) continue;
              uint64_t q[2];
              const bool known = E.coef(B, {{wx, 1}, {wy, 1}, {u.first, 1}, {t.first, 1}}, q);
              if (known && !E.zero(q)) continue;
              if (E.exactHas(s, {{wa, 1}, {wx, 1}, {wy, 1}, {u.first, 1}, {t.first, 1}})) { if (known) ++RR.false_zeros; continue; }
              b.a = a; b.wx = wx; b.wy = wy; b.s = {u.first, t.first};
              return true;
            }
          }
        }
      }
    }
    return false;
  }

  // returns true: a perfect packing found (path holds its bins); the engine state is then left as it is
  bool node(int depth) {
    if (capped()) { if (o.diag && dFirst) dEnd("cap", S.cap); return false; }
    const long long id = ++S.nodes;
    S.max_depth = std::max(S.max_depth, depth);
    if (!o.legacy_counts && o.nf_period > 0 && id % o.nf_period == 0) { E.refreshFloating(); ++S.nf_refreshes; }
    tr("snode " + std::to_string(id));
    const size_t jm = E.jr.size(), lm = RR.lines.size(), fm = RR.fixed.size(), pm = path.size();
    auto restore = [&]() {
      E.undoTo(jm);
      RR.lines.resize(lm);
      RR.fixed.resize(fm);
      RR.verdict = "open";
      path.resize(pm);
    };
    E.stopped = false;
    RR.cap = "none";
    E.o.work = RR.work + o.work;
    const long rules0 = RR.x0 + RR.x1 + RR.x2 + RR.x2q3 + RR.x3 + RR.x4;
    const double tf = nowSec();
    E.fixpoint();
    S.t_fix += nowSec() - tf;
    S.rules += RR.x0 + RR.x1 + RR.x2 + RR.x2q3 + RR.x3 + RR.x4 - rules0;
    for (size_t k = lm; k < RR.lines.size(); ++k) tr(RR.lines[k]);
    if (o.diag && dFirst) {   // the first descent: the bins its rules fixed
      for (size_t k = fm; k < RR.fixed.size(); ++k) noteBin(RR.fixed[k]);
      S.d_depth = depth;
    }
    if (RR.verdict == "nopacking") {
      if (o.diag && dFirst) {   // a dead item: its weight (from the X0 line) and rank among the residual's items
        int64_t w = -1;
        for (size_t k = RR.lines.size(); k-- > lm;)
          if (RR.lines[k].rfind("X0 a ", 0) == 0) { w = std::atoll(RR.lines[k].c_str() + 5); break; }
        long rank = 1;
        for (int64_t v : E.ws) if (v > w) rank += E.cnt[static_cast<size_t>(v)];
        dEnd("dead", "w " + std::to_string(w) + " rank " + std::to_string(rank));
      }
      tr("sfail " + std::to_string(id) + " x0");
      restore();
      return false;
    }
    for (size_t k = fm; k < RR.fixed.size(); ++k) path.push_back(RR.fixed[k]);
    if (E.ws.empty()) { if (o.diag && dFirst) dEnd("found", ""); return true; }
    if (capped()) { if (o.diag && dFirst) dEnd("cap", S.cap); restore(); return false; }
    const auto z = zob();
    if (failed.count(z)) {
      if (o.diag && dFirst) dEnd("memo", "");
      ++S.memo_hits;
      tr("sfail " + std::to_string(id) + " memo " + std::to_string(failedId[z]));
      restore();
      return false;
    }
    bool found = false;
    Blk b;
    const double tb = nowSec();
    const bool haveB = o.blocker && findBlocker(b);
    S.t_blocker += nowSec() - tb;
    if (haveB) {   // children: apart (fix {a, x, y}), then a merged with each s of S
      ++S.blocker_branches;
      ++(b.s.size() == 1 ? S.blocker1 : S.blocker2);
      const size_t ka = b.a;
      std::vector<size_t> tk = {ka};
      const int kx = pickAvoid(b.wx, tk);
      tk.push_back(static_cast<size_t>(kx));
      const int ky = pickAvoid(b.wy, tk);
      tk.push_back(static_cast<size_t>(ky));
      std::vector<size_t> ks;
      for (int64_t w : b.s) { const int k = pickAvoid(w, tk); tk.push_back(static_cast<size_t>(k)); ks.push_back(static_cast<size_t>(k)); }
      std::string l = "sblock " + std::to_string(id) + " a " + xitemStr(E.cls[ka].it) + " x " + xitemStr(E.cls[static_cast<size_t>(kx)].it) + " y " +
                      xitemStr(E.cls[static_cast<size_t>(ky)].it) + " S";
      for (size_t k : ks) l += " " + xitemStr(E.cls[k].it);
      tr(l);
      if (o.diag && dFirst) {   // a blocker branch on the first descent: the anchor's weight and S; its "apart" bin
        std::string st = std::to_string(E.cls[ka].it.w) + ":";
        for (size_t q = 0; q < ks.size(); ++q) st += (q ? "+" : "") + std::to_string(E.cls[ks[q]].it.w);
        S.d_steps.push_back(st);
        noteBin({E.cls[ka].it, E.cls[static_cast<size_t>(kx)].it, E.cls[static_cast<size_t>(ky)].it});
      }
      const XItem A = E.cls[ka].it, X = E.cls[static_cast<size_t>(kx)].it, Y = E.cls[static_cast<size_t>(ky)].it;
      std::vector<XItem> Sit;
      for (size_t k : ks) Sit.push_back(E.cls[k].it);
      const size_t j1 = E.jr.size();
      tr("child " + std::to_string(id) + " apart bin " + xitemStr(A) + " " + xitemStr(X) + " " + xitemStr(Y));
      E.removeOne(ka);
      E.removeOne(static_cast<size_t>(kx));
      E.removeOne(static_cast<size_t>(ky));
      path.push_back({A, X, Y});
      if (node(depth + 1)) return true;
      path.pop_back();
      E.undoTo(j1);
      for (size_t q = 0; q < Sit.size() && !stop; ++q) {
        tr("child " + std::to_string(id) + " merge " + xitemStr(A) + " " + xitemStr(Sit[q]));
        XItem m;
        m.w = A.w + Sit[q].w;
        if (m.w > C) { std::fprintf(stderr, "FATAL xsearch: merge %lld + %lld > C %lld\n", (long long) A.w, (long long) Sit[q].w, (long long) C); std::abort(); }
        m.types = A.types;
        m.types.insert(m.types.end(), Sit[q].types.begin(), Sit[q].types.end());
        std::sort(m.types.begin(), m.types.end());
        E.removeOne(ka);      // exactly the items named in the trace (the state is the node's again after undoTo)
        E.removeOne(ks[q]);
        E.insertOne(m);
        if (node(depth + 1)) return true;
        E.undoTo(j1);
      }
      if (stop) { restore(); return false; }
      tr("sfail " + std::to_string(id) + " blocker");
    } else {
      if (capped()) { restore(); return false; }
      ++S.mrv_branches;
      const double tm = nowSec();
      // the anchor: fewest completions (the floating counts, recomputed here from the residual and clamped at zero; ties: the larger weight)
      if (!o.legacy_counts) { E.refreshFloating(); ++S.nf_refreshes; }
      int64_t wa = -1;
      long double waCount = 0;
      for (int64_t w : E.ws) {
        const long double c = E.floatCount(E.Nf, w, o.legacy_counts);
        if (wa < 0 || c < waCount) { wa = w; waCount = c; }   // ws is decreasing: ties keep the larger weight
      }
      std::vector<int64_t> ws(E.ws.begin(), E.ws.end()), cnt;
      for (int64_t w : ws) cnt.push_back(E.cnt[static_cast<size_t>(w)] - (w == wa ? 1 : 0));
      const int64_t s = C - wa;
      const size_t m = ws.size(), words = static_cast<size_t>(s >> 6) + 1;
      std::vector<std::vector<uint64_t>> reach(m + 1, std::vector<uint64_t>(words, 0));
      reach[m][0] = 1;
      auto bit = [&](const std::vector<uint64_t> &bb, int64_t v) { return v >= 0 && v <= s && ((bb[static_cast<size_t>(v >> 6)] >> (v & 63)) & 1); };
      for (size_t j = m; j-- > 0;) {
        reach[j] = reach[j + 1];
        for (int64_t k = 1, left = cnt[j]; left > 0; k *= 2) {
          const int64_t t = std::min(k, left);
          left -= t;
          const int64_t sh = t * ws[j];
          if (sh > s) break;
          auto &bb = reach[j];
          const size_t wsh = static_cast<size_t>(sh >> 6), bs = static_cast<size_t>(sh & 63);
          for (size_t q = words; q-- > wsh;) {
            uint64_t v = bb[q - wsh] << bs;
            if (bs && q - wsh >= 1) v |= bb[q - wsh - 1] >> (64 - bs);
            bb[q] |= v;
          }
        }
      }
      S.t_mrv += nowSec() - tm;
      if (o.diag && dFirst) {   // the first descent ends at a fewest-completions branching: the anchor, its count as used and recomputed
        S.d_mrv_used = static_cast<double>(waCount);
        S.d_mrv_fresh = static_cast<double>(freshCount(wa));
        char b[64];
        std::snprintf(b, sizeof b, "%.4g", static_cast<double>(waCount));
        dEnd("mrv", "w " + std::to_string(wa) + " completions " + b);
      }
      const size_t ka = static_cast<size_t>(E.pick(wa, -1, 0));
      const XItem A = E.cls[ka].it;
      tr("sbranch " + std::to_string(id) + " a " + xitemStr(A));
      std::vector<int64_t> take(m, 0);
      long long kids = 0;
      const size_t j1 = E.jr.size();
      auto child = [&]() -> bool {
        ++kids;
        ++S.branch_children;
        std::vector<size_t> tk = {ka};
        std::vector<XItem> bin = {A};
        for (size_t k = 0; k < m; ++k)
          for (int64_t r = 0; r < take[k]; ++r) {
            const int c = pickAvoid(ws[k], tk);
            tk.push_back(static_cast<size_t>(c));
            bin.push_back(E.cls[static_cast<size_t>(c)].it);
          }
        std::string l = "child " + std::to_string(id) + " bin";
        for (const auto &x : bin) l += " " + xitemStr(x);
        tr(l);
        for (size_t k : tk) E.removeOne(k);
        path.push_back(bin);
        if (node(depth + 1)) return true;
        path.pop_back();
        E.undoTo(j1);
        return false;
      };
      std::vector<int64_t> cc(m + 1, -1), remAt(m + 1, 0);
      remAt[0] = s;
      long level = 0;
      bool fresh = true;
      while (level >= 0 && !found && !stop) {   // the completions, depth first (larger weights and counts first), iteratively
        const size_t j = static_cast<size_t>(level);
        if (fresh) {
          fresh = false;
          if (remAt[j] == 0) {
            for (size_t k = j; k < m; ++k) take[k] = 0;
            if (child()) { found = true; break; }
            --level;
            continue;
          }
          if (j == m || !bit(reach[j], remAt[j])) { --level; continue; }
          cc[j] = std::min(cnt[j], remAt[j] / ws[j]) + 1;
        }
        --cc[j];
        while (cc[j] >= 0 && !bit(reach[j + 1], remAt[j] - cc[j] * ws[j])) --cc[j];
        if (cc[j] < 0) { take[j] = 0; --level; continue; }
        take[j] = cc[j];
        remAt[j + 1] = remAt[j] - cc[j] * ws[j];
        ++level;
        fresh = true;
      }
      if (found) return true;
      if (stop) { restore(); return false; }
      tr("sfail " + std::to_string(id) + " exhausted k " + std::to_string(kids));
    }
    failed.insert(z);
    failedId[z] = id;
    restore();
    return false;
  }
};

}  // namespace

XsearchResult xsearch(const std::vector<XItem> &residual, int64_t C, int64_t L, const XsearchOptions &opt) {
  XsearchResult S;
  if (C <= 0 || C > (int64_t{1} << 27)) { S.cap = "size"; return S; }
  Searcher Q(C, L, opt, S);
  struct Prof { Searcher &Q; ~Prof() { if (std::getenv("LBP_XRED_PROF")) std::fprintf(stderr, "coef skipped %lld; xsearch passes x0 %.3f x1 %.3f x2 %.3f (q3 %.3f) x3 %.3f x4 %.3f s; base %.3f s (%lld, explicit %lld); exact %.3f s (%lld); fix %.3f blocker %.3f mrv %.3f\n", Q.E.coefSkipped, Q.E.tp[0], Q.E.tp[1], Q.E.tp[2], Q.E.tQ3, Q.E.tp[3], Q.E.tp[4], Q.E.tBase, Q.E.nBase, Q.E.nBaseExplicit, Q.E.tExact, Q.E.nExact, Q.S.t_fix, Q.S.t_blocker, Q.S.t_mrv); } } prof{Q};
  S.trace.push_back("xsearch begin");
  bool ok = false;
  if (Q.E.init(residual, true)) ok = Q.node(0);
  else Q.stop = true, S.cap = "bad";
  S.t = nowSec() - Q.t0;
  if (ok) {
    S.status = "found";
    S.bins = Q.path;
    S.trace.clear();
  } else if (Q.stop) {
    S.status = "limit";
    if (!opt.keep_trace) S.trace.clear();
  } else {
    S.status = "infeasible";
    S.trace.push_back("xsearch end nodes " + std::to_string(S.nodes));
  }
  return S;
}

}  // namespace lbp::bp
