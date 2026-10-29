// Backdoor.cpp — see Backdoor.h.
#include "lbp/Backdoor.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <unordered_map>

namespace lbp::bp {
namespace {

double nowSec() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__extension__ typedef unsigned __int128 u128;
constexpr uint64_t kP = (1ULL << 61) - 1;   // one Mersenne prime: the counts are filters, every zero / one is confirmed exactly
inline uint64_t addm(uint64_t a, uint64_t b) { const uint64_t s = a + b; return s >= kP ? s - kP : s; }
inline uint64_t subm(uint64_t a, uint64_t b) { return a >= b ? a - b : a + kP - b; }
inline uint64_t red128(u128 s) {
  uint64_t r = static_cast<uint64_t>(s & kP) + static_cast<uint64_t>(s >> 61);
  r = (r & kP) + (r >> 61);
  return r >= kP ? r - kP : r;
}
uint64_t mix64(uint64_t x) {
  uint64_t z = x + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

typedef std::vector<std::pair<int64_t, int>> HSet;   // a reserve set: (weight, copies), weights increasing

long hsize(const HSet &H) {
  long s = 0;
  for (const auto &h : H) s += h.second;
  return s;
}
int hget(const HSet &H, int64_t w) {
  for (const auto &h : H) if (h.first == w) return h.second;
  return 0;
}
HSet hunion(const HSet &H, int64_t w, int k) {   // H | {w: k} (copies: the maximum)
  HSet R = H;
  for (auto &h : R) if (h.first == w) { h.second = std::max(h.second, k); return R; }
  R.emplace_back(w, k);
  std::sort(R.begin(), R.end());
  return R;
}
std::string hstr(const HSet &H) {
  std::string s;
  for (const auto &h : H) s += (s.empty() ? "" : ",") + std::to_string(h.first) + (h.second > 1 ? "x" + std::to_string(h.second) : "");
  return "{" + s + "}";
}

struct Few {
  long n = 0;
  int64_t a = 0;
  std::vector<std::vector<int64_t>> opts;   // the completions (weights increasing, with repeats), in enumeration order
};

struct St {
  std::vector<int32_t> r, d;   // per weight index: items in R, reserved among them
  long nR = 0, nD = 0;
  std::vector<uint64_t> N, M;  // counts of R \ D on [0, Hc]: item subsets Π (1 + z^w), bounded multisets Π (1 + z^w + ... + z^{f w})
  std::vector<std::vector<int64_t>> bins;   // the bins the last propagate fixed (weights, the anchor first)
  std::vector<Few> few;        // the stall's anchors with 2..maxconf completions (count, then weight)
  long exempt = 0;             // weights exempted by the last propagate
};

// a reach table over a multiset (weights increasing, counts): row i = the sums <= maxT of sub-multisets of the weights i..m-1
struct Table {
  std::vector<int64_t> ws, cs;
  int64_t maxT = 0;
  size_t words = 0, m = 0;
  std::vector<uint64_t> bits;
  bool bit(size_t i, int64_t t) const { return t >= 0 && t <= maxT && ((bits[i * words + static_cast<size_t>(t >> 6)] >> (t & 63)) & 1); }
  void build(long long &work) {
    m = ws.size();
    words = static_cast<size_t>(maxT >> 6) + 1;
    bits.assign((m + 1) * words, 0);
    bits[m * words] = 1;
    const uint64_t top = (maxT & 63) == 63 ? ~0ULL : ((1ULL << ((maxT & 63) + 1)) - 1);
    for (size_t i = m; i-- > 0;) {
      uint64_t *b = &bits[i * words];
      std::copy(&bits[(i + 1) * words], &bits[(i + 1) * words] + words, b);
      for (int64_t k = 1, left = cs[i]; left > 0; k *= 2) {   // binary chunks: the reachable sums of 0..cs[i] copies
        const int64_t t = std::min(k, left);
        left -= t;
        const int64_t sh = t * ws[i];
        if (sh > maxT) break;
        const size_t wsh = static_cast<size_t>(sh >> 6), bs = static_cast<size_t>(sh & 63);
        for (size_t q = words; q-- > wsh;) {
          uint64_t v = b[q - wsh] << bs;
          if (bs && q - wsh >= 1) v |= b[q - wsh - 1] >> (64 - bs);
          b[q] |= v;
        }
        b[words - 1] &= top;
        work += static_cast<long long>(words);
      }
    }
  }
  // opts.py / learn4.enum_completions: the sub-multisets of weight t, weights increasing, copies decreasing (depth first), at most cap
  void enumerate(int64_t t, size_t cap, std::vector<std::vector<int64_t>> &out) const {
    out.clear();
    if (t < 0 || t > maxT || cap == 0) return;
    if (t == 0) { out.emplace_back(); return; }
    if (m == 0 || !bit(0, t)) return;
    struct Fr { size_t i; int64_t t, k; int64_t pushed; };
    std::vector<Fr> st;
    std::vector<int64_t> cur;
    st.push_back({0, t, std::min(cs[0], t / ws[0]), 0});
    while (!st.empty()) {
      Fr &F = st.back();
      if (F.pushed > 0) { cur.resize(cur.size() - static_cast<size_t>(F.pushed)); F.pushed = 0; }
      const int64_t w = ws[F.i];
      while (F.k >= 0 && !bit(F.i + 1, F.t - F.k * w)) --F.k;
      if (F.k < 0) { st.pop_back(); continue; }
      const int64_t k = F.k--;
      const int64_t nt = F.t - k * w;
      for (int64_t r = 0; r < k; ++r) cur.push_back(w);
      F.pushed = k;
      if (nt == 0) {
        out.push_back(cur);
        if (out.size() >= cap) return;
        continue;
      }
      const size_t ni = F.i + 1;   // bit(ni, nt) holds: ni < m (row m holds 0 only)
      st.push_back({ni, nt, std::min(cs[ni], nt / ws[ni]), 0});
    }
  }
};

struct Ctx {
  int64_t C = 0, Hc = 0;
  BackdoorOptions o;
  BackdoorResult &Res;
  std::vector<int64_t> W;      // the distinct weights, increasing
  std::vector<int32_t> ix;     // weight -> index (-1)
  std::vector<int> large;      // the large weights' indices, decreasing weight
  double t0 = 0, deadline = 0;
  bool timeUp = false;
  long long work = 0;
  explicit Ctx(BackdoorResult &r) : Res(r) {}

  bool expired() {
    if (!timeUp && nowSec() > deadline) timeUp = true;
    return timeUp;
  }
  int idx(int64_t w) const { return w >= 1 && w <= C ? ix[static_cast<size_t>(w)] : -1; }
  static int32_t f(const St &S, int i) { return S.r[static_cast<size_t>(i)] - S.d[static_cast<size_t>(i)]; }
  int32_t fw(const St &S, int64_t w) const { const int i = idx(w); return i < 0 ? 0 : f(S, i); }

  // ---- the count arrays (truncated at Hc = C / 2: every query is at C - w_a < C / 2; larger items never change them)
  void nDiv(St &S, int64_t w) {
    if (w > Hc) return;
    uint64_t *A = S.N.data();
    for (int64_t t = w; t <= Hc; ++t) A[t] = subm(A[t], A[t - w]);
    work += Hc;
  }
  void nMul(St &S, int64_t w) {
    if (w > Hc) return;
    uint64_t *A = S.N.data();
    for (int64_t t = Hc; t >= w; --t) A[t] = addm(A[t], A[t - w]);
    work += Hc;
  }
  // the free copies of w change from fo to fn = fo ± 1: M × (1 - z^{(fn+1) w}) / (1 - z^{(fo+1) w})
  void mChange(St &S, int64_t w, int64_t fo, int64_t fn) {
    if (w > Hc) return;
    uint64_t *A = S.M.data();
    const int64_t k1 = (fn + 1) * w, k2 = (fo + 1) * w;
    if (k1 <= Hc) for (int64_t t = Hc; t >= k1; --t) A[t] = subm(A[t], A[t - k1]);
    if (k2 <= Hc) for (int64_t t = k2; t <= Hc; ++t) A[t] = addm(A[t], A[t - k2]);
    work += 2 * Hc;
  }
  void leaveFree(St &S, int i) {   // one free copy of W[i] leaves R \ D (the caller changes r or d)
    const int64_t fo = f(S, i), w = W[static_cast<size_t>(i)];
    nDiv(S, w);
    mChange(S, w, fo, fo - 1);
  }
  void initCounts(St &S) {
    S.N.assign(static_cast<size_t>(Hc) + 1, 0);
    S.M.assign(static_cast<size_t>(Hc) + 1, 0);
    S.N[0] = S.M[0] = 1;
    for (size_t i = 0; i < W.size(); ++i) {
      const int64_t fi = f(S, static_cast<int>(i)), w = W[i];
      if (fi <= 0 || w > Hc) continue;
      for (int64_t r = 0; r < fi; ++r) nMul(S, w);
      uint64_t *A = S.M.data();   // × (1 - z^{(f+1) w}) / (1 - z^w)
      const int64_t k1 = (fi + 1) * w;
      if (k1 <= Hc) for (int64_t t = Hc; t >= k1; --t) A[t] = subm(A[t], A[t - k1]);
      for (int64_t t = w; t <= Hc; ++t) A[t] = addm(A[t], A[t - w]);
    }
  }
  // fix a bin of free items (weights; the anchor first)
  void fixBin(St &S, const std::vector<int64_t> &bin) {
    for (int64_t w : bin) {
      const int i = idx(w);
      if (i < 0 || f(S, i) <= 0) { std::fprintf(stderr, "FATAL backdoor: no free item of weight %lld\n", (long long) w); std::abort(); }
      leaveFree(S, i);
      --S.r[static_cast<size_t>(i)];
      --S.nR;
    }
    S.bins.push_back(bin);
  }
  void reserve(St &S, const HSet &H) {
    for (const auto &h : H) {
      const int i = idx(h.first);
      for (int k = 0; k < h.second; ++k) {
        if (i < 0 || f(S, i) <= 0) { std::fprintf(stderr, "FATAL backdoor: reserving %lld, no free copy\n", (long long) h.first); std::abort(); }
        leaveFree(S, i);
        ++S.d[static_cast<size_t>(i)];
        ++S.nD;
      }
    }
  }

  // ---- exact: is t the weight of a sub-multiset of R \ D minus the items `minus` (weights, repeats = copies)? (bitset DP)
  bool exact(const St &S, int64_t t, std::initializer_list<int64_t> minus) {
    ++Res.exact_dps;
    if (t < 0) return false;
    if (t == 0) return true;
    const size_t words = static_cast<size_t>(t >> 6) + 1;
    std::vector<uint64_t> b(words, 0);
    b[0] = 1;
    const uint64_t top = (t & 63) == 63 ? ~0ULL : ((1ULL << ((t & 63) + 1)) - 1);
    for (size_t i = 0; i < W.size() && W[i] <= t; ++i) {
      int64_t a = f(S, static_cast<int>(i));
      for (int64_t m : minus) a -= m == W[i];
      for (int64_t k = 1, left = a; left > 0; k *= 2) {
        const int64_t c = std::min(k, left);
        left -= c;
        const int64_t sh = c * W[i];
        if (sh > t) break;
        const size_t wsh = static_cast<size_t>(sh >> 6), bs = static_cast<size_t>(sh & 63);
        for (size_t q = words; q-- > wsh;) {
          uint64_t v = b[q - wsh] << bs;
          if (bs && q - wsh >= 1) v |= b[q - wsh - 1] >> (64 - bs);
          b[q] |= v;
        }
        b[words - 1] &= top;
        work += static_cast<long long>(words);
        if ((b[static_cast<size_t>(t >> 6)] >> (t & 63)) & 1) return true;
      }
    }
    return (b[static_cast<size_t>(t >> 6)] >> (t & 63)) & 1;
  }
  // completions (item subsets) of t containing one given copy of x: Σ_{j >= 1} (-1)^{j+1} N[t - j x]
  uint64_t withOne(const St &S, int64_t t, int64_t x) {
    u128 pos = 0, neg = 0;
    int64_t j = 1;
    for (int64_t u = t - x; u >= 0; u -= x, ++j) (j & 1 ? pos : neg) += S.N[static_cast<size_t>(u)];
    work += t / x;
    return subm(red128(pos), red128(neg));
  }
  // the count of completions of an anchor with target t avoiding one copy of x and one of y (x + y = t): N - N_x - N_y + 1
  uint64_t avoid2(const St &S, int64_t t, int64_t x, int64_t y) {
    const uint64_t nx = withOne(S, t, x), ny = x == y ? nx : withOne(S, t, y);
    return addm(subm(subm(S.N[static_cast<size_t>(t)], nx), ny), 1);
  }

  // ---- the reserved cascade (learn.fast_cascade): returns 1 (fixpoint or |R| <= kernel), 0 (rejected), -1 (time)
  int fastCascade(St &S, long maxexempt, std::set<int64_t> &ex) {
    bool changed = true;
    while (changed) {
      changed = false;
      if (expired()) return -1;
      std::vector<int> A;
      for (int i : large) if (f(S, i) > 0 && !ex.count(W[static_cast<size_t>(i)])) A.push_back(i);
      for (int ia : A) {
        if (f(S, ia) == 0) continue;
        if (S.nR <= o.kernel) break;
        const int64_t a = W[static_cast<size_t>(ia)], T = C - a;
        if (T >= 1 && T != a && fw(S, T) > 0) {   // X1
          fixBin(S, {a, T});
          ++Res.rules_x1;
          changed = true;
          continue;
        }
        if (T <= 0) continue;
        const uint64_t NT = S.N[static_cast<size_t>(T)];
        if (NT == 0) {
          if (!exact(S, T, {})) {   // E: no completion in R \ D
            ex.insert(a);
            ++Res.exempts;
            if (static_cast<long>(ex.size()) > maxexempt) return 0;
            continue;
          }
          ++Res.false_zeros;
        }
        for (size_t jx = 0; jx < W.size() && 2 * W[jx] <= T; ++jx) {   // X2: x <= y = T - x, smallest x first
          const int64_t x = W[jx], y = T - x;
          if (f(S, static_cast<int>(jx)) == 0) continue;
          const int fy = fw(S, y);
          if (fy == 0 || (x == y && fy < 2)) continue;
          if (avoid2(S, T, x, y) != 0) continue;
          if (exact(S, T, {x, y})) { ++Res.false_zeros; continue; }
          fixBin(S, {a, x, y});
          ++Res.rules_x2;
          changed = true;
          break;
        }
      }
    }
    return 1;
  }
  // the stall's analysis (learn3.propagate after the cascade; opts.options): the largest anchor with a unique completion (fixed: true), else S.few
  bool stall(St &S) {
    S.few.clear();
    std::unique_ptr<Table> tab;
    auto table = [&]() -> const Table & {
      if (!tab) {
        tab.reset(new Table);
        for (size_t i = 0; i < W.size() && W[i] <= Hc; ++i) {
          const int64_t fi = f(S, static_cast<int>(i));
          if (fi > 0) { tab->ws.push_back(W[i]); tab->cs.push_back(fi); }
        }
        tab->maxT = Hc;
        tab->build(work);
      }
      return *tab;
    };
    std::vector<std::vector<int64_t>> opts;
    for (int ia : large) {   // the unique completions, larger anchors first
      if (f(S, ia) <= 0) continue;
      const int64_t T = C - W[static_cast<size_t>(ia)];
      if (T <= 0 || S.M[static_cast<size_t>(T)] != 1) continue;
      table().enumerate(T, 2, opts);
      if (opts.size() != 1) { ++Res.false_ones; continue; }
      std::vector<int64_t> bin = {W[static_cast<size_t>(ia)]};
      bin.insert(bin.end(), opts[0].begin(), opts[0].end());
      fixBin(S, bin);
      ++Res.rules_u;
      return true;
    }
    for (int ia : large) {   // the anchors with 2..maxconf completions
      if (f(S, ia) <= 0) continue;
      const int64_t T = C - W[static_cast<size_t>(ia)];
      if (T <= 0) continue;
      const uint64_t m = S.M[static_cast<size_t>(T)];
      if (m < 2 || m > static_cast<uint64_t>(o.maxconf)) continue;
      table().enumerate(T, static_cast<size_t>(o.maxconf) + 1, opts);
      if (opts.size() < 2 || opts.size() > static_cast<size_t>(o.maxconf)) { ++Res.false_ones; continue; }
      Few F;
      F.n = static_cast<long>(opts.size());
      F.a = W[static_cast<size_t>(ia)];
      F.opts = opts;
      S.few.push_back(std::move(F));
    }
    std::stable_sort(S.few.begin(), S.few.end(), [](const Few &a, const Few &b) { return a.n != b.n ? a.n < b.n : a.a < b.a; });
    return false;
  }
  // learn3.propagate: the cascade, then one unique completion, to a fixpoint (stop at |R| <= kernel). 1 ok, 0 rejected, -1 time
  int propagate(St &S) {
    std::set<int64_t> exAll;
    for (;;) {
      std::set<int64_t> ex;
      const int r = fastCascade(S, o.maxexempt - static_cast<long>(exAll.size()), ex);
      exAll.insert(ex.begin(), ex.end());
      S.exempt = static_cast<long>(exAll.size());
      Res.exempt_max = std::max(Res.exempt_max, S.exempt);
      if (r <= 0) { if (r == 0) ++Res.rejects; return r; }
      if (S.nR <= o.kernel) { S.few.clear(); return 1; }
      if (expired()) return -1;
      if (!stall(S)) return 1;
    }
  }

  // ---- the candidates at a stall
  // learn4.conflict_children
  std::vector<std::pair<long, HSet>> conflictChildren(const St &S) {
    struct Tri { uint64_t av; int64_t a, x, y; };
    std::vector<Tri> found;
    for (int ia : large) {
      if (f(S, ia) <= 0) continue;
      const int64_t a = W[static_cast<size_t>(ia)], T = C - a;
      if (T <= 0) continue;
      for (size_t jx = 0; jx < W.size() && 2 * W[jx] <= T; ++jx) {
        const int64_t x = W[jx], y = T - x;
        if (f(S, static_cast<int>(jx)) == 0) continue;
        const int fy = fw(S, y);
        if (fy == 0 || (x == y && fy < 2)) continue;
        const uint64_t av = avoid2(S, T, x, y);
        if (av >= 1 && av <= static_cast<uint64_t>(o.maxconf)) found.push_back({av, a, x, y});
      }
    }
    std::sort(found.begin(), found.end(), [](const Tri &p, const Tri &q) {
      if (p.av != q.av) return p.av < q.av;
      if (p.a != q.a) return p.a < q.a;
      if (p.x != q.x) return p.x < q.x;
      return p.y < q.y;
    });
    std::vector<std::pair<long, HSet>> cands;
    std::set<HSet> seen;
    std::vector<std::vector<int64_t>> conf;
    for (size_t ti = 0; ti < found.size() && ti < static_cast<size_t>(o.max_triples); ++ti) {
      const Tri &tr = found[ti];
      const int64_t T = C - tr.a;
      Table tab;   // f2 = (R \ D) \ {a, x, y}, weights <= T
      for (size_t i = 0; i < W.size() && W[i] <= T; ++i) {
        int64_t fi = f(S, static_cast<int>(i));
        fi -= (W[i] == tr.a) + (W[i] == tr.x) + (W[i] == tr.y);
        if (fi > 0) { tab.ws.push_back(W[i]); tab.cs.push_back(fi); }
      }
      tab.maxT = T;
      tab.build(work);
      tab.enumerate(T, static_cast<size_t>(o.maxconf) + 1, conf);
      if (conf.empty() || conf.size() > static_cast<size_t>(o.maxconf)) continue;
      std::vector<std::vector<std::pair<int64_t, int>>> kills;
      for (const auto &oc : conf) {
        std::vector<std::pair<int64_t, int>> ks;
        for (size_t p = 0; p < oc.size();) {   // the distinct weights of the completion, increasing, with their multiplicity
          size_t q = p;
          while (q < oc.size() && oc[q] == oc[p]) ++q;
          const int64_t w = oc[p], m = static_cast<int64_t>(q - p);
          const int64_t axy = (w == tr.a) + (w == tr.x) + (w == tr.y);
          const int64_t f2 = fw(S, w) - axy;
          const int64_t need = f2 - m + 1;
          if (need >= 1 && need <= 3 && fw(S, w) - need >= axy) ks.emplace_back(w, static_cast<int>(need));
          p = q;
        }
        kills.push_back(std::move(ks));
      }
      std::vector<HSet> combos(1);
      for (const auto &ks : kills) {
        std::vector<HSet> nw;
        for (const auto &H : combos) {
          bool killed = false;
          for (const auto &k : ks) killed |= hget(H, k.first) >= k.second;
          if (killed) { nw.push_back(H); continue; }
          for (const auto &k : ks) nw.push_back(hunion(H, k.first, k.second));
        }
        combos.clear();
        for (auto &H : nw) {
          if (hsize(H) > o.maxH) continue;
          if (static_cast<int>(combos.size()) >= o.combos) break;
          combos.push_back(std::move(H));
        }
      }
      for (const auto &H : combos)
        if (!H.empty() && seen.insert(H).second) cands.emplace_back(static_cast<long>(tr.av), H);
      if (static_cast<int>(cands.size()) >= o.maxcand) break;
    }
    std::stable_sort(cands.begin(), cands.end(), [](const std::pair<long, HSet> &p, const std::pair<long, HSet> &q) {
      return p.first != q.first ? p.first < q.first : hsize(p.second) < hsize(q.second);
    });
    if (static_cast<int>(cands.size()) > o.maxcand) cands.resize(static_cast<size_t>(o.maxcand));
    return cands;
  }
  // learn3.children (the "few" anchors)
  std::vector<HSet> fewChildren(const St &S) {
    std::vector<HSet> out;
    std::set<HSet> seen;
    auto add = [&](const HSet &H) {
      for (const auto &h : H) if (h.second > fw(S, h.first)) return;
      if (hsize(H) > o.maxH) return;
      if (seen.insert(H).second) out.push_back(H);
    };
    for (size_t ai = 0; ai < S.few.size() && ai < static_cast<size_t>(o.few_anchors); ++ai) {
      const Few &F = S.few[ai];
      for (size_t oi = 0; oi < F.opts.size(); ++oi) {
        const auto &o0 = F.opts[oi];
        auto mult = [](const std::vector<int64_t> &v, int64_t w) { return static_cast<int64_t>(std::count(v.begin(), v.end(), w)); };
        std::vector<std::vector<std::pair<int64_t, int>>> kills;
        for (size_t xi = 0; xi < F.opts.size(); ++xi) {
          if (xi == oi) continue;
          const auto &x = F.opts[xi];
          std::vector<std::pair<int64_t, int>> ks;
          for (size_t p = 0; p < x.size();) {
            size_t q = p;
            while (q < x.size() && x[q] == x[p]) ++q;
            const int64_t w = x[p], m = static_cast<int64_t>(q - p);
            const int64_t need = fw(S, w) - m + 1;
            if (need >= 1 && need <= 3 && fw(S, w) - need >= mult(o0, w)) ks.emplace_back(w, static_cast<int>(need));
            p = q;
          }
          kills.push_back(std::move(ks));
        }
        if (kills.size() <= 3) {   // itertools.product(*kills), the last list fastest
          bool empty = false;
          for (const auto &k : kills) empty |= k.empty();
          std::vector<size_t> c(kills.size(), 0);
          while (!empty) {
            HSet H;
            for (size_t j = 0; j < kills.size(); ++j) H = hunion(H, kills[j][c[j]].first, kills[j][c[j]].second);
            add(H);
            bool done = true;
            for (size_t j = kills.size(); j-- > 0;) {
              if (++c[j] < kills[j].size()) { done = false; break; }
              c[j] = 0;
            }
            if (done) break;
          }
        }
        for (const auto &ks : kills)
          for (const auto &k : ks) add(HSet{k});
      }
    }
    return out;
  }

  // ---- the search
  struct Kid {
    HSet H;
    long conf = -1, p = 0, tot = -1;
    bool rolled = false;
    std::shared_ptr<St> st;
  };
  struct Summary { HSet H; long conf, p; };
  std::unordered_map<uint64_t, std::vector<Summary>> cache;   // expansions by state (R, D) hash
  std::set<uint64_t> finishFailed;                            // residuals xsearch did not pack
  uint64_t key(const St &S) const {
    uint64_t h = 0x12345678ULL;
    for (size_t i = 0; i < W.size(); ++i) {
      if (S.r[i]) h ^= mix64(static_cast<uint64_t>(i) * 1000003ULL + static_cast<uint64_t>(S.r[i]));
      if (S.d[i]) h ^= mix64(0xD00D0000ULL ^ (static_cast<uint64_t>(i) * 999983ULL + static_cast<uint64_t>(S.d[i])));
    }
    return h;
  }
  uint64_t rkey(const St &S) const {
    uint64_t h = 0x9876ULL;
    for (size_t i = 0; i < W.size(); ++i) if (S.r[i]) h ^= mix64(static_cast<uint64_t>(i) * 1000003ULL + static_cast<uint64_t>(S.r[i]));
    return h;
  }
  std::shared_ptr<St> child(const St &S, const HSet &H, int &rc) {
    auto c = std::make_shared<St>();
    c->r = S.r;
    c->d = S.d;
    c->nR = S.nR;
    c->nD = S.nD;
    c->N = S.N;
    c->M = S.M;
    reserve(*c, H);
    rc = propagate(*c);
    if (rc <= 0) return nullptr;
    return c;
  }
  // the children of S scored by the cascade (learn4.solve's loop), sorted by (score desc, |H| asc); root: the candidate log
  std::vector<Kid> expand(const St &S, bool root, long &scoredCount) {
    std::vector<Kid> kids;
    const uint64_t k = key(S);
    auto hit = o.cache ? cache.find(k) : cache.end();
    if (hit != cache.end()) {
      ++Res.cache_hits;
      for (const auto &s : hit->second) { Kid q; q.H = s.H; q.conf = s.conf; q.p = s.p; kids.push_back(std::move(q)); }
      scoredCount = static_cast<long>(kids.size());
      return kids;
    }
    const double tc = nowSec();
    std::vector<std::pair<long, HSet>> ch = conflictChildren(S);
    if (!S.few.empty()) {
      std::set<HSet> seen;
      for (const auto &c : ch) seen.insert(c.second);
      for (auto &H : fewChildren(S)) if (!seen.count(H)) ch.emplace_back(-1, std::move(H));
    }
    Res.t_children += nowSec() - tc;
    const double ts = nowSec();
    bool complete = true;
    const double stateBytes = 16.0 * static_cast<double>(Hc + 1) + 8.0 * static_cast<double>(W.size());
    long kept = 0;
    for (const auto &c : ch) {
      BackdoorCand bc;
      if (root) {
        for (const auto &h : c.second) for (int r = 0; r < h.second; ++r) bc.H.push_back(h.first);
        bc.conf = c.first;
        bc.score = -2;
      }
      if (S.nD + hsize(c.second) > o.maxD) { if (root) Res.root.push_back(bc); continue; }
      ++Res.evals;
      int rc = 0;
      auto st = child(S, c.second, rc);
      if (rc < 0) { complete = false; break; }   // time
      if (!st) { if (root) { bc.score = -1; Res.root.push_back(bc); } continue; }
      Kid q;
      q.H = c.second;
      q.conf = c.first;
      q.p = static_cast<long>(st->bins.size());
      if (q.p > 0 && static_cast<double>(kept + 1) * stateBytes <= o.mem_gb * 1e9) { q.st = st; ++kept; }   // a zero score is never explored
      if (root) { bc.score = q.p; Res.root.push_back(bc); }
      kids.push_back(std::move(q));
      if (expired()) { complete = false; break; }
    }
    std::stable_sort(kids.begin(), kids.end(), [](const Kid &a, const Kid &b) { return a.p != b.p ? a.p > b.p : hsize(a.H) < hsize(b.H); });
    // keep the states the search may use (the beam, the rollout set); the others are recomputed on demand
    const size_t keep = static_cast<size_t>(std::max(o.beam, o.rollout ? o.rollout_k : 0));
    for (size_t i = keep; i < kids.size(); ++i)
      if (!(o.rollout && hsize(kids[i].H) == 1 && kids[i].p > 0)) kids[i].st.reset();
    Res.t_score += nowSec() - ts;
    scoredCount = static_cast<long>(kids.size());
    if (complete && o.cache) {
      std::vector<Summary> sm;
      for (const auto &q : kids) sm.push_back({q.H, q.conf, q.p});
      cache.emplace(k, std::move(sm));
    }
    return kids;
  }
  std::shared_ptr<St> stateOf(const St &S, Kid &q) {
    if (!q.st) {
      int rc = 0;
      q.st = child(S, q.H, rc);
    }
    return q.st;
  }

  // the path (per level: the bins fixed, the reserve set, rank, score, runner-up)
  std::vector<std::vector<std::vector<int64_t>>> pathBins;
  std::vector<HSet> pathH;
  std::vector<int> pathRank;
  std::vector<long> pathScore, pathRunner;
  const std::vector<XItem> *input = nullptr;
  int64_t L = 0;

  // xsearch on the residual (reserved items included, no hypothesis); a packing is assembled with the path's bins and checked
  bool finish(const St &S) {
    const uint64_t rk = rkey(S);
    if (finishFailed.count(rk)) return false;
    ++Res.finishes;
    std::vector<XItem> items;
    int64_t tot = 0;
    for (size_t i = 0; i < W.size(); ++i)
      for (int32_t r = 0; r < S.r[i]; ++r) {
        XItem it;
        it.w = W[i];
        it.types = {static_cast<int32_t>(i)};   // the weight index (the bins are mapped back by weight)
        items.push_back(std::move(it));
        tot += W[i];
      }
    std::vector<std::vector<int64_t>> resBins;
    long long xsn = 0;
    if (!items.empty()) {
      if (tot % C != 0) { finishFailed.insert(rk); return false; }
      XsearchOptions so;
      so.time = std::max(0.05, std::min(o.finish_s, deadline - nowSec() + 1.0));
      so.nodes = o.finish_nodes;
      const double tf = nowSec();
      const XsearchResult X = xsearch(items, C, tot / C, so);
      Res.t_finish += nowSec() - tf;
      xsn = X.nodes;
      if (X.status != "found") { finishFailed.insert(rk); return false; }
      for (const auto &b : X.bins) {
        std::vector<int64_t> wb;
        for (const auto &it : b) for (int32_t t : it.types) wb.push_back(W[static_cast<size_t>(t)]);
        resBins.push_back(std::move(wb));
      }
    }
    // assemble: the input items by weight
    std::map<int64_t, std::vector<const XItem *>> pool;
    for (const auto &it : *input) pool[it.w].push_back(&it);
    std::vector<std::vector<XItem>> out;
    auto take = [&](const std::vector<int64_t> &b) {
      std::vector<XItem> bin;
      int64_t s = 0;
      for (int64_t w : b) {
        auto &v = pool[w];
        if (v.empty()) { std::fprintf(stderr, "FATAL backdoor: assembly, no item of weight %lld left\n", (long long) w); std::abort(); }
        bin.push_back(*v.back());
        v.pop_back();
        s += w;
      }
      if (s != C) { std::fprintf(stderr, "FATAL backdoor: a bin of load %lld (C %lld)\n", (long long) s, (long long) C); std::abort(); }
      out.push_back(std::move(bin));
    };
    for (const auto &lvl : pathBins) for (const auto &b : lvl) take(b);
    for (const auto &b : resBins) take(b);
    for (const auto &kv : pool)
      if (!kv.second.empty()) { std::fprintf(stderr, "FATAL backdoor: assembly, %zu items of weight %lld unused\n", kv.second.size(), (long long) kv.first); std::abort(); }
    if (static_cast<int64_t>(out.size()) != L) { std::fprintf(stderr, "FATAL backdoor: %zu bins, L %lld\n", out.size(), (long long) L); std::abort(); }
    ++Res.finish_found;
    Res.status = "found";
    Res.bins = std::move(out);
    Res.D.clear();
    for (size_t i = 0; i < W.size(); ++i) for (int32_t r = 0; r < S.d[i]; ++r) Res.D.push_back(W[i]);
    Res.ranks = pathRank;
    Res.scores = pathScore;
    Res.runner_up = pathRunner;
    Res.step_bins.clear();
    for (size_t i = 1; i < pathBins.size(); ++i) Res.step_bins.push_back(static_cast<long>(pathBins[i].size()));   // [0]: the base
    Res.depth = static_cast<long>(pathRank.size()) - 1;
    Res.resid = S.nR;
    Res.xs_nodes = xsn;
    return true;
  }

  // the rollout of a child: its score plus the greedy continuation (rollout_depth stalls); a continuation reaching |R| <= kernel tries the
  // finish (found: true, the result is set)
  bool rollout(const St &S0, Kid &q, int rank, long other) {
    ++Res.rollouts;
    const double tr = nowSec();
    const long ev0 = Res.evals;
    q.rolled = true;
    q.tot = q.p;
    std::shared_ptr<St> cur = stateOf(S0, q);
    size_t pushed = 0;
    bool found = false;
    if (cur) {
      pathBins.push_back(cur->bins); pathH.push_back(q.H); pathRank.push_back(rank); pathScore.push_back(q.p); pathRunner.push_back(other);
      ++pushed;
      for (int step = 0; step < o.rollout_depth; ++step) {
        if (cur->nR <= o.kernel || cur->nD >= o.maxD || expired()) break;
        long nsc = 0;
        std::vector<Kid> kk = expand(*cur, false, nsc);
        if (kk.empty() || kk[0].p == 0) break;
        auto nx = stateOf(*cur, kk[0]);
        if (!nx) break;
        q.tot += kk[0].p;
        pathBins.push_back(nx->bins); pathH.push_back(kk[0].H); pathRank.push_back(1); pathScore.push_back(kk[0].p);
        pathRunner.push_back(kk.size() > 1 ? kk[1].p : -1);
        ++pushed;
        cur = nx;
      }
      if (cur->nR <= o.kernel) found = finish(*cur);
    }
    if (!found)
      for (size_t i = 0; i < pushed; ++i) { pathBins.pop_back(); pathH.pop_back(); pathRank.pop_back(); pathScore.pop_back(); pathRunner.pop_back(); }
    Res.rollout_evals += Res.evals - ev0;
    Res.t_rollout += nowSec() - tr;
    return found;
  }

  std::string dstr(const St &S) const {
    std::string s;
    for (size_t i = 0; i < W.size(); ++i)
      if (S.d[i]) s += (s.empty() ? "" : ",") + std::to_string(W[i]) + (S.d[i] > 1 ? "x" + std::to_string(S.d[i]) : "");
    return "{" + s + "}";
  }

  static long bestOther(const std::vector<Kid> &kids, size_t i) {   // the best one-step score among the other children (-1: none)
    long b = -1;
    for (size_t j = 0; j < kids.size(); ++j) if (j != i) b = std::max(b, kids[j].p);
    return b;
  }
  // learn4.solve's rec
  bool rec(const St &S, int depth) {
    ++Res.nodes;
    if (S.nR <= o.kernel) return finish(S);
    if (S.nD >= o.maxD || expired()) return false;
    long nsc = 0;
    std::vector<Kid> kids = expand(S, depth == 0, nsc);
    if (o.rollout && !kids.empty()) {
      std::vector<size_t> sel;
      int singles = 0;
      for (size_t i = 0; i < kids.size(); ++i) {
        if (kids[i].p <= 0) break;
        if (static_cast<int>(i) < o.rollout_k) sel.push_back(i);
        else if (hsize(kids[i].H) == 1 && singles < o.rollout_singles) { sel.push_back(i); ++singles; }
      }
      for (size_t i : sel) {
        if (expired()) break;
        if (rollout(S, kids[i], static_cast<int>(i) + 1, bestOther(kids, i))) return true;   // a rollout packed the instance: its path is the result
      }
      std::stable_sort(kids.begin(), kids.end(), [](const Kid &a, const Kid &b) {
        if (a.rolled != b.rolled) return a.rolled;
        const long sa = a.rolled ? a.tot : a.p, sb = b.rolled ? b.tot : b.p;
        if (sa != sb) return sa > sb;
        if (a.p != b.p) return a.p > b.p;
        return hsize(a.H) < hsize(b.H);
      });
    }
    if (depth == 0) {   // the root candidates' rollout totals and ranks
      for (size_t i = 0; i < kids.size(); ++i)
        for (auto &rc : Res.root) {
          std::vector<int64_t> h;
          for (const auto &x : kids[i].H) for (int r = 0; r < x.second; ++r) h.push_back(x.first);
          if (rc.H == h) { rc.rollout = kids[i].rolled ? kids[i].tot : -1; rc.rank = static_cast<int>(i) + 1; }
        }
    }
    if (o.verbose) {
      std::string l = std::string(static_cast<size_t>(3 * depth), ' ') + "node depth " + std::to_string(depth) + " D " + dstr(S) + " resid " +
                      std::to_string(S.nR) + " cands " + std::to_string(nsc) + " best";
      for (size_t i = 0; i < kids.size() && i < 4; ++i)
        l += " " + hstr(kids[i].H) + ":" + std::to_string(kids[i].p) + (kids[i].rolled ? "/" + std::to_string(kids[i].tot) : "");
      char b[48];
      std::snprintf(b, sizeof b, " t %.2f", nowSec() - t0);
      Res.lines.push_back(l + b);
    }
    for (size_t i = 0; i < kids.size() && static_cast<int>(i) < o.beam; ++i) {
      if (kids[i].p == 0) break;
      auto st = stateOf(S, kids[i]);
      if (!st) continue;
      pathBins.push_back(st->bins); pathH.push_back(kids[i].H); pathRank.push_back(static_cast<int>(i) + 1);
      pathScore.push_back(kids[i].p); pathRunner.push_back(bestOther(kids, i));
      kids[i].st.reset();   // the child's state now lives in st only
      if (rec(*st, depth + 1)) return true;
      pathBins.pop_back(); pathH.pop_back(); pathRank.pop_back(); pathScore.pop_back(); pathRunner.pop_back();
      if (expired()) return false;
    }
    return false;
  }

  void setup(const std::vector<int64_t> &ws, int64_t c) {
    C = c;
    Hc = C / 2;
    std::set<int64_t> s(ws.begin(), ws.end());
    W.assign(s.begin(), s.end());
    ix.assign(static_cast<size_t>(C) + 1, -1);
    for (size_t i = 0; i < W.size(); ++i) ix[static_cast<size_t>(W[i])] = static_cast<int32_t>(i);
    large.clear();
    for (size_t i = W.size(); i-- > 0;) if (2 * W[i] > C) large.push_back(static_cast<int>(i));
  }
  St base(const std::vector<int64_t> &ws) {
    St S;
    S.r.assign(W.size(), 0);
    S.d.assign(W.size(), 0);
    for (int64_t w : ws) { ++S.r[static_cast<size_t>(idx(w))]; ++S.nR; }
    initCounts(S);
    return S;
  }
};

}  // namespace

BackdoorResult backdoorRun(const std::vector<XItem> &items, int64_t C, int64_t L, const BackdoorOptions &o) {
  BackdoorResult R;
  const double t0 = nowSec();
  __extension__ typedef __int128 i128;
  i128 tot = 0;
  std::vector<int64_t> ws;
  for (const auto &it : items) {
    if (it.w <= 0 || it.w > C) { R.status = "bad"; return R; }
    tot += it.w;
    ws.push_back(it.w);
  }
  if (C <= 0 || tot != static_cast<i128>(L) * C) { R.status = "bad"; return R; }
  if (C > (int64_t{1} << 24)) { R.status = "size"; return R; }
  Ctx X(R);
  X.o = o;
  X.t0 = t0;
  X.deadline = t0 + o.time;
  X.input = &items;
  X.L = L;
  X.setup(ws, C);
  St S = X.base(ws);
  const int rc = X.propagate(S);
  R.base_bins = static_cast<long>(S.bins.size());
  if (rc == 0) R.status = "rejected";
  else if (rc < 0) R.status = "limit";
  else {
    X.pathBins.push_back(S.bins);
    X.pathH.push_back(HSet());
    X.pathRank.push_back(0);
    X.pathScore.push_back(static_cast<long>(S.bins.size()));
    X.pathRunner.push_back(-1);
    // the base's own level is not a choice: drop it from the reported path (ranks / scores) after the search
    const bool found = X.rec(S, 0);
    if (found) {
      if (!R.ranks.empty()) { R.ranks.erase(R.ranks.begin()); R.scores.erase(R.scores.begin()); R.runner_up.erase(R.runner_up.begin()); }
      R.depth = static_cast<long>(R.ranks.size());
    } else {
      R.status = X.timeUp ? "limit" : "none";
    }
  }
  R.t = nowSec() - t0;
  return R;
}

bool backdoorCascade(const std::vector<int64_t> &items, const std::vector<int64_t> &D, int64_t C, const BackdoorOptions &o,
                     std::vector<std::vector<int64_t>> &bins, std::vector<int64_t> &residual, std::vector<int64_t> &exempt) {
  BackdoorResult R;
  Ctx X(R);
  X.o = o;
  X.t0 = nowSec();
  X.deadline = X.t0 + (o.time > 0 ? o.time : 1e9);
  X.setup(items, C);
  St S = X.base(items);
  HSet H;
  for (int64_t w : D) H = hunion(H, w, hget(H, w) + 1);
  X.reserve(S, H);
  std::set<int64_t> exAll;
  int rc = 1;
  for (;;) {   // propagate, keeping the exempt weights
    std::set<int64_t> ex;
    rc = X.fastCascade(S, o.maxexempt - static_cast<long>(exAll.size()), ex);
    exAll.insert(ex.begin(), ex.end());
    if (rc <= 0 || S.nR <= o.kernel) break;
    if (!X.stall(S)) break;
  }
  bins = S.bins;
  residual.clear();
  for (size_t i = 0; i < X.W.size(); ++i) for (int32_t r = 0; r < S.r[i]; ++r) residual.push_back(X.W[i]);
  exempt.assign(exAll.begin(), exAll.end());
  return rc != 0;
}

}  // namespace lbp::bp
