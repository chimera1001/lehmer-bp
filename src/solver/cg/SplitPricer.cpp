// SplitPricer.cpp — see SplitPricer.h.
#include "lbp/SplitPricer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace lbp::cg {
namespace {

double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Values of reachable DP states lie in (-2^59, 2^59) (the scale is chosen so); unreachable states start at kNeg and stay
// below kReach (a chain of chunks from an unreachable load is a set of items of weight <= c + 7, worth less than 2^59 + ε)
constexpr int64_t kNeg = INT64_MIN / 2;
constexpr int64_t kReach = INT64_MIN / 4;
constexpr long double kTwo59 = 576460752303423488.0L;   // 2^59

enum Kind { kPos, kNegT, kApart, kTogether, kCntPos, kCntNeg };

}  // namespace

SplitPricer::SplitPricer(const Instance &in, const PricerOptions &o, const std::vector<int64_t> &cap, const std::vector<PairRow> &pairs,
                         const std::vector<int64_t> &demand, const std::vector<SrRow> &cuts, int64_t M1, int kBest, long long nodeCap)
    : in_(in), o_(o), cap_(cap), dem_(demand), pairs_(pairs), cuts_(cuts), M1_(M1), kBest_(std::max(1, kBest)), nodeCap_(nodeCap) {
  nmax_ = in.nMax();
  const size_t n = in.n();
  cap_.resize(n, 0);
  for (size_t i = 0; i < n; ++i) {
    cap_[i] = std::max<int64_t>(0, std::min(cap_[i], in.c / in.w[i]));
    if (in.w[i] > M1_) cap_[i] = 0;
  }
  for (const auto &pr : pairs_)   // count row z_ik <= 0 (hard): no pattern with a_i >= k (NodePricer)
    if (pr.k > 0 && pr.sense == 'L' && pr.rhs <= 1e-9) cap_[static_cast<size_t>(pr.i)] = std::min<int64_t>(cap_[static_cast<size_t>(pr.i)], std::max(0, pr.k - 1));
  dem_.resize(n, 0);
}

double SplitPricer::reducedCost(const std::vector<int32_t> &a, const std::vector<double> &y) const {
  const size_t n = in_.n(), m = pairs_.size();
  double v = 0;
  for (size_t i = 0; i < n; ++i) v += a[i] * y[i];
  for (size_t r = 0; r < m; ++r)
    if (rowHits(pairs_[r], a)) v += y[n + r];
  for (size_t k = 0; k < cuts_.size(); ++k) v += y[n + m + k] * static_cast<double>(srCoef(cuts_[k], a));
  return 1.0 - v;
}

ExactInfo SplitPricer::exact(const std::vector<double> &q, const std::vector<double> &y, std::vector<Candidate> &out) {
  lastFb_.clear();
  return solve(q, y, out, 0);
}

ExactInfo SplitPricer::exactFull(const std::vector<double> &q, const std::vector<double> &y, std::vector<Candidate> &out, int force) {
  const double t0 = nowSec();
  ++st_.fb_calls;
  const ExactInfo E = solve(q, y, out, force == 1 ? 2 : force == 2 ? 3 : 1);
  st_.t_fb += nowSec() - t0;
  return E;
}

// mode 0: the capped enumeration; 1: exact (the K-DP when small enough, else the uncapped B&B); 2: the K-DP; 3: the uncapped B&B
ExactInfo SplitPricer::solve(const std::vector<double> &q, const std::vector<double> &y, std::vector<Candidate> &out, int mode) {
  const double t0 = nowSec();
  ++st_.calls;
  ExactInfo E;
  const size_t n = in_.n(), m = pairs_.size(), nc = cuts_.size();
  lastArg_.clear();
  lastCols_.clear();
  lastCapped_ = false;
  // ---- effective caps: a together-or-neither rule with one side at cap 0 forces the other side to 0 (fixpoint)
  std::vector<int64_t> cap = cap_;
  auto together = [&](const PairRow &pr) {
    return pr.k == 0 && pr.sense == 'G' && pr.rhs >= 1 - 1e-9 && dem_[static_cast<size_t>(pr.i)] == 1 && dem_[static_cast<size_t>(pr.j)] == 1;
  };
  for (bool changed = true; changed;) {
    changed = false;
    for (const auto &pr : pairs_) {
      if (!together(pr)) continue;
      const size_t i = static_cast<size_t>(pr.i), j = static_cast<size_t>(pr.j);
      if (cap[i] == 0 && cap[j] > 0) { cap[j] = 0; changed = true; }
      if (cap[j] == 0 && cap[i] > 0) { cap[i] = 0; changed = true; }
    }
  }
  // ---- the rows with a term (NodePricer's classification) and the cuts with a dual
  struct Row { int i, j, k; Kind kind; double s; int64_t r; int dd; };
  std::vector<Row> rows;
  for (size_t r = 0; r < m; ++r) {
    const PairRow &pr = pairs_[r];
    const size_t i = static_cast<size_t>(pr.i), j = static_cast<size_t>(pr.j);
    const double s = q[n + r];
    if (pr.k > 0) {
      if (cap[i] < pr.k || s == 0) continue;
      rows.push_back({pr.i, pr.i, pr.k, s > 0 ? kCntPos : kCntNeg, s, 0, 0});
      continue;
    }
    if (together(pr)) {
      if (cap[i] == 0 && cap[j] == 0) continue;   // both excluded: satisfied, no term
      rows.push_back({pr.i, pr.j, 0, kTogether, s, 0, 0});
      continue;
    }
    if (cap[i] <= 0 || cap[j] <= 0) continue;
    if (pr.sense == 'L' && pr.rhs <= 1e-9) { rows.push_back({pr.i, pr.j, 0, kApart, 0.0, 0, 0}); continue; }
    if (s == 0) continue;
    rows.push_back({pr.i, pr.j, 0, s > 0 ? kPos : kNegT, s, 0, 0});
  }
  // rank-1 cuts floor(Σ u_i a_i), u_i = m_i / q (SrRow); the running sum Σ m_i a_i and its floor by q
  struct Cut { const SrRow *row; double s; int64_t g; int64_t coefMax; int q; int rbits; };
  std::vector<Cut> cut;
  int64_t errCuts = 0;
  for (size_t k = 0; k < nc; ++k) {
    const double s = q[n + m + k];
    const int64_t cm = srFloor(cuts_[k], cap);
    if (s == 0 || cm == 0) continue;   // coefficient 0 on every pattern of this node
    int rb = 0;
    while ((1 << rb) < cuts_[k].q) ++rb;   // bits of the residue mod q (K-DP state)
    cut.push_back({&cuts_[k], s, 0, cm, cuts_[k].q, rb});
    errCuts += cm;
  }
  // ---- K and R
  std::vector<int> posK(n, -1), K;
  auto mark = [&](int t) { if (cap[static_cast<size_t>(t)] > 0) posK[static_cast<size_t>(t)] = 1; };
  for (const auto &r : rows) { mark(r.i); mark(r.j); }
  for (const auto &c : cut)
    for (int t : c.row->S) mark(t);
  for (size_t i = 0; i < n; ++i)
    if (posK[i] > 0) { posK[i] = static_cast<int>(K.size()); K.push_back(static_cast<int>(i)); }
  const size_t mK = K.size();
  lastK_ = static_cast<int>(mK);
  lastKt_ = K;
  st_.max_K = std::max(st_.max_K, static_cast<int>(mK));
  st_.sum_K += static_cast<double>(mK);
  {
    long double prod = 1;
    for (int t : K) prod *= static_cast<long double>(cap[static_cast<size_t>(t)] + 1);
    if (prod > 4e6L) ++st_.big_K;
  }
  // ---- scale: every pattern value below 2^59
  bool clipped = false;
  long double qmax = 0;
  for (size_t i = 0; i < n; ++i) {
    if (cap[i] <= 0) continue;
    clipped |= std::fabs(q[i]) > 1024.0;
    qmax = std::max(qmax, static_cast<long double>(std::fabs(q[i])));
  }
  long double mag = static_cast<long double>(nmax_) * qmax + 1;
  for (const auto &r : rows) mag += std::fabs(r.s);
  for (const auto &c : cut) mag += std::fabs(c.s) * static_cast<long double>(c.coefMax);
  int b = 52;
  while (b > 0 && std::ldexp(mag, b) >= kTwo59) --b;
  lastBits_ = b;
  st_.min_bits = std::min(st_.min_bits, b);
  std::vector<int64_t> p(n, 0);
  for (size_t i = 0; i < n; ++i)
    if (cap[i] > 0) p[i] = static_cast<int64_t>(std::floor(std::ldexp(static_cast<long double>(q[i]), b)));
  for (auto &r : rows) r.r = static_cast<int64_t>(std::floor(std::ldexp(static_cast<long double>(r.s), b)));
  for (auto &c : cut) c.g = static_cast<int64_t>(std::floor(std::ldexp(static_cast<long double>(c.s), b)));
  const int64_t err = nmax_ + static_cast<int64_t>(rows.size()) + errCuts;

  // ---- B(l): the exact-load DP over R (binary splitting, choice bits)
  const double td = nowSec();
  struct Chunk { int t; int32_t k; int64_t W, P; };
  std::vector<Chunk> ch;
  for (size_t i = 0; i < n; ++i) {
    if (posK[i] >= 0 || cap[i] <= 0) continue;
    int64_t left = cap[i];
    for (int64_t k = 1; left > 0; k *= 2) {
      const int64_t t = std::min(k, left);
      ch.push_back({static_cast<int>(i), static_cast<int32_t>(t), t * in_.w[i], t * p[i]});
      left -= t;
    }
  }
  const int64_t M1 = M1_;
  const int64_t nb = (M1 + 1 + 7) / 8;              // blocks of 8 loads
  Bbuf_.assign(static_cast<size_t>(8 + nb * 8 + 8), kNeg);
  int64_t *B = Bbuf_.data() + 8;
  B[0] = 0;
  bits_.resize(static_cast<size_t>(nb) * ch.size());
  for (size_t j = 0; j < ch.size(); ++j) {
    const int64_t W = ch[j].W, P = ch[j].P;
    uint8_t *bj = bits_.data() + j * static_cast<size_t>(nb);
    const int64_t low = W / 8;                       // the block holding load W
    std::memset(bj, 0, static_cast<size_t>(low));
#if defined(__AVX512F__)
    const __m512i Pv = _mm512_set1_epi64(P);
    for (int64_t blk = nb - 1; blk >= low; --blk) {
      const int64_t b0 = blk * 8;
      const __m512i cur = _mm512_loadu_si512(reinterpret_cast<const void *>(B + b0));
      const __m512i src = _mm512_loadu_si512(reinterpret_cast<const void *>(B + b0 - W));
      const __m512i v = _mm512_add_epi64(src, Pv);
      __mmask8 mk = _mm512_cmpgt_epi64_mask(v, cur);
      if (blk == low) mk = static_cast<__mmask8>(mk & static_cast<__mmask8>(0xFFu << (W - b0)));
      _mm512_storeu_si512(reinterpret_cast<void *>(B + b0), _mm512_mask_blend_epi64(mk, cur, v));
      bj[blk] = static_cast<uint8_t>(mk);
    }
#else
    std::memset(bj + low, 0, static_cast<size_t>(nb - low));
    for (int64_t l = nb * 8 - 1; l >= W; --l) {
      const int64_t v = B[l - W] + P;
      if (v > B[l]) { B[l] = v; bj[l >> 3] = static_cast<uint8_t>(bj[l >> 3] | (1u << (l & 7))); }
    }
#endif
  }
  st_.dp_chunks += static_cast<long long>(ch.size());
  auto complete = [&](int64_t l, std::vector<int32_t> &a) {   // the R part of load l (B(l) reachable)
    for (size_t j = ch.size(); j-- > 0;)
      if ((bits_[j * static_cast<size_t>(nb) + static_cast<size_t>(l >> 3)] >> (l & 7)) & 1u) { a[static_cast<size_t>(ch[j].t)] += ch[j].k; l -= ch[j].W; }
    return l == 0;
  };
  st_.t_dp += nowSec() - td;

  // ---- the K enumeration
  const double tn = nowSec();
  // H[d]: exact-load tables of the K types d .. mK-1 on top of B (items and positive count steps), H[mK] = B
  std::vector<std::vector<const Row *>> cntOf(mK), rowsAt(mK);
  std::vector<std::vector<std::pair<size_t, int>>> cutsOf(mK);   // (cut, multiplier m_t of the depth's type)
  for (auto &r : rows) {   // every row's types are in K (caps > 0 after the fixpoint); a pair row is decided at its later type
    if (r.kind == kCntPos || r.kind == kCntNeg) { cntOf[static_cast<size_t>(posK[static_cast<size_t>(r.i)])].push_back(&r); continue; }
    r.dd = std::max(posK[static_cast<size_t>(r.i)], posK[static_cast<size_t>(r.j)]);
    rowsAt[static_cast<size_t>(r.dd)].push_back(&r);
  }
  for (size_t k = 0; k < cut.size(); ++k)
    for (size_t e = 0; e < cut[k].row->S.size(); ++e) {
      const int t = cut[k].row->S[e];
      if (posK[static_cast<size_t>(t)] >= 0) cutsOf[static_cast<size_t>(posK[static_cast<size_t>(t)])].emplace_back(k, cut[k].row->mult(e));
    }
  std::vector<int64_t> posRest(mK + 1, 0);   // Σ max(0, r) over the pair rows decided at depth >= d, + positive cut duals
  for (const auto &r : rows)
    if ((r.kind == kPos || r.kind == kTogether) && r.r > 0) for (int d = 0; d <= r.dd; ++d) posRest[static_cast<size_t>(d)] += r.r;
  for (size_t k = 0; k < cut.size(); ++k) {
    if (cut[k].g <= 0) continue;
    int last = -1;
    for (int t : cut[k].row->S) last = std::max(last, posK[static_cast<size_t>(t)]);
    for (int d = 0; d <= last; ++d) posRest[static_cast<size_t>(d)] += cut[k].g * cut[k].coefMax;
  }
  struct Leaf { int64_t v, L; std::vector<int32_t> aK; };
  std::vector<Leaf> top;                    // the k best leaves, decreasing value (ties: first found)
  bool useKdp = false, kdpFailed = false;
  if (mode != 0) {   // the open rules and cuts between the K layers
    std::vector<int> rLo(rows.size(), -1), cFirst(cut.size(), INT32_MAX), cLast(cut.size(), -1);
    for (size_t r = 0; r < rows.size(); ++r)
      if (rows[r].kind != kCntPos && rows[r].kind != kCntNeg) rLo[r] = std::min(posK[static_cast<size_t>(rows[r].i)], posK[static_cast<size_t>(rows[r].j)]);
    for (size_t c = 0; c < cut.size(); ++c)
      for (int t : cut[c].row->S) {
        const int q2 = posK[static_cast<size_t>(t)];
        if (q2 < 0) continue;
        cFirst[c] = std::min(cFirst[c], q2);
        cLast[c] = std::max(cLast[c], q2);
      }
    std::vector<std::vector<int>> rowBit(mK + 1, std::vector<int>(rows.size(), -1)), cutBit(mK + 1, std::vector<int>(cut.size(), -1));
    std::vector<int> nbits(mK + 1, 0);
    long double states = 0;
    for (size_t d = 0; d <= mK; ++d) {   // layer d: the types 0 .. d-1 decided
      for (size_t r = 0; r < rows.size(); ++r)
        if (rLo[r] >= 0 && rLo[r] < static_cast<int>(d) && rows[r].dd >= static_cast<int>(d)) rowBit[d][r] = nbits[d]++;
      for (size_t c = 0; c < cut.size(); ++c)
        if (cFirst[c] < static_cast<int>(d) && cLast[c] >= static_cast<int>(d)) { cutBit[d][c] = nbits[d]; nbits[d] += cut[c].rbits; }
      states += static_cast<long double>(M1 + 1) * std::ldexp(1.0L, std::min(nbits[d], 60));
    }
    st_.kdp_states = static_cast<double>(states);
    useKdp = mode == 2 || (mode == 1 && states <= 4e6L);
    if (useKdp && states > 2e8L) useKdp = false;   // a forced K-DP that cannot be stored: the B&B
    if (useKdp) {
      ++st_.fb_kdp;
      lastFb_ = "kdp";
      std::vector<std::vector<uint32_t>> bp(mK + 1);
      std::vector<std::vector<int16_t>> bk(mK + 1);
      std::vector<int64_t> cur(static_cast<size_t>(M1 + 1) << nbits[0], kNeg), nxt;
      cur[0] = 0;
      std::vector<int> newPar(cut.size(), 0);
      for (size_t d = 0; d < mK && !kdpFailed; ++d) {
        if (o_.deadline > 0 && steadyNow() > o_.deadline) { kdpFailed = true; break; }
        const size_t t = static_cast<size_t>(K[d]);
        const int64_t w = in_.w[t];
        const int nb0 = nbits[d], nb1 = nbits[d + 1];
        const size_t S1 = static_cast<size_t>(M1 + 1) << nb1;
        nxt.assign(S1, kNeg);
        bp[d + 1].assign(S1, UINT32_MAX);
        bk[d + 1].assign(S1, 0);
        const uint64_t mask0 = (uint64_t{1} << nb0) - 1;
        for (size_t idx = 0; idx < cur.size(); ++idx) {
          const int64_t v = cur[idx];
          if (v <= kReach) continue;
          const int64_t L = static_cast<int64_t>(idx >> nb0);
          const uint64_t bits = static_cast<uint64_t>(idx) & mask0;
          const int64_t kmax = std::min<int64_t>(cap[t], (M1 - L) / w);
          for (int64_t k = 0; k <= kmax; ++k) {
            int64_t V2 = v + k * p[t];
            for (const Row *r : cntOf[d]) if (k >= r->k) V2 += r->r;
            bool ok = true;
            for (const Row *r : rowsAt[d]) {
              const size_t ri = static_cast<size_t>(r - rows.data());
              const bool other = (bits >> rowBit[d][ri]) & 1u, mine = k > 0;
              switch (r->kind) {
                case kApart: if (other && mine) ok = false; break;
                case kTogether: if (other != mine) ok = false; else if (mine) V2 += r->r; break;
                case kPos: case kNegT: if (other && mine) V2 += r->r; break;
                default: break;
              }
              if (!ok) break;
            }
            if (!ok) continue;
            for (const auto &cm : cutsOf[d]) {   // residue r = Σ m a mod q so far: floor((r + m k) / q) more units
              const size_t c = cm.first;
              const int64_t rmask = (int64_t{1} << cut[c].rbits) - 1;
              const int64_t par = cutBit[d][c] >= 0 ? static_cast<int64_t>((bits >> cutBit[d][c]) & static_cast<uint64_t>(rmask)) : 0;
              V2 += cut[c].g * ((par + cm.second * k) / cut[c].q);
              newPar[c] = static_cast<int>((par + cm.second * k) % cut[c].q);
            }
            uint64_t nbv = 0;
            for (size_t r = 0; r < rows.size(); ++r) {
              const int b1 = rowBit[d + 1][r];
              if (b1 < 0) continue;
              const bool bit = rowBit[d][r] >= 0 ? ((bits >> rowBit[d][r]) & 1u) : k > 0;   // opens at d: this type is its first
              if (bit) nbv |= uint64_t{1} << b1;
            }
            for (size_t c = 0; c < cut.size(); ++c) {
              const int b1 = cutBit[d + 1][c];
              if (b1 < 0) continue;
              bool here = false;
              for (const auto &cm : cutsOf[d]) here |= cm.first == c;
              const uint64_t rmask = (uint64_t{1} << cut[c].rbits) - 1;
              const uint64_t par = here ? static_cast<uint64_t>(newPar[c]) : cutBit[d][c] >= 0 ? ((bits >> cutBit[d][c]) & rmask) : 0;
              nbv |= par << b1;
            }
            const size_t idx2 = (static_cast<size_t>(L + k * w) << nb1) | static_cast<size_t>(nbv);
            if (V2 > nxt[idx2]) { nxt[idx2] = V2; bp[d + 1][idx2] = static_cast<uint32_t>(idx); bk[d + 1][idx2] = static_cast<int16_t>(k); }
          }
        }
        cur.swap(nxt);
      }
      if (!kdpFailed) {
        int64_t best = INT64_MIN;
        size_t bi = 0;
        for (size_t idx = 0; idx < cur.size(); ++idx) {   // layer mK: no open bits, idx = L
          if (cur[idx] <= kReach || B[M1 - static_cast<int64_t>(idx)] <= kReach) continue;
          const int64_t tot = cur[idx] + B[M1 - static_cast<int64_t>(idx)];
          if (tot > best) { best = tot; bi = idx; }
        }
        if (best != INT64_MIN) {
          Leaf f{best, static_cast<int64_t>(bi), std::vector<int32_t>(mK, 0)};
          size_t idx = bi;
          for (size_t d = mK; d-- > 0;) { f.aK[d] = bk[d + 1][idx]; idx = bp[d + 1][idx]; }
          top.push_back(std::move(f));
        }
      } else {
        ++st_.fb_timeout;
      }
    } else {
      ++st_.fb_bb;
      lastFb_ = "bb";
    }
  }
  if (H_.size() < mK) H_.resize(mK);
  std::vector<const int64_t *> Hp(mK + 1);
  Hp[mK] = B;
  for (size_t d = mK; !useKdp && d-- > 0;) {
    const size_t t = static_cast<size_t>(K[d]);
    auto &Hd = H_[d];
    Hd.assign(static_cast<size_t>(M1 + 1), kNeg);
    const int64_t *Hn = Hp[d + 1];
    std::vector<int64_t> add(static_cast<size_t>(cap[t] + 1), 0);
    for (int64_t k = 1; k <= cap[t]; ++k) {
      add[static_cast<size_t>(k)] = k * p[t];
      for (const Row *r : cntOf[d])
        if (r->kind == kCntPos && k >= r->k) add[static_cast<size_t>(k)] += r->r;
    }
    const int64_t w = in_.w[t];
    for (int64_t l = 0; l <= M1; ++l) {
      int64_t best = Hn[l] > kReach ? Hn[l] : kNeg;
      for (int64_t k = 1; k <= cap[t] && k * w <= l; ++k) {
        const int64_t v = Hn[l - k * w];
        if (v > kReach) best = std::max(best, v + add[static_cast<size_t>(k)]);
      }
      Hd[static_cast<size_t>(l)] = best;
    }
    Hp[d] = Hd.data();
  }
  std::vector<int32_t> aK(mK, 0);
  std::vector<int64_t> cs(cut.size(), 0);   // the cuts' running sums Σ_{i∈S} a_i
  long long nodes = 0, leaves = 0;
  bool capped = false;
  int64_t nuOpen = INT64_MIN;               // the bounds of the subtrees left unexplored at the cap
  const size_t kB = static_cast<size_t>(kBest_);
  struct Dfs {
    const SplitPricer &S;
    const std::vector<int> &K;
    const std::vector<int64_t> &cap, &p, &posRest;
    const std::vector<const int64_t *> &Hp;
    const std::vector<std::vector<const Row *>> &cntOf, &rowsAt;
    const std::vector<std::vector<std::pair<size_t, int>>> &cutsOf;
    std::vector<Cut> &cut;
    const std::vector<int> &posK;
    std::vector<int32_t> &aK;
    std::vector<int64_t> &cs;
    std::vector<Leaf> &top;
    long long &nodes, &leaves;
    bool &capped;
    int64_t &nuOpen;
    size_t kB;
    long long cap_nodes;
    double deadline;
    int64_t M1;
    const int64_t *B;
    size_t mK;
    int64_t thr() const { return top.size() < kB ? INT64_MIN : top.back().v; }
    int32_t countOf(int t) const { const int q = posK[static_cast<size_t>(t)]; return q < 0 ? 0 : aK[static_cast<size_t>(q)]; }
    void leaf(int64_t L, int64_t V) {
      ++leaves;
      const int64_t bl = B[M1 - L];
      if (bl <= kReach) return;
      const int64_t tot = V + bl;
      if (top.size() >= kB && tot <= top.back().v) return;
      Leaf f{tot, L, aK};
      auto it = std::upper_bound(top.begin(), top.end(), tot, [](int64_t v, const Leaf &x) { return v > x.v; });
      top.insert(it, std::move(f));
      if (top.size() > kB) top.pop_back();
    }
    void go(size_t d, int64_t L, int64_t V) {
      if (d == mK) { leaf(L, V); return; }
      const int t = K[d];
      const int64_t w = S.in_.w[static_cast<size_t>(t)];
      const int64_t kmax = std::min<int64_t>(cap[static_cast<size_t>(t)], (M1 - L) / w);
      for (int64_t k = kmax; k >= 0; --k) {
        const int64_t L2 = L + k * w;
        int64_t V2 = V + k * p[static_cast<size_t>(t)];
        for (const Row *r : cntOf[d]) if (k >= r->k) V2 += r->r;
        bool ok = true;
        aK[d] = static_cast<int32_t>(k);
        for (const Row *r : rowsAt[d]) {
          const bool hi = countOf(r->i) > 0, hj = countOf(r->j) > 0;
          switch (r->kind) {
            case kApart: if (hi && hj) ok = false; break;
            case kTogether: if (hi != hj) ok = false; else if (hi) V2 += r->r; break;
            case kPos: case kNegT: if (hi && hj) V2 += r->r; break;
            default: break;
          }
          if (!ok) break;
        }
        if (!ok) continue;
        for (const auto &cm : cutsOf[d]) V2 += cut[cm.first].g * ((cs[cm.first] + cm.second * k) / cut[cm.first].q - cs[cm.first] / cut[cm.first].q);
        const int64_t h = Hp[d + 1][M1 - L2];
        if (h <= kReach) continue;   // no completion of exact load
        const int64_t bound = V2 + posRest[d + 1] + h;
        if (capped) { nuOpen = std::max(nuOpen, bound); continue; }
        if (top.size() >= kB && bound <= thr()) continue;
        if (++nodes > cap_nodes || (deadline > 0 && (nodes & 4095) == 0 && steadyNow() > deadline)) { capped = true; nuOpen = std::max(nuOpen, bound); continue; }
        for (const auto &cm : cutsOf[d]) cs[cm.first] += cm.second * k;
        go(d + 1, L2, V2);
        for (const auto &cm : cutsOf[d]) cs[cm.first] -= cm.second * k;
      }
      aK[d] = 0;
    }
  } dfs{*this, K, cap, p, posRest, Hp, cntOf, rowsAt, cutsOf, cut, posK, aK, cs, top, nodes, leaves, capped, nuOpen, kB,
         mode == 0 ? nodeCap_ : INT64_MAX, mode == 0 ? 0.0 : o_.deadline, M1, B, mK};
  if (!useKdp) dfs.go(0, 0, 0);
  st_.nodes += nodes;
  st_.leaves += leaves;
  st_.t_enum += nowSec() - tn;
  lastCapped_ = capped;
  if (capped) ++st_.capped;
  if (capped && mode != 0) ++st_.fb_timeout;   // an exact B&B stopped at the deadline (still a valid bound)

  // ---- columns and the certificate
  int nLeafCols = 0;
  for (size_t f = 0; f < top.size(); ++f) {
    std::vector<int32_t> a(n, 0);
    for (size_t d = 0; d < mK; ++d) a[static_cast<size_t>(K[d])] = top[f].aK[d];
    if (!complete(M1 - top[f].L, a)) {
      std::fprintf(stderr, "FATAL split pricer: completion of load %lld failed\n", (long long) (M1 - top[f].L));
      std::abort();
    }
#ifndef NDEBUG
    {   // the leaf's value is the scaled value of its pattern
      int64_t v = 0, load = 0;
      for (size_t i = 0; i < n; ++i) { v += a[i] * p[i]; load += a[i] * in_.w[i]; }
      for (const auto &r : rows) {
        const bool hi = a[static_cast<size_t>(r.i)] > 0, hj = a[static_cast<size_t>(r.j)] > 0;
        if (r.kind == kCntPos || r.kind == kCntNeg) { if (a[static_cast<size_t>(r.i)] >= r.k) v += r.r; }
        else if (r.kind != kApart && hi && hj) v += r.r;
      }
      for (const auto &c : cut) v += c.g * srCoef(*c.row, a);
      if (v != top[f].v || load != M1) {
        std::fprintf(stderr, "FATAL split pricer: leaf value %lld vs pattern %lld (load %lld, M1 %lld)\n", (long long) top[f].v, (long long) v,
                     (long long) load, (long long) M1);
        std::abort();
      }
    }
#endif
    const double rc = reducedCost(a, y);
    if (rc < -o_.eps) { out.push_back({a, rc, kExact}); ++st_.cols; ++nLeafCols; }
    if (f == 0) lastArg_ = a;
    lastCols_.push_back(std::move(a));
  }
  // (K1): chunk-best R completions of the best leaves (F_j(l) = the B table after chunks 0.. j-1: row j' of the choice bits at
  // load l is set iff chunk j' improved B[l], so backtracking rows j-1 .. 0 recovers it; reachable iff the walk ends at load 0)
  if (o_.price_k > 1 && nLeafCols < o_.price_k && !top.empty()) {
    struct Alt { int64_t v; size_t f, j; };
    std::vector<Alt> alt;
    const int64_t thrV = (int64_t{1} << b) - err;   // may improve at q: scaled value + err > 2^b
    auto bit = [&](size_t q2, int64_t l) { return (bits_[q2 * static_cast<size_t>(nb) + static_cast<size_t>(l >> 3)] >> (l & 7)) & 1u; };
    for (size_t f = 0; f < top.size() && f < 4; ++f) {
      const int64_t l0 = M1 - top[f].L;
      const int64_t vK = top[f].v - B[l0];
      for (size_t j = 0; j < ch.size(); ++j) {
        if (ch[j].W > l0) continue;
        int64_t l = l0 - ch[j].W, v = vK + ch[j].P;
        for (size_t q2 = j; q2-- > 0;)
          if (bit(q2, l)) { v += ch[q2].P; l -= ch[q2].W; }
        if (l == 0 && v > thrV) alt.push_back({v, f, j});
      }
    }
    std::stable_sort(alt.begin(), alt.end(), [](const Alt &x, const Alt &z) { return x.v > z.v; });
    std::vector<std::vector<int32_t>> seen;
    for (const auto &c : lastCols_) seen.push_back(c);
    int got = nLeafCols;
    for (const auto &al : alt) {
      if (got >= o_.price_k) break;
      std::vector<int32_t> a(n, 0);
      for (size_t d = 0; d < mK; ++d) a[static_cast<size_t>(K[d])] = top[al.f].aK[d];
      a[static_cast<size_t>(ch[al.j].t)] += ch[al.j].k;
      int64_t l = M1 - top[al.f].L - ch[al.j].W;
      for (size_t q2 = al.j; q2-- > 0;)
        if (bit(q2, l)) { a[static_cast<size_t>(ch[q2].t)] += ch[q2].k; l -= ch[q2].W; }
      bool dup = false;
      for (const auto &s2 : seen) if (s2 == a) { dup = true; break; }
      if (dup) continue;
      {   // a full pattern within the caps
        int64_t load = 0;
        bool ok = l == 0;
        for (size_t i = 0; i < n; ++i) { ok &= a[i] >= 0 && a[i] <= cap[i]; load += a[i] * in_.w[i]; }
        if (!ok || load != M1) {
          std::fprintf(stderr, "FATAL split pricer: k-best completion invalid (load %lld, M1 %lld)\n", (long long) load, (long long) M1);
          std::abort();
        }
      }
      const double rc = reducedCost(a, y);
      seen.push_back(a);
      if (!(rc < -o_.eps)) continue;
      out.push_back({a, rc, kKbest});
      ++st_.cols;
      ++st_.kbest_offered;
      ++got;
    }
  }
  E.ok = !clipped && !kdpFailed;   // a K-DP stopped at the deadline gives no bound
  if (!top.empty() || capped) {
    const int64_t best = top.empty() ? nuOpen : capped ? std::max(top.front().v, nuOpen) : top.front().v;
    lastBest_ = top.empty() ? INT64_MIN : top.front().v;
    const long double v = std::ldexp(static_cast<long double>(best) + static_cast<long double>(err), -b) - 1.0L;
    double nb2 = static_cast<double>(v);
    if (static_cast<long double>(nb2) < v) nb2 = std::nextafter(nb2, std::numeric_limits<double>::infinity());
    E.nuBar = nb2;
    E.Pstar = best;
  } else {   // no full pattern at this node: the empty pattern (as NodePricer)
    lastBest_ = INT64_MIN;
    E.nuBar = -1.0;
  }
  st_.t += nowSec() - t0;
  if (!cut.empty()) st_.t_cuts += nowSec() - t0;
  ++st_.khist[std::min<size_t>(64, mK)];
  return E;
}

}  // namespace lbp::cg
