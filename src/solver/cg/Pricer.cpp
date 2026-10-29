// Pricer.cpp — see Pricer.h.
#include "lbp/Pricer.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>

#include "lbp/KernelCheck.h"
#include "lbp/Kernels.h"

namespace lbp::cg {
namespace {

__extension__ typedef __int128 i128;

// window DP (signed profits, equality rows): |q_i| up to 2^20 (big-M phase duals of the
// full-pattern master reach 10 UB); the DP refuses (overflow) when sum |p| m exceeds 2^61
constexpr double kSignedClip = 1048576.0;

double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double rcOf(const std::vector<int32_t> &a, const std::vector<double> &pi) {
  double v = 0;
  for (size_t i = 0; i < a.size(); ++i) v += a[i] * pi[i];
  return 1.0 - v;
}

}  // namespace

Pricer::Pricer(const Instance &in, const PricerOptions &o) : in_(in), o_(o) {
  small_ = requiredKsConfig(in) == KsConfig::Small;
  nmax_ = in.nMax();
  mcap_.resize(in.n());
  for (size_t i = 0; i < in.n(); ++i) mcap_[i] = std::min(in.d[i], in.c / in.w[i]);
}

std::vector<int64_t> Pricer::scaled(const std::vector<double> &q, int bits) const {
  std::vector<int64_t> p(in_.n());
  for (size_t i = 0; i < in_.n(); ++i) {
    double v = std::max(0.0, std::min(q[i], 1024.0));   // duals above 2^10 cannot occur with the slack costs used
    p[i] = static_cast<int64_t>(std::floor(std::ldexp(v, bits)));
  }
  return p;
}

std::vector<int64_t> Pricer::scaledSigned(const std::vector<double> &q, int bits) const {
  std::vector<int64_t> p(in_.n());
  for (size_t i = 0; i < in_.n(); ++i) {
    double v = std::max(-kSignedClip, std::min(q[i], kSignedClip));
    p[i] = static_cast<int64_t>(std::floor(std::ldexp(v, bits)));
  }
  return p;
}

void Pricer::heuristic(const std::vector<double> &q, const std::vector<double> &pi, std::vector<Candidate> &out) {
  const double t0 = nowSec();
  ++st_.heuristic_rounds;
  const int bits = o_.coarse_bits > 0 ? o_.coarse_bits : o_.cert_bits;
  const std::vector<int64_t> p = scaled(q, bits);
  const int n = static_cast<int>(in_.n());
  // task t = 0: all types; t = q (1..Q): types with w <= c / (q + 1)
  const int ntask = (o_.combo ? 1 : 0) + (o_.sectors ? o_.Q : 0);
  std::vector<std::vector<Candidate>> res(static_cast<size_t>(ntask));
  std::vector<int> capped(static_cast<size_t>(ntask), 0);
  auto run = [&](int t) {
    const int sector = o_.combo ? t : t + 1;   // 0 = full
    std::vector<int> ids;
    for (int i = 0; i < n; ++i)
      if (p[static_cast<size_t>(i)] > 0 && (sector == 0 || in_.w[static_cast<size_t>(i)] * (sector + 1) <= in_.c)) ids.push_back(i);
    if (ids.empty()) return;
    std::vector<int64_t> pp(ids.size()), ww(ids.size());
    for (size_t k = 0; k < ids.size(); ++k) { pp[k] = p[static_cast<size_t>(ids[k])]; ww[k] = in_.w[static_cast<size_t>(ids[k])]; }
    kern::Limits lim;
    lim.kbest_mem_bytes = o_.mem_budget;
    const int m = static_cast<int>(ids.size());
    int nbest = 0;
    std::vector<int64_t> rows;
    if (o_.K <= 1) {   // plain combo: the best 0/1 pattern only
      kern::ComboOut co;
      if (small_) kern::comboSolveSmall(m, in_.c, pp.data(), ww.data(), 0, 0, false, 1, lim, co);
      else kern::comboSolveLarge(m, in_.c, pp.data(), ww.data(), 0, 0, false, 1, lim, co);
      if (co.status != kern::kOk) return;
      nbest = co.nbest;
      rows.assign(co.kbx.begin(), co.kbx.end());
    } else if (o_.kbest_engine == "combo") {
      kern::ComboOut co;
      if (small_) kern::comboSolveSmall(m, in_.c, pp.data(), ww.data(), 0, 0, false, o_.K, lim, co);
      else kern::comboSolveLarge(m, in_.c, pp.data(), ww.data(), 0, 0, false, o_.K, lim, co);
      if (co.status != kern::kOk && co.status != kern::kLimit) return;
      nbest = co.nbest;
      rows.assign(co.kbx.begin(), co.kbx.end());
    } else {
      kern::FknapOut fo;
      std::vector<int64_t> ones(static_cast<size_t>(m), 1);
      kern::Limits lk = lim;
      lk.max_nodes = o_.kbest_states;
      if (small_) kern::fknapSolveSmall(m, in_.c, pp.data(), ww.data(), ones.data(), 0, nullptr, o_.K, lk, fo);
      else kern::fknapSolveLarge(m, in_.c, pp.data(), ww.data(), ones.data(), 0, nullptr, o_.K, lk, fo);
      if (fo.status == kern::kOk) {
        nbest = fo.nbest;
        rows.assign(fo.kbx.begin(), fo.kbx.end());
      } else {   // effort cap: the best pattern by plain combo
        kern::ComboOut co;
        if (small_) kern::comboSolveSmall(m, in_.c, pp.data(), ww.data(), 0, 0, false, 1, lim, co);
        else kern::comboSolveLarge(m, in_.c, pp.data(), ww.data(), 0, 0, false, 1, lim, co);
        capped[static_cast<size_t>(t)] = 1;
        if (co.status != kern::kOk) return;
        nbest = co.nbest;
        rows.assign(co.kbx.begin(), co.kbx.end());
      }
    }
    for (int r = 0; r < nbest; ++r) {
      Candidate c;
      c.a.assign(static_cast<size_t>(n), 0);
      for (int k = 0; k < m; ++k) c.a[static_cast<size_t>(ids[static_cast<size_t>(k)])] = static_cast<int32_t>(rows[static_cast<size_t>(r) * m + k]);
      c.rc = rcOf(c.a, pi);
      c.source = sector == 0 ? kCombo : kSector;
      if (c.rc < -o_.eps) res[static_cast<size_t>(t)].push_back(std::move(c));
    }
  };
  if (o_.threads > 1 && ntask > 1) {
#pragma omp parallel for num_threads(std::min(o_.threads, ntask)) schedule(dynamic, 1)
    for (int t = 0; t < ntask; ++t) run(t);
  } else {
    for (int t = 0; t < ntask; ++t) run(t);
  }
  st_.combo_calls += o_.combo ? 1 : 0;
  st_.sector_calls += o_.sectors ? o_.Q : 0;
  for (auto &v : res)
    for (auto &c : v) out.push_back(std::move(c));
  for (int v : capped) st_.kbest_capped += v;
  st_.t_heuristic += nowSec() - t0;
}

ExactInfo Pricer::exact(const std::vector<double> &q, const std::vector<double> &pi, std::vector<Candidate> &out) {
  const double t0 = nowSec();
  ++st_.exact_calls;
  ExactInfo E;
  const int n = static_cast<int>(in_.n());
  const std::vector<int64_t> p = scaled(q, o_.cert_bits);
  kern::Limits lim;
  lim.kbest_mem_bytes = o_.mem_budget;
  kern::BouknapOut bo;
  const int kb = o_.split ? 1 : o_.K_exact;
  // harvesting: the improving incumbents of the split instance (distinct count vectors)
  std::set<std::vector<int64_t>> harvested;
  kern::HarvestFn hf = [&](const int64_t *x, int64_t) { harvested.emplace(x, x + n); };
  const kern::HarvestFn *hp = o_.split && o_.harvest ? &hf : nullptr;
  if (small_) kern::bouknapSolveSmall(n, in_.c, p.data(), in_.w.data(), mcap_.data(), 0, 0, o_.split, kb, lim, bo, hp);
  else kern::bouknapSolveLarge(n, in_.c, p.data(), in_.w.data(), mcap_.data(), 0, 0, o_.split, kb, lim, bo, hp);

  std::vector<std::vector<int64_t>> rows;
  int64_t Pstar = -1;
  if (bo.status == kern::kOk) {
    Pstar = bo.z;
    if (bo.nbest > 0)
      for (int r = 0; r < bo.nbest; ++r) rows.emplace_back(bo.kbx.begin() + static_cast<long>(r) * n, bo.kbx.begin() + static_cast<long>(r + 1) * n);
    else if (bo.xvalid) rows.push_back(bo.x);
  } else if (bo.status == kern::kLimit) {   // state budget: integer DP fallback
    std::vector<int64_t> x;
    int64_t z;
    ++st_.dp_calls;
    E.fallback = true;
    if (integerDp(in_, p, x, z)) { Pstar = z; rows.push_back(x); }
  }
  bool clipped = false;   // a dual above the clip makes the scaled problem a relaxation no more
  for (double v : q) clipped |= v > 1024.0;
  if (Pstar >= 0) {
    E.ok = !clipped;
    E.Pstar = Pstar;
    E.nuBar = std::ldexp(static_cast<double>(Pstar + nmax_), -o_.cert_bits) - 1;
    for (const auto &x : rows) {
      Candidate c;
      c.a.assign(x.begin(), x.end());
      c.rc = rcOf(c.a, pi);
      c.source = E.fallback ? kDp : kExact;
      if (E.bestLoad < 0) {
        E.bestLoad = 0;
        for (int i = 0; i < n; ++i) E.bestLoad += x[static_cast<size_t>(i)] * in_.w[static_cast<size_t>(i)];
      }
      if (c.rc < -o_.eps) out.push_back(std::move(c));
    }
    // harvested incumbents (not the optimum itself), best rc w.r.t. pi first, at most harvest_cap
    st_.harvest_reported += static_cast<long long>(harvested.size());
    std::vector<Candidate> hv;
    for (const auto &x : harvested) {
      if (!rows.empty() && x == rows.front()) continue;
      Candidate c;
      c.a.assign(x.begin(), x.end());
      c.rc = rcOf(c.a, pi);
      c.source = kHarvest;
      if (c.rc < -o_.eps) hv.push_back(std::move(c));
    }
    std::stable_sort(hv.begin(), hv.end(), [](const Candidate &a, const Candidate &b) { return a.rc < b.rc; });
    if (static_cast<int>(hv.size()) > o_.harvest_cap) hv.resize(static_cast<size_t>(std::max(0, o_.harvest_cap)));
    st_.harvest_kept += static_cast<long long>(hv.size());
    for (auto &c : hv) out.push_back(std::move(c));
  }
  st_.t_exact += nowSec() - t0;
  return E;
}

ExactInfo Pricer::exactWindow(const std::vector<double> &q, const std::vector<double> &pi, int64_t lo, int64_t M1,
                              std::vector<Candidate> &out) {
  ++st_.window_calls;
  const int n = static_cast<int>(in_.n());
  auto load = [&](const std::vector<int32_t> &a) {
    int64_t l = 0;
    for (int i = 0; i < n; ++i) l += static_cast<int64_t>(a[static_cast<size_t>(i)]) * in_.w[static_cast<size_t>(i)];
    return l;
  };
  bool negative = false;
  for (double v : q) negative |= v < 0;
  if (static_cast<double>(n) * static_cast<double>(in_.c) > kWindowDpMaxCells) {   // no window DP: the plain bound
    std::vector<Candidate> tmp;
    ExactInfo E = exact(q, pi, tmp);   // q clipped at 0: an upper bound over every pattern, the window's included
    for (auto &c : tmp)
      if (load(c.a) >= lo) out.push_back(std::move(c));
    return E;
  }
  if (!negative) {   // plain exact kernel: its optimum is the window optimum when it lies in the window
    std::vector<Candidate> tmp;
    ExactInfo E = exact(q, pi, tmp);
    if (E.ok && E.bestLoad >= lo) {
      for (auto &c : tmp)
        if (load(c.a) >= lo) out.push_back(std::move(c));
      return E;
    }
    for (auto &c : tmp)   // keep the harvested window patterns, then run the window DP
      if (load(c.a) >= lo) out.push_back(std::move(c));
  }
  const double t0 = nowSec();
  ++st_.window_dp;
  ExactInfo E;
  E.window = true;
  bool clipped = false;
  for (double v : q) clipped |= std::fabs(v) > kSignedClip;
  const std::vector<int64_t> p = scaledSigned(q, o_.cert_bits);
  std::vector<int64_t> x;
  int64_t z;
  std::vector<std::pair<int64_t, std::vector<int64_t>>> alts;
  const int kAlt = o_.price_k > 1 && std::max<int64_t>(0, lo) == M1 ? o_.price_k - 1 : 0;   // exact load only (σ = 0)
  const bool okDp = integerDpWindow(in_, p, std::max<int64_t>(0, lo), M1, x, z, o_.deadline, kAlt, kAlt > 0 ? &alts : nullptr);
  if (okDp) {
    E.ok = !clipped;
    E.Pstar = z;
    E.nuBar = std::ldexp(static_cast<double>(z + nmax_), -o_.cert_bits) - 1;
    Candidate c;
    c.a.assign(x.begin(), x.end());
    c.rc = rcOf(c.a, pi);
    c.source = kWindow;
    E.bestLoad = load(c.a);
    bool dup = false;
    for (const auto &o : out) dup |= o.a == c.a;
    if (c.rc < -o_.eps && !dup) out.push_back(std::move(c));
    // the other chunk-best patterns that may improve at q (scaled value + N_max > 2^b), accepted by rc(pi) < -eps as every
    // candidate; the call's nuBar (the certificate) is the argmax's, unchanged
    const int64_t thrV = (int64_t{1} << o_.cert_bits) - nmax_;
    for (auto &al : alts) {
      if (al.first <= thrV) break;
      Candidate ca;
      ca.a.assign(al.second.begin(), al.second.end());
      ca.rc = rcOf(ca.a, pi);
      ca.source = kKbest;
      if (!(ca.rc < -o_.eps)) continue;
      bool d2 = false;
      for (const auto &o : out) d2 |= o.a == ca.a;
      if (d2) continue;
      out.push_back(std::move(ca));
      ++st_.kbest_offered;
    }
  }
  st_.t_window += nowSec() - t0;
  return E;
}


bool integerDp(const Instance &in, const std::vector<int64_t> &p, std::vector<int64_t> &x, int64_t &z) {
  const size_t n = in.n();
  const int64_t c = in.c;
  struct Chunk { size_t type; int64_t t, tw, tp; };
  std::vector<Chunk> ch;
  i128 total = 0;
  for (size_t i = 0; i < n; ++i) {
    int64_t m = std::min(in.d[i], c / in.w[i]);
    if (p[i] <= 0 || m <= 0) continue;
    total += (i128) p[i] * m;
    for (int64_t t = 1; m > 0; t *= 2) {
      int64_t u = std::min(t, m);
      ch.push_back({i, u, u * in.w[i], u * p[i]});
      m -= u;
    }
  }
  if (total > ((i128) 1 << 62)) return false;
  const size_t words = static_cast<size_t>(c) / 64 + 1;
  std::vector<uint64_t> bits;
  try {
    bits.assign(ch.size() * words, 0);
  } catch (...) {
    return false;
  }
  std::vector<int64_t> f(static_cast<size_t>(c) + 1, 0);
  for (size_t j = 0; j < ch.size(); ++j) {
    uint64_t *row = bits.data() + j * words;
    for (int64_t C = c; C >= ch[j].tw; --C) {
      int64_t v = f[static_cast<size_t>(C - ch[j].tw)] + ch[j].tp;
      if (v > f[static_cast<size_t>(C)]) { f[static_cast<size_t>(C)] = v; row[C >> 6] |= uint64_t{1} << (C & 63); }
    }
  }
  x.assign(n, 0);
  int64_t C = c;
  for (size_t j = ch.size(); j-- > 0;) {
    const uint64_t *row = bits.data() + j * words;
    if (row[C >> 6] >> (C & 63) & 1) { x[ch[j].type] += ch[j].t; C -= ch[j].tw; }
  }
  z = f[static_cast<size_t>(c)];
  // (the fallback is a kernel result consumed by the driver)
  if (check::sample()) {
    std::vector<int64_t> ub(n);
    for (size_t i = 0; i < n; ++i) ub[i] = in.d[i];
    check::pattern("integerDp", static_cast<int>(n), c, in.w.data(), ub.data(), nullptr, x.data(), p.data(), z);
  }
  return true;
}

double steadyNow() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool integerDpWindow(const Instance &in, const std::vector<int64_t> &p, int64_t lo, int64_t hi, std::vector<int64_t> &x,
                     int64_t &z, double deadline, int kAlt, std::vector<std::pair<int64_t, std::vector<int64_t>>> *alts) {
  if (alts) alts->clear();
  const size_t n = in.n();
  hi = std::min(hi, in.c);
  if (hi < 0 || lo > hi) return false;
  struct Chunk { size_t type; int64_t t, tw, tp; };
  std::vector<Chunk> ch;
  i128 total = 0;
  for (size_t i = 0; i < n; ++i) {
    int64_t m = std::min(in.d[i], hi / in.w[i]);
    if (m <= 0) continue;
    total += (i128) (p[i] < 0 ? -p[i] : p[i]) * m;
    for (int64_t t = 1; m > 0; t *= 2) {
      int64_t u = std::min(t, m);
      ch.push_back({i, u, u * in.w[i], u * p[i]});
      m -= u;
    }
  }
  if (total > ((i128) 1 << 61)) return false;
  const size_t words = static_cast<size_t>(hi) / 64 + 1;
  std::vector<uint64_t> bits;
  try {
    bits.assign(ch.size() * words, 0);
  } catch (...) {
    return false;
  }
  constexpr int64_t kNone = std::numeric_limits<int64_t>::min() / 4;
  std::vector<int64_t> f(static_cast<size_t>(hi) + 1, kNone);   // f[C]: best profit with load exactly C
  f[0] = 0;
  for (size_t j = 0; j < ch.size(); ++j) {
    if (deadline > 0 && (j & 7) == 0 && steadyNow() > deadline) return false;
    uint64_t *row = bits.data() + j * words;
    for (int64_t C = hi; C >= ch[j].tw; --C) {
      const int64_t b = f[static_cast<size_t>(C - ch[j].tw)];
      if (b == kNone) continue;
      const int64_t v = b + ch[j].tp;
      if (v > f[static_cast<size_t>(C)]) { f[static_cast<size_t>(C)] = v; row[C >> 6] |= uint64_t{1} << (C & 63); }
    }
  }
  int64_t best = -1;
  for (int64_t C = std::max<int64_t>(lo, 0); C <= hi; ++C)
    if (f[static_cast<size_t>(C)] != kNone && (best < 0 || f[static_cast<size_t>(C)] > f[static_cast<size_t>(best)])) best = C;
  if (best < 0) return false;
  x.assign(n, 0);
  int64_t C = best;
  for (size_t j = ch.size(); j-- > 0;) {
    const uint64_t *row = bits.data() + j * words;
    if (row[C >> 6] >> (C & 63) & 1) { x[ch[j].type] += ch[j].t; C -= ch[j].tw; }
  }
  z = f[static_cast<size_t>(best)];
  // the window DP is a kernel result consumed by the driver (checked always: cheap)
  int64_t ld = 0, pz = 0;
  bool ok = C == 0;
  for (size_t i = 0; i < n; ++i) {
    ok &= x[i] >= 0 && x[i] <= std::min(in.d[i], in.c / in.w[i]);
    ld += x[i] * in.w[i];
    pz += x[i] * p[i];
  }
  if (!ok || ld != best || pz != z) {
    std::fprintf(stderr, "FATAL integerDpWindow: invalid pattern (load %lld vs %lld, value %lld vs %lld)\n", (long long) ld,
                 (long long) best, (long long) pz, (long long) z);
    std::abort();
  }
  // (K1): for every chunk j the best pattern of load exactly hi whose largest chunk is j = chunk j + F_j(hi - W_j), F_j the
  // table after chunks 0 .. j-1. Row j' of the choice bits at load l is set iff chunk j' improved f[l] when it was processed (descending
  // loads), i.e. F_{j'+1}(l) = F_{j'}(l - W_j') + P_j' > F_{j'}(l); so backtracking rows j-1 .. 0 from l recovers an optimal F_j(l)
  // pattern, and ends at load 0 iff F_j(l) is reachable (F is non-decreasing in j: an unreachable F_j(l) sets no bit on the way)
  if (alts && kAlt > 0 && lo == hi) {
    std::vector<std::pair<int64_t, size_t>> val;   // (value, chunk)
    for (size_t j = 0; j < ch.size(); ++j) {
      if (ch[j].tw > hi) continue;
      int64_t l = hi - ch[j].tw, v = ch[j].tp;
      for (size_t q = j; q-- > 0;) {
        const uint64_t *row = bits.data() + q * words;
        if (row[l >> 6] >> (l & 63) & 1) { v += ch[q].tp; l -= ch[q].tw; }
      }
      if (l == 0) val.emplace_back(v, j);
    }
    std::stable_sort(val.begin(), val.end(), [](const std::pair<int64_t, size_t> &a, const std::pair<int64_t, size_t> &b) { return a.first > b.first; });
    for (const auto &e : val) {
      if (static_cast<int>(alts->size()) >= kAlt) break;
      std::vector<int64_t> xa(n, 0);
      const size_t j = e.second;
      xa[ch[j].type] += ch[j].t;
      int64_t l = hi - ch[j].tw;
      for (size_t q = j; q-- > 0;) {
        const uint64_t *row = bits.data() + q * words;
        if (row[l >> 6] >> (l & 63) & 1) { xa[ch[q].type] += ch[q].t; l -= ch[q].tw; }
      }
      if (xa == x) continue;
      bool dup = false;
      for (const auto &a : *alts) dup |= a.second == xa;
      if (dup) continue;
      int64_t la = 0, pa = 0;
      bool oka = l == 0;
      for (size_t i = 0; i < n; ++i) {
        oka &= xa[i] >= 0 && xa[i] <= std::min(in.d[i], in.c / in.w[i]);
        la += xa[i] * in.w[i];
        pa += xa[i] * p[i];
      }
      if (!oka || la != hi || pa != e.first || pa > z) {   // every returned row is checked
        std::fprintf(stderr, "FATAL integerDpWindow: invalid k-best pattern (load %lld vs %lld, value %lld vs %lld, max %lld)\n", (long long) la,
                     (long long) hi, (long long) pa, (long long) e.first, (long long) z);
        std::abort();
      }
      alts->emplace_back(e.first, std::move(xa));
    }
  }
  return true;
}

int64_t maxPatternLoad(const Instance &in) {
  const int n = static_cast<int>(in.n());
  std::vector<int64_t> m(in.n()), x(in.n());
  for (size_t i = 0; i < in.n(); ++i) m[i] = std::min(in.d[i], in.c / in.w[i]);
  int64_t load = -1;
  const int st = kern::fitsSmall(n, in.c, in.w.data())
                     ? kern::ssknapSubsetSumBestSmall(n, in.c, in.w.data(), m.data(), x.data(), &load)
                     : kern::ssknapSubsetSumBestLarge(n, in.c, in.w.data(), m.data(), x.data(), &load);
  return st == kern::kOk ? load : -1;
}

bool rcFixColumn(const std::vector<double> &piF, double LB, int64_t UB, const std::vector<int32_t> &a) {
  double v = 0;
  for (size_t i = 0; i < a.size(); ++i) v += a[i] * piF[i];
  return 1.0 - v > static_cast<double>(UB) - 1.0 - LB + 1e-9;
}

bool rcFixItem(const Instance &in, const std::vector<double> &piF, double LB, int64_t UB, size_t i, int64_t k, int bits) {
  if (k <= 0) return false;
  if (k > in.d[i] || k * in.w[i] > in.c) return true;   // no pattern has a_i >= k
  for (double v : piF)
    if (v > 1024.0) return false;
  const int n = static_cast<int>(in.n());
  const int64_t c = in.c - k * in.w[i];
  std::vector<int64_t> p(in.n()), m(in.n());
  for (size_t j = 0; j < in.n(); ++j) {
    p[j] = static_cast<int64_t>(std::floor(std::ldexp(std::max(0.0, piF[j]), bits)));
    m[j] = std::min(in.d[j] - (j == i ? k : 0), c / in.w[j]);
  }
  kern::Limits lim;
  kern::BouknapOut bo;
  if (kern::fitsSmall(n, in.c, in.w.data())) kern::bouknapSolveSmall(n, c, p.data(), in.w.data(), m.data(), 0, 0, false, 0, lim, bo);
  else kern::bouknapSolveLarge(n, c, p.data(), in.w.data(), m.data(), 0, 0, false, 0, lim, bo);
  if (bo.status != kern::kOk) return false;
  // piF·a <= (p·a + N_a) / 2^bits <= (k p_i + P* + N_max) / 2^bits for every pattern with a_i >= k
  const double vmax = std::ldexp(static_cast<double>(k * p[i] + bo.z + in.nMax()), -bits);
  return 1.0 - vmax > static_cast<double>(UB) - 1.0 - LB + 1e-9;
}

}  // namespace lbp::cg

