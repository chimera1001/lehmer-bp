// NodePricer.cpp — see NodePricer.h.
#include "lbp/NodePricer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <set>
#include <tuple>

#include "lbp/Kernels.h"

namespace lbp::cg {
namespace {

double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint64_t splitmix64(uint64_t x) {
  uint64_t z = x + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

}  // namespace

double reducedCost(const std::vector<int32_t> &a, const std::vector<double> &y, const std::vector<PairRow> &pairs) {
  double v = 0;
  for (size_t i = 0; i < a.size(); ++i) v += a[i] * y[i];
  const size_t n = a.size();
  for (size_t p = 0; p < pairs.size(); ++p)
    if (rowHits(pairs[p], a)) v += y[n + p];
  return 1.0 - v;
}

NodePricer::NodePricer(const Instance &in, const PricerOptions &o, const std::vector<int64_t> &cap,
                       const std::vector<PairRow> &pairs, const std::vector<BoundedCol> &bounded, const std::vector<int64_t> &demand,
                       int64_t lo, const std::string &polluted)
    : in_(in), o_(o), cap_(cap), dem_(demand), lo_(lo), bb_(polluted == "bb"), pairs_(pairs) {
  small_ = requiredKsConfig(in) == KsConfig::Small;
  nmax_ = in.nMax();
  key_.resize(in.n());
  for (size_t i = 0; i < in.n(); ++i) key_[i] = splitmix64(0xF0B1DDE5ULL + i);
  for (size_t i = 0; i < in.n(); ++i) cap_[i] = std::max<int64_t>(0, std::min(cap_[i], in.c / in.w[i]));
  for (const auto &pr : pairs_)   // count row z_ik <= 0 (hard): no pattern with a_i >= k
    if (pr.k > 0 && pr.sense == 'L' && pr.rhs <= 1e-9) cap_[static_cast<size_t>(pr.i)] = std::min<int64_t>(cap_[static_cast<size_t>(pr.i)], std::max(0, pr.k - 1));
  for (const auto &b : bounded) {
    F_.push_back(b.a);
    Fh_.insert(hash(b.a));
  }
}

uint64_t NodePricer::hash(const std::vector<int32_t> &a) const {
  uint64_t h = 0;
  for (size_t i = 0; i < a.size(); ++i) h += static_cast<uint64_t>(a[i]) * key_[i];
  return h;
}

bool NodePricer::isBounded(const std::vector<int32_t> &a) const {
  if (F_.empty() || !Fh_.count(hash(a))) return false;
  for (const auto &f : F_)
    if (f == a) return true;
  return false;
}

struct NodePricer::Leaf {
  std::vector<int32_t> forced;   // forced counts (pair rows: 1; count rows: k)
  std::vector<int64_t> ucap;     // upper caps (exclusion: 0; count rows: k - 1)
  std::vector<char> dec;         // pair rows decided (lazy branching)
  std::vector<int32_t> xa;       // the kernel's argmax (full pattern)
  double rest = 0;               // Σ max(σ, 0) over the undecided rows with a positive option
  double acc = 0;                // accumulated option values
  double qForced = 0;
  int64_t cres = 0;
  int64_t z = -1;                // kernel optimum (scaled) over the leaf's residual
  double bound = 0;
};

ExactInfo NodePricer::exact(const std::vector<double> &q, const std::vector<double> &y, std::vector<Candidate> &out,
                            bool exactF) {
  const double t0 = nowSec();
  ++st_.calls;
  bestBounded_ = false;
  const size_t n = in_.n();
  const double S = std::ldexp(1.0, o_.cert_bits);
  ExactInfo E;
  bool clipped = false;
  std::vector<int64_t> p(n);
  for (size_t i = 0; i < n; ++i) {
    const double v = std::max(0.0, q[i]);
    clipped |= v > 1024.0;
    p[i] = static_cast<int64_t>(std::floor(std::ldexp(std::min(v, 1024.0), o_.cert_bits)));
  }
  // active pairs, in order of |sigma| (deterministic). Ryan-Foster cases are hard
  // pricing rules (exact-coverage subtree, BranchPrice.h): an 'L' row with residual rhs <= 0 admits no
  // pattern with both items (apart: i excluded | j excluded); a 'G' row with residual rhs >= 1 on two
  // types of residual demand 1 admits no pattern with exactly one of them (both forced | both
  // excluded). Other rows enter through their duals (sigma = 0: no term).
  enum Kind { kPos, kNeg, kApart, kTogether, kCntPos, kCntNeg };
  struct Act { size_t row; double s; Kind k; };
  std::vector<Act> act;
  for (size_t r = 0; r < pairs_.size(); ++r) {
    const PairRow &pr = pairs_[r];
    const size_t i = static_cast<size_t>(pr.i), j = static_cast<size_t>(pr.j);
    const double s = q[n + r];
    if (pr.k > 0) {   // count row: a step of s at a_i >= k; hard 'L' rows are in cap_
      if (cap_[i] < pr.k || s == 0) continue;
      act.push_back({r, s, s > 0 ? kCntPos : kCntNeg});
      continue;
    }
    // together-or-neither applies whatever the caps (cap_i = 0 then excludes j: the node set of ColGen::capOk)
    if (pr.sense == 'G' && pr.rhs >= 1 - 1e-9 && dem_[i] == 1 && dem_[j] == 1) { act.push_back({r, s, kTogether}); continue; }
    if (cap_[i] <= 0 || cap_[j] <= 0) continue;
    if (pr.sense == 'L' && pr.rhs <= 1e-9) { act.push_back({r, 0.0, kApart}); continue; }
    if (s == 0) continue;
    act.push_back({r, s, s > 0 ? kPos : kNeg});
  }
  std::stable_sort(act.begin(), act.end(), [](const Act &a, const Act &b) {
    const int ha = a.k == kApart || a.k == kTogether, hb = b.k == kApart || b.k == kTogether;
    return ha != hb ? ha > hb : std::fabs(a.s) > std::fabs(b.s);
  });
  std::vector<double> restPos(act.size() + 1, 0.0);   // Σ_{k' >= k} max(σ, 0) (apart rows: 0)
  for (size_t k = act.size(); k-- > 0;) restPos[k] = restPos[k + 1] + (act[k].k == kApart || act[k].k == kCntNeg ? 0.0 : std::max(0.0, act[k].s));

  auto fullValue = [&](const std::vector<int32_t> &a) {   // q·a + Σ σ t(a) (pricing point)
    double v = 0;
    for (size_t i = 0; i < n; ++i) v += a[i] * q[i];
    for (size_t r = 0; r < pairs_.size(); ++r)
      if (rowHits(pairs_[r], a)) v += q[n + r];
    return v;
  };
  std::set<std::vector<int32_t>> seen;
  double bestReal = -1e300, nuMax = -1e300;
  bool okAll = true;
  auto violatesHard = [&](const std::vector<int32_t> &a) {
    for (const Act &ac : act) {
      if (ac.k != kApart && ac.k != kTogether) continue;
      const PairRow &pr = pairs_[ac.row];
      const bool hi = a[static_cast<size_t>(pr.i)] > 0, hj = a[static_cast<size_t>(pr.j)] > 0;
      if (ac.k == kApart && hi && hj) return true;
      if (ac.k == kTogether && hi != hj) return true;
    }
    return false;
  };
  auto loadOf = [&](const std::vector<int32_t> &a) {
    int64_t l = 0;
    for (size_t i = 0; i < n; ++i) l += static_cast<int64_t>(a[i]) * in_.w[i];
    return l;
  };
  auto offer = [&](const std::vector<int32_t> &a, int source) {
    if (isBounded(a) || violatesHard(a) || (lo_ >= 0 && loadOf(a) < lo_)) return;
    bestReal = std::max(bestReal, fullValue(a));
    const double rc = reducedCost(a, y, pairs_);
    if (rc < -o_.eps && seen.insert(a).second) out.push_back({a, rc, source});
  };

  // solve one leaf's residual knapsack; sets L.z and offers its patterns; false if infeasible
  kern::Limits lim;
  lim.kbest_mem_bytes = o_.mem_budget;
  if (o_.deadline > 0) lim.max_seconds = std::max(1e-3, o_.deadline - steadyNow());
  std::vector<int64_t> m(n), x;
  auto solve = [&](Leaf &L) -> bool {
    if (L.cres < 0) return false;
    for (size_t i = 0; i < n; ++i) m[i] = std::max<int64_t>(0, std::min(L.ucap[i] - L.forced[i], L.cres / in_.w[i]));
    ++st_.kernel_calls;
    std::set<std::vector<int64_t>> harvested;
    kern::HarvestFn hf = [&](const int64_t *xx, int64_t) { harvested.emplace(xx, xx + n); };
    const kern::HarvestFn *hp = o_.harvest ? &hf : nullptr;
    kern::BouknapOut bo;
    const int nn = static_cast<int>(n);
    const double tk = nowSec();
    if (small_) kern::bouknapSolveSmall(nn, L.cres, p.data(), in_.w.data(), m.data(), 0, 0, true, 1, lim, bo, hp);
    else kern::bouknapSolveLarge(nn, L.cres, p.data(), in_.w.data(), m.data(), 0, 0, true, 1, lim, bo, hp);
    st_.t_kernel += nowSec() - tk;
    int64_t z = -1;
    if (bo.status == kern::kOk) {
      z = bo.z;
      if (bo.nbest > 0) x.assign(bo.kbx.begin(), bo.kbx.begin() + static_cast<long>(n));
      else x = bo.x;
    } else if (bo.status == kern::kLimit) {   // state budget: integer DP on the residual instance
      ++st_.dp_calls;
      Instance R;
      R.c = L.cres;
      R.w = in_.w;
      R.d.assign(n, 0);
      for (size_t i = 0; i < n; ++i) R.d[i] = m[i];
      const double td = nowSec();
      if (!integerDp(R, p, x, z)) z = -1;
      st_.t_dpfb += nowSec() - td;
    }
    if (z < 0) {
      if (std::getenv("LBP_DEBUG_NP")) std::fprintf(stderr, "node pricer: kernel status %d (cres %lld)\n", bo.status, (long long) L.cres);
      okAll = false;
      return false;
    }
    auto full = [&](const std::vector<int64_t> &xx) {
      std::vector<int32_t> a(n);
      for (size_t i = 0; i < n; ++i) a[i] = static_cast<int32_t>(L.forced[i] + xx[i]);
      return a;
    };
    std::vector<int32_t> best = full(x);
    const bool boundedBest = isBounded(best);
    st_.harvest_reported += static_cast<long long>(harvested.size());
    for (const auto &h : harvested) offer(full(h), kHarvest);
    if (boundedBest) {
      if (exactF) {   // fknap with the bounded patterns compatible with this leaf
        std::vector<int64_t> rows;
        int nf = 0;
        for (const auto &f : F_) {
          bool okf = true;
          for (size_t i = 0; i < n && okf; ++i) okf = f[i] >= L.forced[i] && f[i] <= L.ucap[i] && f[i] - L.forced[i] <= m[i];
          if (!okf) continue;
          for (size_t i = 0; i < n; ++i) rows.push_back(f[i] - L.forced[i]);
          ++nf;
        }
        ++st_.fknap_calls;
        kern::FknapOut fo;
        const double tf = nowSec();
        if (bb_) {
          if (small_) kern::fknapBbSmall(nn, L.cres, p.data(), in_.w.data(), m.data(), nf, rows.data(), lim, fo);
          else kern::fknapBbLarge(nn, L.cres, p.data(), in_.w.data(), m.data(), nf, rows.data(), lim, fo);
        } else {
          if (small_) kern::fknapSolveSmall(nn, L.cres, p.data(), in_.w.data(), m.data(), nf, rows.data(), 0, lim, fo);
          else kern::fknapSolveLarge(nn, L.cres, p.data(), in_.w.data(), m.data(), nf, rows.data(), 0, lim, fo);
        }
        st_.t_fknap += nowSec() - tf;
        if (fo.status == kern::kOk && fo.xvalid) {
          z = fo.z;
          best = full(fo.x);
        } else if (fo.status == kern::kOk) {
          return false;   // every pattern of the leaf (the forced items alone included) is bounded
        } else {
          bestBounded_ = true;   // fknap failed (budget): keep the plain bound, not exact over A \ F
        }
      } else {
        bestBounded_ = true;
      }
    }
    // windowed pricing: the best pattern below the window -> exact-load integer DP over [lo, c]
    const bool dpOk = static_cast<double>(n) * static_cast<double>(in_.c) <= kWindowDpMaxCells;   // else the kernel bound
    if (lo_ >= 0 && loadOf(best) < lo_ && dpOk) {
      ++st_.window_dp;
      int64_t fl = 0;
      for (size_t i = 0; i < n; ++i) fl += L.forced[i] * in_.w[i];
      Instance R;
      R.c = L.cres;
      R.w = in_.w;
      R.d.assign(m.begin(), m.end());
      std::vector<int64_t> xw;
      int64_t zw;
      const double tw = nowSec();
      const bool inW = integerDpWindow(R, p, std::max<int64_t>(0, lo_ - fl), L.cres, xw, zw, o_.deadline);
      st_.t_window += nowSec() - tw;
      if (!inW) {   // no pattern in the window
        if (o_.deadline > 0 && steadyNow() > o_.deadline) okAll = false;                              // ... or the deadline
        return false;
      }
      z = zw;
      best = full(xw);
      if (isBounded(best)) bestBounded_ = true;   // window + bounded patterns: not exact over A \ F
    }
    offer(best, kExact);   // offer() skips bounded / hard-rule / out-of-window patterns
    L.z = z;
    L.xa = best;
    L.bound = L.qForced + static_cast<double>(z + nmax_) / S + L.acc + L.rest;
    return true;
  };

  Leaf root;
  root.forced.assign(n, 0);
  root.ucap = cap_;
  root.dec.assign(act.size(), 0);
  root.rest = restPos[0];
  root.cres = in_.c;
  auto cmp = [](const Leaf &a, const Leaf &b) { return a.bound < b.bound; };
  std::priority_queue<Leaf, std::vector<Leaf>, decltype(cmp)> Q(cmp);
  if (solve(root)) Q.push(std::move(root));
  long long nodes = 1;
  // lazy branching: a node branches on the first undecided row its argmax violates (hard rules) or
  // scores differently from the bound (σ > 0 not earned, σ < 0 incurred); none -> leaf (bound attained
  // up to the scaling)
  auto relevant = [&](const Leaf &L) -> long {
    for (size_t k = 0; k < act.size(); ++k) {
      if (L.dec[k]) continue;
      const PairRow &pr = pairs_[act[k].row];
      const bool hi = L.xa[static_cast<size_t>(pr.i)] > 0, hj = L.xa[static_cast<size_t>(pr.j)] > 0;
      const bool hk = pr.k > 0 && L.xa[static_cast<size_t>(pr.i)] >= pr.k;
      switch (act[k].k) {
        case kCntPos: if (!hk) return static_cast<long>(k); break;
        case kCntNeg: if (hk) return static_cast<long>(k); break;
        case kApart: if (hi && hj) return static_cast<long>(k); break;
        case kTogether: if (hi != hj || (act[k].s > 0 && !hi) || (act[k].s < 0 && hi)) return static_cast<long>(k); break;
        case kPos: if (!(hi && hj)) return static_cast<long>(k); break;
        case kNeg: if (hi && hj) return static_cast<long>(k); break;
      }
    }
    return -1;
  };
  while (!Q.empty()) {
    if (o_.deadline > 0 && steadyNow() > o_.deadline) { okAll = false; break; }   // no bound, the CG stops (timeout)
    Leaf L = Q.top();
    Q.pop();
    if (L.bound <= bestReal) break;   // best-first: nothing left can beat the incumbent pattern
    const long kk = relevant(L);
    if (kk < 0) {                     // leaf: its rigorous bound enters nuBar
      ++st_.leaves;
      nuMax = std::max(nuMax, L.bound);
      continue;
    }
    const size_t k = static_cast<size_t>(kk);
    const PairRow &pr = pairs_[act[k].row];
    const size_t i = static_cast<size_t>(pr.i), j = static_cast<size_t>(pr.j);
    const double s = act[k].s;
    const Kind kind = act[k].k;
    // option: force a type to >= f copies and / or cap a type at u (up to two types), value added
    struct Fix { size_t t; int32_t f; int64_t u; };   // f = 0: no force; u < 0: no cap
    struct Opt { std::vector<Fix> fx; double v; };
    const int32_t kk2 = pr.k;
    std::vector<Opt> opts;
    if (kind == kPos) opts = {{{{i, 1, -1}, {j, 1, -1}}, s}, {{}, 0.0}};
    else if (kind == kNeg) opts = {{{}, s}, {{{i, 0, 0}}, 0.0}, {{{j, 0, 0}}, 0.0}};
    else if (kind == kApart) opts = {{{{i, 0, 0}}, 0.0}, {{{j, 0, 0}}, 0.0}};
    else if (kind == kTogether) opts = {{{{i, 1, -1}, {j, 1, -1}}, s}, {{{i, 0, 0}, {j, 0, 0}}, 0.0}};
    else if (kind == kCntPos) opts = {{{{i, kk2, -1}}, s}, {{}, 0.0}};
    else opts = {{{}, s}, {{{i, 0, kk2 - 1}}, 0.0}};   // kCntNeg
    const double pos = (kind == kPos || kind == kTogether || kind == kCntPos) ? std::max(0.0, s) : 0.0;
    auto child = [&](const Opt &op) {
      Leaf C = L;
      C.dec[k] = 1;
      C.rest = L.rest - pos;
      bool same = true;
      for (const Fix &fx : op.fx) {
        const size_t t = fx.t;
        if (fx.u >= 0 && fx.u < C.ucap[t]) {
          if (C.forced[t] > fx.u) return;
          C.ucap[t] = fx.u;
          same = false;
        }
        if (fx.f > C.forced[t]) {
          if (fx.f > C.ucap[t]) return;
          const int32_t dlt = fx.f - C.forced[t];
          C.forced[t] = fx.f;
          C.cres -= static_cast<int64_t>(dlt) * in_.w[t];
          C.qForced += dlt * q[t];
          same = false;
        }
      }
      C.acc += op.v;
      ++nodes;
      if (same) {
        C.bound = C.qForced + static_cast<double>(C.z + nmax_) / S + C.acc + C.rest;
      } else if (!solve(C)) {
        return;
      }
      if (C.bound > bestReal) Q.push(std::move(C));
    };
    for (const Opt &op : opts) child(op);
    if (nodes > o_.pair_bb_cap && !Q.empty()) {   // effort cap: the open nodes' best bound keeps nuBar rigorous
      ++st_.bb_capped;
      nuMax = std::max(nuMax, Q.top().bound);
      break;
    }
  }
  st_.bb_nodes += nodes;
  if (okAll && bestReal > -1e299) {
    E.ok = !clipped;
    E.nuBar = std::max(nuMax, bestReal) - 1.0;
    E.Pstar = 0;
  } else if (okAll) {   // no pattern at all (every item capped at 0): nu = -1 (empty pattern)
    E.ok = !clipped;
    E.nuBar = std::max(nuMax, 0.0) - 1.0;
  }
  if (std::getenv("LBP_DEBUG_NP"))
    std::fprintf(stderr, "node pricer: ok %d okAll %d clipped %d bestReal %.9f nuMax %.9f bounded %d act %zu nodes %lld cands %zu\n", E.ok, okAll,
                 clipped, bestReal, nuMax, bestBounded_, act.size(), nodes, out.size());
  st_.t += nowSec() - t0;
  return E;
}

}  // namespace lbp::cg
