// RootCuts.cpp — see RootCuts.h.
#include "lbp/RootCuts.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>

#include "lbp/ColGen.h"
#include "lbp/ColumnPool.h"
#include "lbp/LpBackend.h"
#include "lbp/Pricer.h"

namespace lbp::bp {
namespace {

__extension__ typedef __int128 i128;

double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int64_t phi(const SrCut &c, const std::vector<int32_t> &a) {
  int64_t s = 0;
  for (int i : c.S) s += a[static_cast<size_t>(i)];
  return s / 2;
}

}  // namespace

// the pricer's core: values in __int128 (the 52-bit certificate), optional collection of up to
// maxExtra further leaves with value > collectAbove (heuristic multi-column pricing); nodeLimit > 0 caps the search
struct PriceOut {
  bool exact = true;
  i128 value = 0, upper = 0;
  std::vector<int32_t> best;
  std::vector<std::vector<int32_t>> extra;
};
PriceOut priceCore(const Instance &in, const std::vector<int64_t> &cap, const std::vector<i128> &p, const std::vector<SrCut> &cuts,
                   const std::vector<i128> &q, long nodeLimit, i128 collectAbove, int maxExtra) {
  PriceOut O;
  const size_t n = in.n();
  const int64_t c = in.c;
  std::vector<int64_t> m(n);
  for (size_t i = 0; i < n; ++i) m[i] = std::max<int64_t>(0, std::min(cap[i], c / in.w[i]));
  std::vector<char> isCut(n, 0);
  std::vector<std::vector<int>> cutsOf(n);
  for (size_t k = 0; k < cuts.size(); ++k)
    if (q[k] < 0)
      for (int i : cuts[k].S) { isCut[static_cast<size_t>(i)] = 1; cutsOf[static_cast<size_t>(i)].push_back(static_cast<int>(k)); }
  std::vector<int> T, N;
  for (size_t i = 0; i < n; ++i) {
    if (m[i] == 0 || p[i] < 0) continue;
    (isCut[i] ? T : N).push_back(static_cast<int>(i));
  }
  std::stable_sort(T.begin(), T.end(), [&](int a, int b) { return p[static_cast<size_t>(a)] * in.w[static_cast<size_t>(b)] > p[static_cast<size_t>(b)] * in.w[static_cast<size_t>(a)]; });
  struct Chunk { int type; int64_t k, w; i128 v; };
  std::vector<Chunk> ch;
  for (int i : N) {
    if (p[static_cast<size_t>(i)] == 0) continue;
    int64_t left = m[static_cast<size_t>(i)];
    for (int64_t k = 1; left > 0; k *= 2) {
      const int64_t t = std::min(k, left);
      ch.push_back({i, t, t * in.w[static_cast<size_t>(i)], (i128) t * p[static_cast<size_t>(i)]});
      left -= t;
    }
  }
  const size_t C1 = static_cast<size_t>(c) + 1;
  std::vector<i128> f(C1, 0);
  std::vector<std::vector<uint64_t>> take(ch.size(), std::vector<uint64_t>((C1 + 63) / 64, 0));
  for (size_t j = 0; j < ch.size(); ++j)
    for (int64_t r = c; r >= ch[j].w; --r) {
      const i128 v = f[static_cast<size_t>(r - ch[j].w)] + ch[j].v;
      if (v > f[static_cast<size_t>(r)]) { f[static_cast<size_t>(r)] = v; take[j][static_cast<size_t>(r) >> 6] |= uint64_t{1} << (r & 63); }
    }
  const size_t K = T.size();
  std::vector<std::vector<i128>> H(K + 1, std::vector<i128>(C1));
  H[K] = f;
  for (size_t t = K; t-- > 0;) {
    const int i = T[t];
    const int64_t wi = in.w[static_cast<size_t>(i)];
    const i128 pi = p[static_cast<size_t>(i)];
    for (int64_t r = 0; r <= c; ++r) {
      i128 b = H[t + 1][static_cast<size_t>(r)];
      for (int64_t k = 1; k <= m[static_cast<size_t>(i)] && k * wi <= r; ++k) b = std::max(b, H[t + 1][static_cast<size_t>(r - k * wi)] + (i128) k * pi);
      H[t][static_cast<size_t>(r)] = b;
    }
  }
  O.upper = H[0][static_cast<size_t>(c)];
  auto complete = [&](std::vector<int64_t> x, int64_t r) {   // the non-cut part at capacity r
    for (size_t j = ch.size(); j-- > 0;)
      if (r >= ch[j].w && ((take[j][static_cast<size_t>(r) >> 6] >> (r & 63)) & 1)) { x[static_cast<size_t>(ch[j].type)] += ch[j].k; r -= ch[j].w; }
    std::vector<int32_t> a(n);
    for (size_t i = 0; i < n; ++i) a[i] = static_cast<int32_t>(x[i]);
    return a;
  };
  std::vector<int64_t> s(cuts.size(), 0), x(n, 0), bx(n, 0);
  i128 bv = 0;
  int64_t bestR = c;
  long nodes = 0;
  bool capped = false;
  std::function<void(size_t, int64_t, i128)> dfs = [&](size_t t, int64_t r, i128 V) {
    if (capped) return;
    if (t == K) {
      const i128 tot = V + f[static_cast<size_t>(r)];
      if (maxExtra > 0 && tot > collectAbove && tot <= bv && static_cast<int>(O.extra.size()) < maxExtra) O.extra.push_back(complete(x, r));
      if (tot > bv) {
        if (maxExtra > 0 && bv > collectAbove && static_cast<int>(O.extra.size()) < maxExtra) O.extra.push_back(complete(bx, bestR));
        bv = tot; bx = x; bestR = r;
      }
      return;
    }
    const int i = T[t];
    const int64_t wi = in.w[static_cast<size_t>(i)];
    const i128 pi = p[static_cast<size_t>(i)];
    for (int64_t k = std::min(m[static_cast<size_t>(i)], r / wi); k >= 0; --k) {
      if (++nodes > nodeLimit && nodeLimit > 0) { capped = true; return; }
      i128 pen = 0;
      for (int cc : cutsOf[static_cast<size_t>(i)]) pen += q[static_cast<size_t>(cc)] * ((s[static_cast<size_t>(cc)] + k) / 2 - s[static_cast<size_t>(cc)] / 2);
      const i128 V2 = V + (i128) k * pi + pen;
      const i128 bound = V2 + H[t + 1][static_cast<size_t>(r - k * wi)];
      if (bound <= bv && !(maxExtra > 0 && bound > collectAbove && static_cast<int>(O.extra.size()) < maxExtra)) continue;
      for (int cc : cutsOf[static_cast<size_t>(i)]) s[static_cast<size_t>(cc)] += k;
      x[static_cast<size_t>(i)] = k;
      dfs(t + 1, r - k * wi, V2);
      x[static_cast<size_t>(i)] = 0;
      for (int cc : cutsOf[static_cast<size_t>(i)]) s[static_cast<size_t>(cc)] -= k;
      if (capped) return;
    }
  };
  dfs(0, c, 0);
  O.best = complete(bx, bestR);
  O.value = bv;
  O.exact = !capped;
  if (!capped) O.upper = bv;
  return O;
}

bool cutPrice(const Instance &in, const std::vector<int64_t> &cap, const std::vector<int64_t> &p, const std::vector<SrCut> &cuts,
              const std::vector<int64_t> &q, long nodeLimit, std::vector<int32_t> &best, int64_t &value, int64_t &upper) {
  std::vector<i128> P(p.begin(), p.end()), Q(q.begin(), q.end());
  PriceOut O = priceCore(in, cap, P, cuts, Q, nodeLimit, 0, 0);
  best = O.best;
  value = static_cast<int64_t>(O.value);
  upper = static_cast<int64_t>(O.upper);
  return O.exact;
}

// certified bound: the dual point (p / 2^52, q / 2^52) with p = floor(2^52 pi) >= 0 and
// q = ceil(2^52 gamma) <= 0 is priced exactly in integers (upper = max_a p·a + q·phi(a)), so (p, q) / max(2^52, upper)
// is dual feasible for the master with the cuts and LB = D / max(2^52, upper), D = d·p + r·q, holds exactly; proof
// iff D > T max(2^52, upper) in __int128 (T = UB - 1). A capped search returns the penalty-free optimum as upper (valid).
struct Cert {
  long double lb = -1e300L;
  bool proof = false, capped = false;
};
Cert certify(const Instance &in, const std::vector<int64_t> &cap, const std::vector<double> &du, const std::vector<SrCut> &cuts, long nodeLimit,
             int64_t T) {
  Cert C;
  const size_t n = in.n();
  const long double S = std::ldexp(1.0L, 52);
  std::vector<i128> p(n), q(cuts.size());
  i128 D = 0;
  for (size_t i = 0; i < n; ++i) {
    p[i] = static_cast<i128>(std::floor(S * static_cast<long double>(std::max(0.0, du[i]))));
    D += p[i] * in.d[i];
  }
  for (size_t k = 0; k < cuts.size(); ++k) {
    q[k] = static_cast<i128>(std::ceil(S * static_cast<long double>(std::min(0.0, du[n + k]))));
    D += q[k] * cuts[k].rhs;
  }
  PriceOut O = priceCore(in, cap, p, cuts, q, nodeLimit, 0, 0);
  C.capped = !O.exact;
  const i128 den = std::max<i128>((i128) 1 << 52, O.upper);
  C.lb = static_cast<long double>(D) / static_cast<long double>(den);
  C.proof = D > (i128) T * den;
  return C;
}

struct CutRounds::Impl {
  const Instance &in;
  const RootCutsOptions o;
  RootCutsResult &R;
  const size_t n;
  std::vector<std::vector<int32_t>> cols;
  std::vector<int64_t> cap;
  std::vector<SrCut> cuts;
  const double S = std::ldexp(1.0, 30);
  int64_t nmax;
  std::unique_ptr<lp::LpBackend> B;
  double tEnd = 0, lpEnd = -1;   // the current step's deadline; the deadline the LP was built with
  bool timeout = false, proof = false, done = false, err = false;
  std::vector<double> lastDuals;
  double zPrev = -1e300;   // z_RMP after the previous round's CG (stall rule)
  int stall = 0, round = 0;

  Impl(const Instance &i, std::vector<std::vector<int32_t>> c, const RootCutsOptions &op, RootCutsResult &r)
      : in(i), o(op), R(r), n(i.n()), cols(std::move(c)), nmax(i.nMax()) {
    cap.resize(n);
    for (size_t k = 0; k < n; ++k) cap[k] = std::min(in.d[k], in.c / in.w[k]);
  }
  double remaining() const { return tEnd - nowSec(); }
  lp::SparseCol colOf(const std::vector<int32_t> &a) const {
    lp::SparseCol sc;
    for (size_t i = 0; i < n; ++i) if (a[i]) { sc.idx.push_back(static_cast<int>(i)); sc.val.push_back(a[i]); }
    for (size_t k = 0; k < cuts.size(); ++k) {
      const int64_t f = phi(cuts[k], a);
      if (f) { sc.idx.push_back(static_cast<int>(n + k)); sc.val.push_back(static_cast<double>(f)); }
    }
    return sc;
  }
  // the cut LP gets the phase's remaining time as its time limit (one HiGHS solve of a cut LP at a 1 002-item
  // node ran > 6 min in the dual simplex's rebuild loop with no limit; a run overran its 600 s limit by 269 s)
  void rebuild() {
    lp::LpOptions lo;
    lo.time_limit = std::max(0.2, remaining());
    lpEnd = tEnd;
    B = lp::makeBackend("highs", lo);
    for (size_t i = 0; i < n; ++i) B->addRow({}, 'G', static_cast<double>(in.d[i]));
    for (const auto &k : cuts) B->addRow({}, 'L', static_cast<double>(k.rhs));
    for (const auto &a : cols) B->addColumn(colOf(a), 1.0, 1e30);
  }
  bool tryCert(const std::vector<double> &du) {   // the certificate decides every proof
    const double tc = nowSec();
    Cert C = certify(in, cap, du, cuts, o.pricer_nodes, R.ub - 1);
    R.t_cert += nowSec() - tc;
    ++R.cert_calls;
    R.cert_capped += C.capped;
    if (C.lb > R.lb_cert) R.lb_cert = C.lb;
    if (C.proof) R.proof_cert = true;
    return C.proof;
  }
  void finish() {
    // the certificate at the last converged duals (follow-up (2)): every reported proof rests on it
    if (!proof && !lastDuals.empty() && lastDuals.size() == n + cuts.size()) proof = tryCert(lastDuals);
    R.active_end = static_cast<long>(cuts.size());
    if (!err) R.status = proof ? "proof" : timeout ? "timeout" : "ok";
    done = true;
  }
  // one round; false when the loop has ended
  bool step(double end) {
    if (done) return false;
    tEnd = end;
    if (!B || lpEnd != tEnd) rebuild();
    // column generation with the current cuts: heuristic pricing (capped search, several columns); an exact call only
    // when the heuristic finds nothing (it certifies convergence and gives the 30-bit bound)
    while (true) {
      if (remaining() <= 0) { timeout = true; break; }
      const lp::Status ls = B->solve(false);
      if (ls != lp::Status::Optimal) {
        if (ls == lp::Status::Limit || remaining() <= 0.2) { timeout = true; break; }
        R.status = "error";
        err = done = true;
        return false;
      }
      R.z_cuts = B->objective();
      const auto &du = B->duals();
      lastDuals.assign(du.begin(), du.begin() + static_cast<long>(n + cuts.size()));
      std::vector<double> pi(n), ga(cuts.size());
      std::vector<i128> p(n), q(cuts.size());
      for (size_t i = 0; i < n; ++i) { pi[i] = std::max(0.0, du[i]); p[i] = static_cast<i128>(std::floor(S * pi[i])); }
      for (size_t k = 0; k < cuts.size(); ++k) { ga[k] = std::min(0.0, du[n + k]); q[k] = static_cast<i128>(std::ceil(S * ga[k])); }
      auto realRc = [&](const std::vector<int32_t> &a) {
        double v = 0;
        for (size_t i = 0; i < n; ++i) v += a[i] * pi[i];
        for (size_t k = 0; k < cuts.size(); ++k) v += ga[k] * static_cast<double>(phi(cuts[k], a));
        return 1.0 - v;
      };
      auto addImproving = [&](const PriceOut &O) {
        int added = 0;
        std::vector<std::vector<int32_t>> cand = O.extra;
        cand.insert(cand.begin(), O.best);
        for (const auto &a : cand)
          if (realRc(a) < -1e-9 && std::find(cols.begin(), cols.end(), a) == cols.end()) { cols.push_back(a); B->addColumn(colOf(a), 1.0, 1e30); ++added; }
        return added;
      };
      ++R.cg_iters;
      const i128 above = (i128) S;   // value > 2^30: reduced cost < 0 up to the scaling
      PriceOut H = priceCore(in, cap, p, cuts, q, o.heur_nodes, above, o.heur_cols);
      ++R.pricing_calls;
      if (addImproving(H) > 0) continue;
      PriceOut X = priceCore(in, cap, p, cuts, q, o.pricer_nodes, above, o.heur_cols);
      ++R.pricing_calls;
      ++R.exact_calls;
      if (!X.exact) ++R.pricer_capped;
      const double nuBar = (static_cast<double>(X.upper) + static_cast<double>(nmax)) / S - 1.0;
      double lbd = 0;
      for (size_t i = 0; i < n; ++i) lbd += static_cast<double>(in.d[i]) * pi[i];
      for (size_t k = 0; k < cuts.size(); ++k) lbd += static_cast<double>(cuts[k].rhs) * ga[k];
      const double lbHere = lbd / (1.0 + std::max(0.0, nuBar));
      if (lbHere > R.lb_cuts) {   // the best point so far: its scaled item duals are a member of Π (GraphFinish.h)
        R.lb_cuts = lbHere;
        R.pi_best.resize(n);
        for (size_t i = 0; i < n; ++i) R.pi_best[i] = pi[i] / (1.0 + std::max(0.0, nuBar));
        R.cuts_at_best = static_cast<long>(cuts.size());
      }
      if (std::ceil(lbHere - 1e-9) >= static_cast<double>(R.ub) && tryCert(lastDuals)) { proof = true; break; }
      if (addImproving(X) == 0) break;   // converged: no improving column
      if (R.z_cuts - lbHere <= 1e-9 * std::max(1.0, R.z_cuts)) break;
    }
    R.rounds = round;
    if (!timeout && !proof && B && B->solve(false) == lp::Status::Optimal) {   // an integral LP solution is a packing
      const auto &x = B->primal();
      bool integral = true;
      for (size_t j = 0; j < cols.size() && integral; ++j) integral = std::fabs(x[j] - std::round(x[j])) <= 1e-6;
      if (integral) {
        R.int_bins.clear();
        for (size_t j = 0; j < cols.size(); ++j)
          for (long t = 0; t < std::lround(x[j]); ++t) R.int_bins.push_back(cols[j]);
      }
    }
    if (timeout || proof || round >= o.rounds) { finish(); return false; }
    // stall rule: two consecutive rounds whose z_RMP rise is < 1e-10 end the cut loop
    if (o.stall_rounds > 0 && round > 0) {
      stall = R.z_cuts - zPrev < o.stall_tol ? stall + 1 : 0;
      if (stall >= o.stall_rounds) { R.stalled = true; finish(); return false; }
    }
    zPrev = R.z_cuts;
    ++round;
    // separation over triples of the types in the fractional support
    if (remaining() <= 0.2 || B->solve(false) != lp::Status::Optimal) { timeout = remaining() <= 0.2; finish(); return false; }
    const auto &x = B->primal();
    std::vector<double> fracCov(n, 0.0);
    std::vector<size_t> supp;
    for (size_t j = 0; j < cols.size(); ++j) {
      if (x[j] <= 1e-9) continue;
      supp.push_back(j);
      const double fr = x[j] - std::floor(x[j]);
      if (fr > 1e-6 && fr < 1 - 1e-6)
        for (size_t i = 0; i < n; ++i) if (cols[j][i]) fracCov[i] += std::min(fr, 1 - fr);
    }
    std::vector<int> cand;
    for (size_t i = 0; i < n; ++i) if (fracCov[i] > 1e-9) cand.push_back(static_cast<int>(i));
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return fracCov[static_cast<size_t>(a)] > fracCov[static_cast<size_t>(b)]; });
    if (static_cast<int>(cand.size()) > o.cand_types) cand.resize(static_cast<size_t>(o.cand_types));
    std::sort(cand.begin(), cand.end());
    std::vector<std::pair<double, SrCut>> viol;
    const size_t m = cand.size();
    std::vector<std::vector<int32_t>> cnt(supp.size(), std::vector<int32_t>(m));
    for (size_t s = 0; s < supp.size(); ++s)
      for (size_t a = 0; a < m; ++a) cnt[s][a] = cols[supp[s]][static_cast<size_t>(cand[a])];
    for (size_t a = 0; a < m && !timeout; ++a) {
      if (remaining() <= 0) { timeout = true; break; }
      for (size_t b = a + 1; b < m; ++b)
        for (size_t c2 = b + 1; c2 < m; ++c2) {
          double lhs = 0;
          for (size_t s = 0; s < supp.size(); ++s) {
            const int32_t t = cnt[s][a] + cnt[s][b] + cnt[s][c2];
            if (t >= 2) lhs += x[supp[s]] * static_cast<double>(t / 2);
          }
          const int64_t rhs = (in.d[static_cast<size_t>(cand[a])] + in.d[static_cast<size_t>(cand[b])] + in.d[static_cast<size_t>(cand[c2])]) / 2;
          const double vio = lhs - static_cast<double>(rhs);
          if (vio > o.viol_tol) viol.push_back({vio, SrCut{{cand[a], cand[b], cand[c2]}, rhs}});
        }
    }
    if (timeout) { finish(); return false; }
    std::stable_sort(viol.begin(), viol.end(), [](const auto &u, const auto &w) { return u.first > w.first; });
    if (round == 1 && !viol.empty()) R.max_viol_first = viol.front().first;
    if (viol.empty()) { finish(); return false; }
    // drop the cuts with zero dual and positive slack when the limit is reached
    const auto &du = B->duals();
    std::vector<SrCut> keep;
    std::vector<double> rowAct(cuts.size(), 0.0);
    for (size_t k = 0; k < cuts.size(); ++k)
      for (size_t j = 0; j < cols.size(); ++j) rowAct[k] += x[j] * static_cast<double>(phi(cuts[k], cols[j]));
    const size_t want = std::min<size_t>(viol.size(), static_cast<size_t>(o.per_round));
    bool removed = false;
    for (size_t k = 0; k < cuts.size(); ++k) {
      const bool idle = std::fabs(du[n + k]) < 1e-9 && rowAct[k] < static_cast<double>(cuts[k].rhs) - 1e-6;
      if (idle && cuts.size() + want > static_cast<size_t>(o.max_active)) { removed = true; continue; }
      keep.push_back(cuts[k]);
    }
    const size_t room = static_cast<size_t>(std::max(0, o.max_active - static_cast<int>(keep.size())));
    const size_t add = std::min(want, room);
    if (add == 0) { finish(); return false; }
    for (size_t k = 0; k < add; ++k) keep.push_back(viol[k].second);
    R.cuts_added += static_cast<long>(add);
    cuts.swap(keep);
    if (removed) rebuild();
    else {
      for (size_t k = cuts.size() - add; k < cuts.size(); ++k) {
        lp::SparseRow row;
        for (size_t j = 0; j < cols.size(); ++j) {
          const int64_t f = phi(cuts[k], cols[j]);
          if (f) { row.idx.push_back(static_cast<int>(j)); row.val.push_back(static_cast<double>(f)); }
        }
        B->addRow(row, 'L', static_cast<double>(cuts[k].rhs));
      }
    }
    return true;
  }
};

CutRounds::CutRounds(const Instance &in, std::vector<std::vector<int32_t>> cols, const RootCutsOptions &o, RootCutsResult &R)
    : p_(std::make_unique<Impl>(in, std::move(cols), o, R)) {}
CutRounds::~CutRounds() = default;
bool CutRounds::step(double tEnd) { return p_->step(tEnd); }
bool CutRounds::finished() const { return p_->done; }

void cutRounds(const Instance &in, std::vector<std::vector<int32_t>> cols, const RootCutsOptions &o, double tEnd, RootCutsResult &R) {
  if (o.cut_time > 0) tEnd = std::min(tEnd, nowSec() + o.cut_time);   // the cut phase cap (follow-up (3))
  CutRounds C(in, std::move(cols), o, R);
  while (C.step(tEnd)) {
  }
}

RootCutsResult rootCuts(const Instance &in, const RootCutsOptions &o) {
  RootCutsResult R;
  const double t0 = nowSec();
  auto remaining = [&] { return o.time_limit - (nowSec() - t0); };
  cg::InitData D = cg::computeInit(in, std::min(120.0, o.time_limit), 1, "measured");
  R.l1 = D.l1;
  R.l2 = D.l2;
  if (o.ub_override > 0) D.ub = o.ub_override;
  R.ub = D.ub;
  cg::ColumnPool pool(in);
  cg::CgOptions co;
  co.early_stop = false;
  co.lp = "highs";
  co.time_limit = std::max(1.0, remaining());
  const double tr = nowSec();
  cg::CgResult root = cg::runColGen(in, D, co, pool);
  R.t_root = nowSec() - tr;
  R.z_lp = R.z_cuts = root.z_rmp;
  R.lb_lp = R.lb_cuts = root.farley;
  R.cg_iters = root.iters;
  if (root.status == "timeout") { R.status = "timeout"; R.t_total = nowSec() - t0; return R; }
  if (root.status == "pruned" || root.lambda.empty()) { R.status = "pruned"; R.t_total = nowSec() - t0; return R; }
  const double t1 = nowSec();
  // the column set: the root's final LP columns and support
  std::vector<std::vector<int32_t>> cols;
  {
    std::vector<int> P(root.lpCols.begin(), root.lpCols.end());
    for (const auto &l : root.lambda) P.push_back(l.first);
    std::sort(P.begin(), P.end());
    P.erase(std::unique(P.begin(), P.end()), P.end());
    for (int k : P) cols.push_back(pool.dense(static_cast<size_t>(k)));
  }
  cutRounds(in, std::move(cols), o, t0 + o.time_limit, R);
  if (R.status == "error") return R;
  R.t_cuts = nowSec() - t1;
  R.t_total = nowSec() - t0;
  return R;
}


}  // namespace lbp::bp
