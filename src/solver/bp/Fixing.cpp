// Fixing.cpp — see Fixing.h.
#include "lbp/Fixing.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <unordered_set>

#include "lbp/LpBackend.h"
#include "lbp/NodePricer.h"

namespace lbp::bp {
namespace {

__extension__ typedef __int128 i128;

uint64_t hashPat(const std::vector<int32_t> &a) {
  uint64_t h = 1469598103934665603ull;
  for (int32_t v : a) { h ^= static_cast<uint64_t>(static_cast<uint32_t>(v)) + 0x9e3779b97f4a7c15ull; h *= 1099511628211ull; }
  return h;
}

}  // namespace

Cert52 certify52(const Instance &in, const std::vector<int64_t> &cap, const std::vector<int64_t> &rhs, const std::vector<double> &y, int64_t T,
                 std::vector<int32_t> *argmax) {
  Cert52 C;
  const size_t n = in.n();
  if (cap.size() != n || rhs.size() != n || y.size() < n) return C;
  const int64_t c = in.c;
  std::vector<int64_t> m(n);
  long double s = 0;
  for (size_t i = 0; i < n; ++i) {
    m[i] = std::max<int64_t>(0, std::min(cap[i], c / in.w[i]));
    if (!std::isfinite(y[i])) return C;
    s += static_cast<long double>(m[i]) * std::max(0.0, y[i]);
  }
  // b = 52, lowered until Σ m_i 2^b y_i < 2^59 (graphknap's overflow guard is Σ m_i p_i <= INT64_MAX / 8)
  int b = 52;
  while (b > 20 && s * std::ldexp(1.0L, b) >= std::ldexp(1.0L, 59)) --b;
  C.bits = b;
  const long double S = std::ldexp(1.0L, b);
  C.p.assign(n, 0);
  i128 D = 0;
  for (size_t i = 0; i < n; ++i) {
    C.p[i] = static_cast<int64_t>(std::floor(S * static_cast<long double>(std::max(0.0, y[i]))));
    D += (i128) C.p[i] * rhs[i];
  }
  // exact max p·a over {a <= m, w·a <= c}: binary splitting, a 0/1 DP over the capacity (int64: every value is at most
  // Σ m_i p_i < 2^59); with argmax, the take bits reconstruct an optimal pattern
  struct Chunk { size_t i; int64_t k, w, v; };
  std::vector<Chunk> ch;
  for (size_t i = 0; i < n; ++i) {
    if (C.p[i] <= 0 || m[i] <= 0) continue;
    int64_t left = m[i];
    for (int64_t k = 1; left > 0; k *= 2) {
      const int64_t t = std::min(k, left);
      left -= t;
      ch.push_back({i, t, t * in.w[i], t * C.p[i]});
    }
  }
  const size_t C1 = static_cast<size_t>(c) + 1, Wd = (C1 + 63) / 64;
  std::vector<int64_t> f(C1, 0);
  std::vector<uint64_t> take(argmax ? ch.size() * Wd : 0, 0);
  for (size_t j = 0; j < ch.size(); ++j) {
    const int64_t wt = ch[j].w, v = ch[j].v;
    uint64_t *tk = argmax ? take.data() + j * Wd : nullptr;
    for (int64_t r = c; r >= wt; --r) {
      const int64_t cand = f[static_cast<size_t>(r - wt)] + v;
      if (cand > f[static_cast<size_t>(r)]) {
        f[static_cast<size_t>(r)] = cand;
        if (tk) tk[static_cast<size_t>(r) >> 6] |= uint64_t{1} << (r & 63);
      }
    }
  }
  const i128 U = f[static_cast<size_t>(c)];
  if (argmax) {
    argmax->assign(n, 0);
    int64_t r = c;
    for (size_t j = ch.size(); j-- > 0;)
      if (r >= ch[j].w && ((take[j * Wd + (static_cast<size_t>(r) >> 6)] >> (r & 63)) & 1)) { (*argmax)[ch[j].i] += static_cast<int32_t>(ch[j].k); r -= ch[j].w; }
  }
  const i128 den = std::max<i128>((i128) 1 << b, U);
  if (den > (i128) std::numeric_limits<int64_t>::max()) return C;
  C.U = static_cast<int64_t>(U);
  C.den = static_cast<int64_t>(den);
  C.D = static_cast<long double>(D);
  i128 thr = D - (i128) (T - 1) * den;
  if (thr > (i128) std::numeric_limits<int64_t>::max()) thr = std::numeric_limits<int64_t>::max();
  if (thr < (i128) std::numeric_limits<int64_t>::min() / 2) thr = std::numeric_limits<int64_t>::min() / 2;
  C.thr = static_cast<int64_t>(thr);
  C.ok = true;
  return C;
}

FixLpResult fixingLP(const Instance &in, const FixLpInput &I) {
  FixLpResult R;
  const size_t n = in.n();
  const double t0 = cg::steadyNow();
  auto timeLeft = [&] { return I.deadline > 0 ? I.deadline - cg::steadyNow() : 1e9; };
  if (I.rhs.size() != n || I.cap.size() != n || I.S.size() != I.g.size()) return R;
  const double epsLp = I.margin * I.eps;
  const double Tl = static_cast<double>(I.T) - epsLp;
  std::vector<double> gS(n, 0.0);
  double gsum = 0;
  for (size_t s = 0; s < I.S.size(); ++s) {
    gsum += I.g[s];
    for (size_t i = 0; i < n; ++i) gS[i] += I.g[s] * I.S[s][i];
  }
  lp::LpOptions lo;
  lo.time_limit = std::max(0.05, std::min(timeLeft(), 1e6));
  lo.method = -1;
  lo.opt_tol = 1e-10;   // the certificate scales by 1 + ν: RMP columns violated by the LP tolerance cost T ν of the margin
  auto B = lp::makeBackend("highs", lo);
  if (!B) return R;
  for (size_t i = 0; i < n; ++i) B->addRow({}, 'G', -gS[i]);
  {
    lp::SparseCol mu;
    for (size_t i = 0; i < n; ++i) if (I.rhs[i] != 0) { mu.idx.push_back(static_cast<int>(i)); mu.val.push_back(-static_cast<double>(I.rhs[i])); }
    B->addColumn(mu, -Tl, 1e6);
  }
  std::unordered_set<uint64_t> have;
  std::vector<std::vector<int32_t>> local;   // the columns generated here (kept for the next round)
  auto fits = [&](const std::vector<int32_t> &a) {
    if (a.size() != n) return false;
    int64_t l = 0;
    for (size_t i = 0; i < n; ++i) { if (a[i] < 0 || a[i] > I.cap[i]) return false; l += static_cast<int64_t>(a[i]) * in.w[i]; }
    return l <= in.c;
  };
  auto addCol = [&](const std::vector<int32_t> &a, bool generated) {
    if (!fits(a) || !have.insert(hashPat(a)).second) return false;
    lp::SparseCol sc;
    for (size_t i = 0; i < n; ++i) if (a[i]) { sc.idx.push_back(static_cast<int>(i)); sc.val.push_back(a[i]); }
    B->addColumn(sc, 1.0, 1e30);
    if (generated) local.push_back(a);
    return true;
  };
  if (I.cols) for (const auto &a : *I.cols) addCol(a, false);
  for (const auto &a : I.S) addCol(a, true);
  cg::PricerOptions po = I.po;
  po.deadline = I.deadline;
  po.threads = 1;
  cg::NodePricer NP(in, po, I.cap, {}, {}, I.rhs, -1, "fknap");
  std::vector<double> centre = I.centre.size() >= n ? std::vector<double>(I.centre.begin(), I.centre.begin() + static_cast<long>(n)) : std::vector<double>();
  for (double &v : centre) v = std::max(0.0, v);
  std::vector<double> bestFeas;   // best (D_S)-feasible Farley point (centre)
  std::vector<double> pi(n, 0.0);
  bool haveDuals = false;
  std::string status = "limit";
  std::vector<cg::Candidate> out;
  for (long it = 0; it < I.max_iters; ++it) {
    if (timeLeft() <= 0) { status = "limit"; break; }
    const lp::Status st = B->solve(it > 0);
    if (st != lp::Status::Optimal) { status = st == lp::Status::Limit ? "limit" : "error"; break; }
    ++R.iters;
    R.z_ps = B->objective();
    const auto &du = B->duals();
    for (size_t i = 0; i < n; ++i) pi[i] = std::max(0.0, du[i]);
    haveDuals = true;
    bool converged = false, stop = false;
    bool smoothedFirst = false;   // attempt 0 priced a smoothed point (attempt 1 = pi itself)
    for (int attempt = 0; attempt < 2; ++attempt) {
      const bool smooth = attempt == 0 && !centre.empty() && I.alpha > 0;
      if (attempt == 0) smoothedFirst = smooth;
      if (attempt == 1 && !smoothedFirst) break;
      std::vector<double> q(n);
      for (size_t i = 0; i < n; ++i) q[i] = smooth ? I.alpha * centre[i] + (1 - I.alpha) * pi[i] : pi[i];
      out.clear();
      const cg::ExactInfo E = NP.exact(q, pi, out, false);
      ++R.exact_calls;
      if (!E.ok) {   // a smoothed point the kernel cannot price (e.g. a centre with large components): price pi itself
        if (smooth && timeLeft() > 0) { centre.clear(); ++R.misprices; continue; }
        stop = true;
        break;
      }
      // Farley point of q (Corollary 5): dual feasible; a (D_S) point when d̄·q_F >= T - ε'
      const double nb = std::max(0.0, E.nuBar);
      double dq = 0, gq = 0;
      for (size_t i = 0; i < n; ++i) { dq += static_cast<double>(I.rhs[i]) * q[i] / (1 + nb); gq += gS[i] * q[i] / (1 + nb); }
      if (dq >= Tl && -gq > R.lb_ps) {
        R.lb_ps = -gq;
        bestFeas.resize(n);
        for (size_t i = 0; i < n; ++i) bestFeas[i] = q[i] / (1 + nb);
        centre = bestFeas;
      }
      long added = 0;
      for (const auto &cd : out)
        if (cd.rc < -po.eps && addCol(cd.a, true)) ++added;
      R.cols_added += added;
      if (added > 0) break;
      if (smooth) { ++R.misprices; continue; }
      converged = true;
    }
    if (stop) { status = "limit"; break; }
    if (converged) { status = "ok"; break; }
    if (R.z_ps - R.lb_ps <= 1e-9 * std::max(1.0, std::fabs(R.z_ps))) { status = "ok"; break; }
  }
  if (status == "error" && !haveDuals) { R.t = cg::steadyNow() - t0; return R; }
  // polish (exact pricing at 2^b): the 30-bit kernel cannot see violations below ~N_max 2^-30, and the certificate's scaling
  // costs T ν; while ν > margin ε / (4 T), the exact DP's argmax pattern joins the RMP and the LP is re-solved
  if (haveDuals && status != "error") {
    const double nuTarget = I.margin * I.eps / (4.0 * std::max<double>(1.0, static_cast<double>(I.T)));
    std::vector<int32_t> am;
    for (int k = 0; k < I.max_polish && timeLeft() > 0; ++k) {
      Cert52 C = certify52(in, I.cap, I.rhs, pi, I.T, &am);
      ++R.polish_calls;
      if (!C.ok) break;
      const double nu = static_cast<double>(static_cast<long double>(C.U) / std::ldexp(1.0L, C.bits) - 1.0L);
      if (nu <= nuTarget || !addCol(am, true)) break;
      ++R.polish_cols;
      const lp::Status st = B->solve(true);
      if (st != lp::Status::Optimal) break;
      R.z_ps = B->objective();
      const auto &du = B->duals();
      for (size_t i = 0; i < n; ++i) pi[i] = std::max(0.0, du[i]);
    }
  }
  // keep the generated columns for the next round
  if (I.cols)
    for (const auto &a : local)
      if (I.cols->size() < I.max_cols_keep) I.cols->push_back(a);
  // certification (exact integers): the last RMP duals and the best centre; the larger (D_S) objective wins
  const double tc = cg::steadyNow();
  std::vector<std::vector<double>> cands;
  if (haveDuals) cands.push_back(pi);
  if (!bestFeas.empty()) cands.push_back(bestFeas);
  bool any = false;
  for (const auto &y : cands) {
    Cert52 C = certify52(in, I.cap, I.rhs, y, I.T);
    if (!C.ok) continue;
    const long double dpi = C.D / static_cast<long double>(C.den);
    if (dpi < static_cast<long double>(I.T) - static_cast<long double>(I.eps)) continue;
    std::vector<double> pf(n);
    for (size_t i = 0; i < n; ++i) pf[i] = static_cast<double>(static_cast<long double>(C.p[i]) / static_cast<long double>(C.den));
    double obj = 0, rmax = -1e300, rsum = 0;
    for (size_t s = 0; s < I.S.size(); ++s) {
      long double v = 0;
      for (size_t i = 0; i < n; ++i) if (I.S[s][i]) v += static_cast<long double>(C.p[i]) * I.S[s][i];
      const double rc = static_cast<double>(1.0L - v / static_cast<long double>(C.den));
      obj += I.g[s] * rc;
      rmax = std::max(rmax, rc);
      rsum += rc;
    }
    if (any && obj <= R.obj) continue;
    any = true;
    R.obj = obj;
    R.rc_max = I.S.empty() ? 0 : rmax;
    R.rc_mean = I.S.empty() ? 0 : rsum / static_cast<double>(I.S.size());
    R.pi = pf;
    R.p = C.p;
    R.den = C.den;
    R.bits = C.bits;
    R.thr = C.thr;
    R.dpi = dpi;
    R.beta = static_cast<double>(static_cast<long double>(I.T) - dpi);
    R.nubar = static_cast<double>(static_cast<long double>(C.U) / std::ldexp(1.0L, C.bits) - 1.0L);
  }
  if (std::getenv("LBP_FIX_DEBUG")) {
    for (const auto &y : cands) {
      Cert52 C = certify52(in, I.cap, I.rhs, y, I.T);
      std::fprintf(stderr, "fixingLP debug: lp status %s iters %ld z_ps %.12g lb_ps %.12g | cert ok %d bits %d U/2^b-1 %.3g d·piF %.12Lf T %lld eps %g\n",
                   status.c_str(), R.iters, R.z_ps, R.lb_ps, C.ok ? 1 : 0, C.bits, C.ok ? (double) ((long double) C.U / std::ldexp(1.0L, C.bits) - 1.0L) : -1.0,
                   C.ok ? C.D / (long double) C.den : 0.0L, (long long) I.T, I.eps);
    }
  }
  R.t_cert = cg::steadyNow() - tc;
  R.status = any ? status : "infeasible-dual";
  (void) gsum;
  R.t = cg::steadyNow() - t0;
  return R;
}

namespace {

// the graph stage on the thread's current graph: the IP when small enough, else the arc-flow LP (next support)
GfResult stageCall(const Instance &in, const FixRoundsInput &I, FixRoundsState &st, const std::string &stage, double timeLeft, double ipTime) {
  GfInput I2 = I.base;
  I2.members.clear();
  I2.reuse_graph = true;
  I2.reuse_item_arcs = st.arcs;
  I2.reuse_arcs_full = st.arcsFull;
  I2.run_ip = true;
  I2.stage = stage;
  I2.ip_only_at_target = false;
  I2.time = std::max(0.01, std::min(I.base.time, timeLeft));
  I2.ip_time = std::max(0.05, std::min(ipTime, timeLeft));
  I2.lp_time = std::max(0.05, std::min(I.lp_time, timeLeft));
  I2.lp_max_arcs = I.lp_max_arcs;
  GfResult G = graphFinish(in, I2);
  st.R.t_graph += G.t_graph;
  st.R.t_lp += G.t_lp;
  st.R.t_ip += G.t_ip;
  return G;
}

// the IP stage's verdict into R: returns true (the procedure ends after an IP)
void ipVerdict(const GfResult &G, FixRoundsResult &R, FixRoundLog *L) {
  if (L) { L->verdict = G.status != "ok" ? G.status : G.verdict; L->t_ip = G.t_ip; }
  R.ip_verdict = G.status != "ok" ? G.status : G.verdict;
  if (G.status != "ok") { R.verdict = G.status == "limit" ? "limit" : "error"; return; }
  if (G.verdict == "coverage") { R.verdict = "closed"; R.closed_by = "coverage"; R.closed = true; return; }
  if (G.verdict == "infeasible") { R.verdict = "ip-infeasible"; R.closed_by = "ip-infeasible"; R.closed = true; return; }
  if (G.verdict == "optimal") { R.verdict = "ip-packing"; R.closed_by = "ip-optimal"; R.closed = true; R.bins = G.bins; return; }
  if (G.verdict == "limit-inc") { R.verdict = "ip-packing"; R.bins = G.bins; return; }
  R.verdict = G.verdict == "limit" ? "ip-limit" : "too-large";
}

}  // namespace

FixRoundsResult fixRounds(const Instance &in, const FixRoundsInput &I) {
  FixRoundsState st;
  fixRoundsRun(in, I, st, 1 << 30, true);
  return st.R;
}

FixRoundsResult fixRoundsIp(const Instance &in, const FixRoundsInput &I, FixRoundsState &st, double ipTime) {
  FixRoundsResult X;
  const double left = I.deadline > 0 ? I.deadline - cg::steadyNow() : 1e9;
  const double tg = st.R.t_graph, tl = st.R.t_lp, ti = st.R.t_ip;
  GfResult G = stageCall(in, I, st, "ip", left, ipTime);
  ipVerdict(G, X, nullptr);
  X.t_graph = st.R.t_graph - tg;
  X.t_lp = st.R.t_lp - tl;
  X.t_ip = st.R.t_ip - ti;
  st.R.ip_verdict = X.ip_verdict;
  return X;
}

void fixRoundsRun(const Instance &in, const FixRoundsInput &I, FixRoundsState &st, int maxUnits, bool ipInline) {
  FixRoundsResult &R = st.R;
  if (st.finished) return;
  const size_t n = in.n();
  auto timeLeft = [&] { return I.deadline > 0 ? I.deadline - cg::steadyNow() : 1e9; };
  auto end = [&](const std::string &verdict) { if (!verdict.empty()) R.verdict = verdict; st.finished = true; };
  if (!st.started) {
    st.started = true;
    // the members (σ-graph, RMP dual, cut dual) on a fresh graph
    GfInput B0 = I.base;
    B0.stage = "none";
    B0.run_ip = false;
    B0.time = std::max(0.01, std::min(B0.time, timeLeft()));
    GfResult G0 = graphFinish(in, B0);
    R.t_graph += G0.t_graph;
    R.sizes = G0.sizes();
    R.arcs_members = G0.item_arcs;
    R.arcs_final = G0.item_arcs;
    // a deadline is "limit"
    if (G0.status != "ok") { end(G0.status == "limit" ? "limit" : G0.status); return; }
    if (G0.verdict == "empty") { R.closed_by = "empty"; R.closed = true; end("closed"); return; }
    st.arcs = G0.item_arcs;
    st.arcsFull = G0.arcs_full;
    R.verdict = "too-large";
    st.S = I.S;
    st.lam = I.lambda;
    st.cols = I.cols;
    st.centre = I.centre;
    st.lpPaths = I.S;   // round 1: the node LP's support and values (targeted variant)
    st.lpW = I.lambda;
  }
  auto weightsOf = [&](const std::vector<double> &l) {
    std::vector<double> g(l.size());
    for (size_t s = 0; s < l.size(); ++s) g[s] = I.weights == "uniform" ? 1.0 : std::max(l[s], 1e-9);
    return g;
  };
  // one (D_S) solve and its intersection; false when the procedure ends (verdict set by the caller)
  auto fixStep = [&](const std::vector<std::vector<int32_t>> &Ss, const std::vector<double> &g, FixRoundLog &L) {
    FixLpInput F;
    F.rhs = I.base.rhs;
    F.cap = I.base.cap;
    F.T = I.base.T;
    F.eps = I.eps;
    F.margin = I.margin;
    F.S = Ss;
    F.g = g;
    F.cols = &st.cols;
    F.centre = st.centre;
    F.deadline = I.deadline > 0 ? std::min(I.deadline, cg::steadyNow() + I.fix_time) : cg::steadyNow() + I.fix_time;
    F.po = I.po;
    FixLpResult P = fixingLP(in, F);
    R.t_fixlp += P.t;
    R.fixlp_iters += P.iters;
    L.s_size = Ss.size();
    L.lp_status = P.status;
    L.lp_iters = P.iters;
    L.t_fixlp = P.t;
    L.obj = P.obj;
    L.dpi = static_cast<double>(P.dpi);
    L.beta = P.beta;
    L.rc_max = P.rc_max;
    L.rc_mean = P.rc_mean;
    L.arcs_before = st.arcs;
    if (P.status == "infeasible-dual" || P.status == "error") { L.arcs_after = st.arcs; return false; }
    if (!P.pi.empty()) st.centre = P.pi;
    GfInput I2 = I.base;
    I2.members.clear();
    GfMember m;
    m.name = "f";
    m.p_int = P.p;
    m.thr_int = P.thr;
    I2.members.push_back(m);
    I2.reuse_graph = true;
    I2.reuse_item_arcs = st.arcs;
    I2.reuse_arcs_full = st.arcsFull;
    I2.force_members = true;
    I2.stage = "none";
    I2.run_ip = false;
    I2.time = std::max(0.01, std::min(I.base.time, timeLeft()));
    GfResult G = graphFinish(in, I2);
    R.t_graph += G.t_graph;
    L.t_graph = G.t_graph;
    if (G.status != "ok") { L.verdict = G.status; return false; }
    st.arcs = G.item_arcs;
    L.arcs_after = st.arcs;
    return true;
  };
  for (int units = 0; units < maxUnits && !st.finished; ++units) {
    FixRoundLog &L = st.L;
    if (st.phase == 0) {   // the round's main fixing LP and its intersection
      const int r = ++st.round;
      if (r > I.rounds) { end("too-large"); break; }
      if (timeLeft() <= 0) { end("limit"); break; }
      L = FixRoundLog();
      L.round = r;
      st.before = st.arcs;
      if (!fixStep(st.S, weightsOf(st.lam), L)) {
        const bool lim = L.verdict == "limit" || (L.lp_status == "limit" && timeLeft() <= 0);
        end(L.lp_status == "infeasible-dual" ? "infeasible-dual" : lim ? "limit" : "error");
        if (L.verdict.empty()) L.verdict = R.verdict;
        if (I.log) I.log(L);
        break;
      }
      R.rounds = r;
      R.arcs_final = st.arcs;
      R.sizes += ";f" + std::to_string(r) + ":" + std::to_string(st.arcs);
      st.tOrd.clear();
      st.tNext = 0;
      // targeted variant: single-path supports of the fractional LP paths with the largest flow
      if (I.targeted && st.arcs > 0 && !st.lpPaths.empty()) {
        for (size_t k = 0; k < st.lpPaths.size(); ++k) if (st.lpW[k] - std::floor(st.lpW[k]) > 1e-6 && std::ceil(st.lpW[k]) - st.lpW[k] > 1e-6) st.tOrd.push_back(k);
        std::stable_sort(st.tOrd.begin(), st.tOrd.end(), [&](size_t a, size_t b) { return st.lpW[a] > st.lpW[b]; });
        if (static_cast<int>(st.tOrd.size()) > I.targeted_arcs) st.tOrd.resize(static_cast<size_t>(I.targeted_arcs));
      }
      st.phase = st.tOrd.empty() ? 2 : 1;
      continue;
    }
    if (st.phase == 1) {   // one targeted LP
      if (st.tNext < st.tOrd.size() && timeLeft() > 0 && st.arcs > 0) {
        FixRoundLog Lt;
        Lt.round = st.round;
        Lt.kind = "target";
        const bool ok = fixStep({st.lpPaths[st.tOrd[st.tNext++]]}, {1.0}, Lt);
        if (I.log) I.log(Lt);
        if (!ok && Lt.lp_status == "error") st.tNext = st.tOrd.size();
        if (st.tNext < st.tOrd.size() && st.arcs > 0) continue;
      }
      R.arcs_final = st.arcs;
      R.sizes += "t:" + std::to_string(st.arcs);
      st.phase = 2;
      continue;
    }
    // the graph stage of the round: the IP (inline) or the arc-flow LP (the next support), the shrink test
    st.phase = 0;
    const int r = st.round;
    const int64_t before = st.before;
    st.lastShrink = before - st.arcs;
    if (st.arcs == 0) { L.verdict = "empty"; if (I.log) I.log(L); R.closed_by = "empty"; R.closed = true; end("closed"); break; }
    if (ipInline && st.arcs <= I.target) {
      GfResult G = stageCall(in, I, st, "ip", timeLeft(), I.ip_time);
      ipVerdict(G, R, &L);
      if (I.log) I.log(L);
      end("");
      break;
    }
    GfResult G = stageCall(in, I, st, "lp", timeLeft(), I.ip_time);
    L.t_lp = G.t_lp;
    L.verdict = G.status != "ok" ? G.status : G.verdict;
    if (G.status != "ok") { if (I.log) I.log(L); end(G.status == "limit" ? "limit" : "error"); break; }
    if (G.verdict == "coverage") { if (I.log) I.log(L); R.closed_by = "coverage"; R.closed = true; end("closed"); break; }
    if (G.verdict == "lp-infeasible") {   // an LP status is no proof; the arc-flow IP decides (cert mip)
      if (I.log) I.log(L);
      GfResult G2 = stageCall(in, I, st, "ip", timeLeft(), I.ip_time);
      ipVerdict(G2, R, nullptr);
      end("");
      break;
    }
    bool haveS = false;
    if (G.verdict == "lp-ok" && !G.paths.empty()) {
      // an integral arc-flow LP solution is a packing (the caller takes R.bins as an incumbent)
      bool integral = true;
      double tot = 0;
      for (double w : G.path_w) { integral &= std::fabs(w - std::round(w)) <= 1e-6; tot += w; }
      if (integral && tot <= static_cast<double>(I.base.T) + 1e-6) {
        R.bins.clear();
        for (size_t k = 0; k < G.paths.size(); ++k)
          for (long t = 0; t < std::lround(G.path_w[k]); ++t) R.bins.push_back(G.paths[k]);
      }
      st.S = G.paths;
      st.lam = G.path_w;
      st.lpPaths = G.paths;
      st.lpW = G.path_w;
      haveS = true;
    } else if (I.forEachCandidate) {   // fallback: the candidates that are paths of the kept graph, their LP's support
      std::vector<std::vector<int32_t>> E;
      I.forEachCandidate([&](const std::vector<int32_t> &a) {
        if (a.size() != n) return;
        int64_t u = 0;
        for (size_t i = 0; i < n; ++i) {
          if (!graphKept(in, static_cast<int>(i), u, a[i])) return;
          u += static_cast<int64_t>(a[i]) * in.w[i];
        }
        E.push_back(a);
      });
      if (!E.empty()) {
        lp::LpOptions lo;
        lo.time_limit = std::max(0.05, std::min(I.lp_time, timeLeft()));
        auto Bk = lp::makeBackend("highs", lo);
        for (size_t i = 0; i < n; ++i) Bk->addRow({}, 'G', static_cast<double>(I.base.rhs[i]));
        for (const auto &a : E) {
          lp::SparseCol sc;
          for (size_t i = 0; i < n; ++i) if (a[i]) { sc.idx.push_back(static_cast<int>(i)); sc.val.push_back(a[i]); }
          Bk->addColumn(sc, 1.0, 1e30);
        }
        if (Bk->solve(false) == lp::Status::Optimal) {
          const auto &x = Bk->primal();
          st.S.clear();
          st.lam.clear();
          for (size_t k = 0; k < E.size(); ++k)
            if (x[k] > 1e-9) { st.S.push_back(E[k]); st.lam.push_back(x[k]); }
          haveS = !st.S.empty();
          if (haveS) { L.verdict += "+pool"; st.lpPaths = st.S; st.lpW = st.lam; }
        }
      }
    }
    if (I.log) I.log(L);
    if (!haveS) { end(timeLeft() <= 0 ? "limit" : "too-large"); break; }
    if (static_cast<double>(before - st.arcs) < I.shrink * static_cast<double>(before)) { end("too-large"); break; }
    if (r == I.rounds) { end("too-large"); break; }
  }
}

}  // namespace lbp::bp
