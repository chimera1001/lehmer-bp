// GraphSearch.cpp — see GraphSearch.h.
#include "lbp/GraphSearch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <unordered_set>

#include "lbp/Kernels.h"
#include "lbp/LpBackend.h"

namespace lbp::bp {
namespace {

__extension__ typedef __int128 i128;

uint64_t hashPat(const std::vector<int32_t> &a) {
  uint64_t h = 1469598103934665603ull;
  for (int32_t v : a) { h ^= static_cast<uint64_t>(static_cast<uint32_t>(v)) + 0x9e3779b97f4a7c15ull; h *= 1099511628211ull; }
  return h;
}

bool usable(const cg::KeptGraph::Arc &x, const std::vector<int64_t> &cap) {
  return x.type < 0 || cap.empty() || x.k <= cap[static_cast<size_t>(x.type)];
}

// the arcs of the path of pattern a in G (empty if a is not a path)
bool walk(const cg::KeptGraph &G, const std::vector<int32_t> &a, std::vector<int32_t> &out) {
  out.clear();
  if (G.arcs.empty() || static_cast<int32_t>(a.size()) != G.n) return false;
  int32_t v = 0;
  while (v != G.term()) {
    const int32_t l = G.layer[static_cast<size_t>(v)];
    const int32_t want = l < G.n ? a[static_cast<size_t>(l)] : 0;
    int32_t ee = -1;
    for (int32_t e = G.first[static_cast<size_t>(v)]; e < G.first[static_cast<size_t>(v) + 1]; ++e) {
      const auto &x = G.arcs[static_cast<size_t>(e)];
      if ((want > 0 && x.type == l && x.k == want) || (want == 0 && x.type < 0)) { ee = e; break; }
    }
    if (ee < 0) return false;
    const int32_t h = G.arcs[static_cast<size_t>(ee)].head;
    for (int32_t t = l + (want > 0 ? 1 : 0); t < G.layer[static_cast<size_t>(h)]; ++t)
      if (a[static_cast<size_t>(t)] != 0) return false;
    out.push_back(ee);
    v = h;
  }
  return true;
}

}  // namespace

GraphCert certifyGraph(const cg::KeptGraph &G, const std::vector<int64_t> &cap, const std::vector<int64_t> &rhs, const std::vector<double> &y,
                       int64_t T) {
  GraphCert C;
  const size_t n = static_cast<size_t>(G.n);
  if (y.size() < n || rhs.size() != n) return C;
  long double s = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(y[i])) return C;
    const int64_t m = cap.empty() ? static_cast<int64_t>(1) << 20 : std::max<int64_t>(0, cap[i]);
    s += static_cast<long double>(std::min<int64_t>(m, 1 << 20)) * std::max(0.0, y[i]);
  }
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
  const int64_t U0 = cg::graphLongest(G, C.p, cap, nullptr, nullptr);
  const i128 U = U0 == cg::kGraphNeg ? 0 : U0;
  const i128 den = std::max<i128>((i128) 1 << b, U);
  if (den > (i128) std::numeric_limits<int64_t>::max()) return C;
  C.U = static_cast<int64_t>(U);
  C.den = static_cast<int64_t>(den);
  i128 thr = D - (i128) (T - 1) * den;
  if (thr > (i128) std::numeric_limits<int64_t>::max() / 2) thr = std::numeric_limits<int64_t>::max() / 2;
  if (thr < (i128) std::numeric_limits<int64_t>::min() / 2) thr = std::numeric_limits<int64_t>::min() / 2;
  C.thr = static_cast<int64_t>(thr);
  C.dpi = static_cast<long double>(D) / static_cast<long double>(den);
  C.beta = static_cast<double>(static_cast<long double>(T) - C.dpi);
  C.piF.resize(n);
  for (size_t i = 0; i < n; ++i) C.piF[i] = static_cast<double>(static_cast<long double>(C.p[i]) / static_cast<long double>(den));
  C.ok = true;
  return C;
}

cg::KeptGraph filterGraph(const cg::KeptGraph &G, const std::vector<int64_t> &p, const std::vector<int64_t> &cap, int64_t thr, int64_t *removed) {
  std::vector<int64_t> F, B;
  cg::graphLongest(G, p, cap, &F, &B);
  std::vector<char> keep(G.arcs.size(), 0);
  for (size_t e = 0; e < G.arcs.size(); ++e) {
    const auto &x = G.arcs[e];
    if (!usable(x, cap)) continue;
    const int64_t f = F[static_cast<size_t>(x.tail)], b = B[static_cast<size_t>(x.head)];
    if (f == cg::kGraphNeg || b == cg::kGraphNeg) continue;
    const int64_t v = x.type >= 0 ? static_cast<int64_t>(x.k) * p[static_cast<size_t>(x.type)] : 0;
    keep[e] = f + v + b >= thr;
  }
  cg::KeptGraph H = G.filter(keep);
  if (removed) *removed = G.itemArcs - H.itemArcs;
  return H;
}

cg::KeptGraph filterGraphReal(const Instance &in, const cg::KeptGraph &G, const std::vector<double> &y, double beta, double rowPlus,
                              const std::vector<int64_t> &cap, int64_t *removed) {
  const size_t n = in.n();
  const double S = std::ldexp(1.0, 30);
  std::vector<int64_t> p(n, 0);
  for (size_t i = 0; i < n && i < y.size(); ++i) {
    if (!std::isfinite(y[i]) || y[i] > 1024) { if (removed) *removed = 0; return G; }
    p[i] = static_cast<int64_t>(std::floor(S * std::max(0.0, y[i])));
  }
  const int64_t thr = static_cast<int64_t>(std::floor(S * (1.0 - std::max(0.0, beta) - std::max(0.0, rowPlus)) - S * 1e-9)) - in.nMax();
  return filterGraph(G, p, cap, thr, removed);
}

bool graphCoverage(const cg::KeptGraph &G, const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap, int64_t T, bool equality) {
  const size_t n = static_cast<size_t>(G.n);
  std::vector<int64_t> kmax(n, 0);
  for (const auto &x : G.arcs)
    if (x.type >= 0 && usable(x, cap) && (!equality || x.k <= rhs[static_cast<size_t>(x.type)]))
      kmax[static_cast<size_t>(x.type)] = std::max<int64_t>(kmax[static_cast<size_t>(x.type)], x.k);
  if (T <= 0) {
    for (size_t i = 0; i < n; ++i) if (rhs[i] > 0) return false;
    return true;
  }
  for (size_t i = 0; i < n; ++i)
    if (rhs[i] > 0 && (kmax[i] == 0 || (i128) kmax[i] * T < rhs[i])) return false;
  return true;
}

std::vector<double> arcFlows(const cg::KeptGraph &G, const std::vector<std::vector<int32_t>> &paths, const std::vector<double> &w) {
  std::vector<double> f(G.arcs.size(), 0.0);
  std::vector<int32_t> arcs;
  for (size_t k = 0; k < paths.size(); ++k)
    if (walk(G, paths[k], arcs))
      for (int32_t e : arcs) f[static_cast<size_t>(e)] += w[k];
  return f;
}

// ---------------------------------------------------------------- the fixing LP relative to G
GFixLpResult fixingLpGraph(const Instance &in, std::shared_ptr<const cg::KeptGraph> Gp, const GFixLpInput &I) {
  GFixLpResult R;
  const cg::KeptGraph &G = *Gp;
  const size_t n = in.n();
  const double t0 = cg::steadyNow();
  auto timeLeft = [&] { return I.deadline > 0 ? I.deadline - cg::steadyNow() : 1e9; };
  if (I.rhs.size() != n || I.cap.size() != n || I.S.size() != I.g.size()) return R;
  const double epsLp = I.margin * I.eps;
  const double Tl = static_cast<double>(I.T) - epsLp;
  std::vector<double> gS(n, 0.0);
  for (size_t s = 0; s < I.S.size(); ++s)
    for (size_t i = 0; i < n; ++i) gS[i] += I.g[s] * I.S[s][i];
  std::vector<double> pi(n, 0.0);
  bool have = false;
  std::string status = "limit";
  if (I.compact) {
    // max Σ g_a (1 - π·a) = const - gS·π  s.t.  f(head) - f(tail) - k π_t >= 0 (usable arcs), f(source) = 0, f(term) <= 1,
    // d̄·π >= T - ε', π in [0, 1], f >= 0
    lp::LpOptions lo;
    lo.time_limit = std::max(0.05, std::min(timeLeft(), 1e6));
    lo.opt_tol = 1e-10;
    lo.method = -1;
    auto B = lp::makeBackend("highs", lo);
    if (!B) return R;
    const int32_t NV = G.nv();
    std::vector<int> arcRow(G.arcs.size(), -1);
    int nr = 0;
    for (size_t e = 0; e < G.arcs.size(); ++e)
      if (usable(G.arcs[e], I.cap)) { arcRow[e] = nr++; B->addRow({}, 'G', 0.0); }
    const int dRow = nr++;
    B->addRow({}, 'G', Tl);
    std::vector<lp::SparseCol> cols(n + static_cast<size_t>(NV));
    for (size_t e = 0; e < G.arcs.size(); ++e) {
      if (arcRow[e] < 0) continue;
      const auto &x = G.arcs[e];
      cols[n + static_cast<size_t>(x.head)].idx.push_back(arcRow[e]);
      cols[n + static_cast<size_t>(x.head)].val.push_back(1.0);
      cols[n + static_cast<size_t>(x.tail)].idx.push_back(arcRow[e]);
      cols[n + static_cast<size_t>(x.tail)].val.push_back(-1.0);
      if (x.type >= 0) { cols[static_cast<size_t>(x.type)].idx.push_back(arcRow[e]); cols[static_cast<size_t>(x.type)].val.push_back(-static_cast<double>(x.k)); }
    }
    std::vector<double> cost(cols.size(), 0.0), ub(cols.size(), 1e30);
    for (size_t i = 0; i < n; ++i) {
      if (I.rhs[i] != 0) { cols[i].idx.push_back(dRow); cols[i].val.push_back(static_cast<double>(I.rhs[i])); }
      cost[i] = gS[i];
      ub[i] = 1.0;
    }
    ub[n + 0] = 0.0;                                  // f(source) = 0
    ub[n + static_cast<size_t>(NV - 1)] = 1.0;        // f(terminal) <= 1
    B->addColumns(cols, cost, ub);
    const lp::Status st = B->solve(false);
    ++R.iters;
    if (st == lp::Status::Infeasible) { R.status = "infeasible-dual"; R.t = cg::steadyNow() - t0; return R; }
    if (st != lp::Status::Optimal) { R.status = st == lp::Status::Limit ? "limit" : "error"; R.t = cg::steadyNow() - t0; return R; }
    const auto &x = B->primal();
    for (size_t i = 0; i < n; ++i) pi[i] = std::max(0.0, x[i]);
    have = true;
    status = "ok";
  } else {
    // (P_S): min Σ λ_a - (T - ε') μ  s.t.  A λ - d̄ μ >= -gS ;  columns = paths of G, priced by the DAG pricer
    lp::LpOptions lo;
    lo.time_limit = std::max(0.05, std::min(timeLeft(), 1e6));
    lo.method = -1;
    lo.opt_tol = 1e-10;
    auto B = lp::makeBackend("highs", lo);
    if (!B) return R;
    for (size_t i = 0; i < n; ++i) B->addRow({}, 'G', -gS[i]);
    {
      lp::SparseCol mu;
      for (size_t i = 0; i < n; ++i) if (I.rhs[i] != 0) { mu.idx.push_back(static_cast<int>(i)); mu.val.push_back(-static_cast<double>(I.rhs[i])); }
      B->addColumn(mu, -Tl, 1e6);
    }
    std::unordered_set<uint64_t> haveCol;
    std::vector<std::vector<int32_t>> local;
    std::vector<int32_t> tmp;
    auto addCol = [&](const std::vector<int32_t> &a, bool generated) {
      if (a.size() != n) return false;
      for (size_t i = 0; i < n; ++i) if (a[i] < 0 || a[i] > I.cap[i]) return false;
      if (!walk(G, a, tmp)) return false;   // a path of G
      if (!haveCol.insert(hashPat(a)).second) return false;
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
    cg::GraphPricer GP(in, Gp, po, I.cap, {}, {}, I.rhs, {}, 10, 0);
    cg::PricerOptions ph = po;   // the split knapsack first; its columns count only when they are paths of G
    ph.split = true;
    ph.harvest = true;
    cg::Pricer KP(in, ph);
    std::vector<cg::Candidate> out;
    for (long it = 0; it < I.max_iters; ++it) {
      if (timeLeft() <= 0) { status = "limit"; break; }
      B->setTimeLimit(std::max(0.01, timeLeft()));   // the fixing LP's solves end with its deadline (the slice)
      const lp::Status st = B->solve(it > 0);
      if (st != lp::Status::Optimal) { status = st == lp::Status::Limit ? "limit" : "error"; break; }
      ++R.iters;
      const auto &du = B->duals();
      for (size_t i = 0; i < n; ++i) pi[i] = std::max(0.0, du[i]);
      have = true;
      out.clear();
      const double tp = cg::steadyNow();
      long added = 0;
      {
        std::vector<cg::Candidate> h;
        KP.exact(pi, pi, h);
        for (const auto &c : h)
          if (c.rc < -po.eps && addCol(c.a, true)) ++added;   // addCol keeps paths of G only
      }
      if (added > 0) { R.t_pricing += cg::steadyNow() - tp; R.cols_added += added; continue; }
      const cg::ExactInfo X = GP.exact(pi, pi, out);
      R.t_pricing += cg::steadyNow() - tp;
      ++R.pricing_calls;
      if (!X.ok) { status = "limit"; break; }
      for (const auto &c : out)
        if (c.rc < -po.eps && addCol(c.a, true)) ++added;
      R.cols_added += added;
      if (added == 0) { status = "ok"; break; }
    }
    // polish (exact at 2^b on G): the LP tolerance leaves ν ~ 1e-9; while T ν > margin ε / 4 the argmax path joins the LP
    if (have && status == "ok") {
      const double nuTarget = I.margin * I.eps / (4.0 * std::max<double>(1.0, static_cast<double>(I.T)));
      for (int k = 0; k < I.max_polish && timeLeft() > 0; ++k) {
        GraphCert C = certifyGraph(G, I.cap, I.rhs, pi, I.T);
        if (!C.ok) break;
        const double nu = static_cast<double>(static_cast<long double>(C.U) / std::ldexp(1.0L, C.bits) - 1.0L);
        if (nu <= nuTarget) break;
        std::vector<int32_t> am;
        cg::graphLongest(G, C.p, I.cap, nullptr, nullptr, &am);
        if (!addCol(am, true)) break;
        const lp::Status st = B->solve(true);
        if (st != lp::Status::Optimal) break;
        const auto &du = B->duals();
        for (size_t i = 0; i < n; ++i) pi[i] = std::max(0.0, du[i]);
      }
    }
    if (I.cols)
      for (const auto &a : local)
        if (I.cols->size() < I.max_cols_keep) I.cols->push_back(a);
  }
  R.stopped = status == "limit";
  if (!have) { R.status = status; R.t = cg::steadyNow() - t0; return R; }
  GraphCert C = certifyGraph(G, I.cap, I.rhs, pi, I.T);
  if (!C.ok || C.dpi < static_cast<long double>(I.T) - static_cast<long double>(I.eps)) {
    R.status = "infeasible-dual";
    R.cert = C;
    R.t = cg::steadyNow() - t0;
    return R;
  }
  double obj = 0, rmax = -1e300, rsum = 0;
  for (size_t s = 0; s < I.S.size(); ++s) {
    long double v = 0;
    for (size_t i = 0; i < n; ++i) if (I.S[s][i]) v += static_cast<long double>(C.p[i]) * I.S[s][i];
    const double rc = static_cast<double>(1.0L - v / static_cast<long double>(C.den));
    obj += I.g[s] * rc;
    rmax = std::max(rmax, rc);
    rsum += rc;
  }
  R.obj = obj;
  R.rc_max = I.S.empty() ? 0 : rmax;
  R.rc_mean = I.S.empty() ? 0 : rsum / static_cast<double>(I.S.size());
  R.cert = C;
  R.status = status;
  R.t = cg::steadyNow() - t0;
  return R;
}

// ---------------------------------------------------------------- the exact arc test
ArcTestResult arcTest(const cg::KeptGraph &G, const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap, int64_t T,
                      const std::vector<int32_t> &arcs, double deadline, double perLpTime, bool ipm) {
  ArcTestResult R;
  const double t0 = cg::steadyNow();
  const size_t n = static_cast<size_t>(G.n);
  const int32_t NV = G.nv();
  auto timeLeft = [&] { return deadline > 0 ? deadline - cg::steadyNow() : 1e9; };
  lp::LpOptions lo;
  lo.time_limit = std::max(0.05, std::min(perLpTime, timeLeft()));
  lo.opt_tol = 1e-10;
  lo.method = -1;
  auto B = lp::makeBackend("highs", lo);
  if (!B) return R;
  // variables: π (n, [0, 1]), f (NV), b (NV); rows per usable arc: f(head) - f(tail) - k π_t >= 0, b(tail) - b(head) - k π_t >= 0
  int nr = 0;
  std::vector<lp::SparseCol> cols(n + 2 * static_cast<size_t>(NV));
  auto F = [&](int32_t v) { return n + static_cast<size_t>(v); };
  auto Bv = [&](int32_t v) { return n + static_cast<size_t>(NV) + static_cast<size_t>(v); };
  for (size_t e = 0; e < G.arcs.size(); ++e) {
    const auto &x = G.arcs[e];
    if (!usable(x, cap)) continue;
    const int rf = nr++, rb = nr++;
    B->addRow({}, 'G', 0.0);
    B->addRow({}, 'G', 0.0);
    cols[F(x.head)].idx.push_back(rf); cols[F(x.head)].val.push_back(1.0);
    cols[F(x.tail)].idx.push_back(rf); cols[F(x.tail)].val.push_back(-1.0);
    cols[Bv(x.tail)].idx.push_back(rb); cols[Bv(x.tail)].val.push_back(1.0);
    cols[Bv(x.head)].idx.push_back(rb); cols[Bv(x.head)].val.push_back(-1.0);
    if (x.type >= 0) {
      cols[static_cast<size_t>(x.type)].idx.push_back(rf); cols[static_cast<size_t>(x.type)].val.push_back(-static_cast<double>(x.k));
      cols[static_cast<size_t>(x.type)].idx.push_back(rb); cols[static_cast<size_t>(x.type)].val.push_back(-static_cast<double>(x.k));
    }
  }
  std::vector<double> base(cols.size(), 0.0), ub(cols.size(), 1e30);
  for (size_t i = 0; i < n; ++i) { base[i] = -static_cast<double>(rhs[i]); ub[i] = 1.0; }
  ub[F(0)] = 0.0;
  ub[F(NV - 1)] = 1.0;
  ub[Bv(NV - 1)] = 0.0;
  B->addColumns(cols, base, ub);
  std::vector<int64_t> Fi, Bi;
  bool first = true;
  for (int32_t e : arcs) {
    if (timeLeft() <= 0) { R.status = "limit"; break; }
    const auto &x = G.arcs[static_cast<size_t>(e)];
    if (x.type < 0 || !usable(x, cap)) continue;
    // objective: min f(tail) + k π_t + b(head) - d̄·π   (θ = 1 - T - obj)
    std::vector<std::pair<int, double>> changed = {{static_cast<int>(x.type), base[static_cast<size_t>(x.type)] + x.k},
                                                   {static_cast<int>(F(x.tail)), 1.0}, {static_cast<int>(Bv(x.head)), 1.0}};
    for (const auto &c : changed) B->setColCost(c.first, c.second);
    const lp::Status st = ipm ? B->solveInterior() : B->solve(!first);
    first = false;
    R.lp_iters += B->iterations();
    for (const auto &c : changed) B->setColCost(c.first, base[static_cast<size_t>(c.first)]);
    ++R.tested;
    if (st != lp::Status::Optimal) { R.theta.push_back(-std::numeric_limits<double>::infinity()); if (st == lp::Status::Limit) { R.status = "limit"; break; } continue; }
    const double theta = 1.0 - static_cast<double>(T) - B->objective();
    R.theta.push_back(theta);
    if (theta <= 1e-9) continue;
    const auto &xs = B->primal();
    std::vector<double> y(xs.begin(), xs.begin() + static_cast<long>(n));
    GraphCert C = certifyGraph(G, cap, rhs, y, T);
    if (!C.ok) continue;
    cg::graphLongest(G, C.p, cap, &Fi, &Bi);
    const int64_t f = Fi[static_cast<size_t>(x.tail)], b = Bi[static_cast<size_t>(x.head)];
    if (f == cg::kGraphNeg || b == cg::kGraphNeg || f + static_cast<int64_t>(x.k) * C.p[static_cast<size_t>(x.type)] + b < C.thr) {
      ++R.removable;
      R.certs.push_back(std::move(C));
    }
  }
  if (R.status != "limit") R.status = "ok";
  R.t = cg::steadyNow() - t0;
  return R;
}

GfResult arcFlowGraph(const Instance &in, const cg::KeptGraph &G, const std::vector<int64_t> &rhs, const std::vector<int64_t> &cap, int64_t T,
                      bool equality, const std::string &stage, double time, long presolveMax, long maxPaths) {
  GfInput I;
  I.rhs = rhs;
  I.cap = cap;
  I.T = T;
  I.equality = equality;
  I.ip_time = time;
  I.lp_time = time;
  I.ip_max_arcs = 1L << 40;
  I.lp_max_arcs = 1L << 40;
  I.presolve_max_arcs = presolveMax;
  I.lp_max_paths = maxPaths;
  std::vector<cg::KeptGraph::Arc> A;
  A.reserve(G.arcs.size());
  for (const auto &x : G.arcs)
    if (usable(x, cap)) A.push_back(x);
  return graphArcFlow(in, I, A, G.nv(), stage == "lp");
}

std::vector<SepCut> separateTriples(const std::vector<std::pair<std::vector<int32_t>, double>> &sol, const std::vector<int64_t> &rhs, int maxCuts,
                                    const std::vector<cg::SrRow> &existing, double deadline, double tol, SepStats *st) {
  const double t0 = cg::steadyNow();
  SepStats S;
  std::vector<SepCut> out;
  const size_t n = rhs.size();
  // the fractional support's types
  std::vector<char> frac(n, 0);
  for (const auto &c : sol) {
    const double f = c.second - std::floor(c.second);
    if (f <= 1e-6 || f >= 1 - 1e-6) continue;
    for (size_t i = 0; i < n; ++i) if (c.first[i] > 0) frac[i] = 1;
  }
  std::vector<int> T;
  std::vector<int> pos(n, -1);
  for (size_t i = 0; i < n; ++i) if (frac[i] && rhs[i] > 0) { pos[i] = static_cast<int>(T.size()); T.push_back(static_cast<int>(i)); }
  const size_t m = T.size();
  S.types = static_cast<long>(m);
  if (m < 3) { if (st) { S.t = cg::steadyNow() - t0; *st = S; } return out; }
  // per candidate type: (column, count); pair weights P, half weights H
  std::vector<std::vector<std::pair<int, int32_t>>> colsOf(m);
  std::vector<double> P(m * m, 0.0), H(m, 0.0);
  std::vector<int> loc;
  for (size_t k = 0; k < sol.size(); ++k) {
    const double x = sol[k].second;
    if (x <= 1e-12) continue;
    loc.clear();
    for (size_t i = 0; i < n; ++i)
      if (sol[k].first[i] > 0 && pos[i] >= 0) {
        loc.push_back(pos[i]);
        colsOf[static_cast<size_t>(pos[i])].emplace_back(static_cast<int>(k), sol[k].first[i]);
        H[static_cast<size_t>(pos[i])] += x * static_cast<double>(sol[k].first[i] / 2);
      }
    for (size_t a = 0; a < loc.size(); ++a)
      for (size_t b = a + 1; b < loc.size(); ++b) {
        P[static_cast<size_t>(loc[a]) * m + static_cast<size_t>(loc[b])] += x;
        P[static_cast<size_t>(loc[b]) * m + static_cast<size_t>(loc[a])] += x;
      }
  }
  std::set<std::vector<int>> have;
  for (const auto &c : existing) have.insert(c.S);
  std::vector<int32_t> cnt(sol.size(), 0);
  std::vector<int> touched;
  std::vector<SepCut> all;
  bool timeout = false;
  for (size_t a = 0; a < m && !timeout; ++a) {
    if (deadline > 0 && cg::steadyNow() > deadline) { timeout = true; break; }
    for (size_t b = a + 1; b < m; ++b) {
      const double pab = P[a * m + b];
      for (size_t c = b + 1; c < m; ++c) {
        ++S.triples;
        const int64_t r = (rhs[static_cast<size_t>(T[a])] + rhs[static_cast<size_t>(T[b])] + rhs[static_cast<size_t>(T[c])]) / 2;
        const double upper = pab + P[a * m + c] + P[b * m + c] + H[a] + H[b] + H[c];
        if (upper <= static_cast<double>(r) + tol) continue;
        ++S.evaluated;
        touched.clear();
        for (size_t q : {a, b, c})
          for (const auto &e : colsOf[q]) {
            if (cnt[static_cast<size_t>(e.first)] == 0) touched.push_back(e.first);
            cnt[static_cast<size_t>(e.first)] += e.second;
          }
        double lhs = 0;
        for (int k : touched) { lhs += sol[static_cast<size_t>(k)].second * static_cast<double>(cnt[static_cast<size_t>(k)] / 2); cnt[static_cast<size_t>(k)] = 0; }
        const double v = lhs - static_cast<double>(r);
        if (v <= tol) continue;
        std::vector<int> Sx = {T[a], T[b], T[c]};
        if (have.count(Sx)) continue;
        ++S.violated;
        SepCut sc;
        sc.cut.S = Sx;
        sc.cut.rhs = static_cast<double>(r);
        sc.viol = v;
        all.push_back(std::move(sc));
      }
    }
  }
  std::stable_sort(all.begin(), all.end(), [](const SepCut &x, const SepCut &y) { return x.viol > y.viol; });
  if (static_cast<int>(all.size()) > maxCuts) all.resize(static_cast<size_t>(maxCuts));
  S.timeout = timeout;
  S.t = cg::steadyNow() - t0;
  if (st) *st = S;
  return all;
}

std::vector<SepCut> separateRank1(const std::vector<std::pair<std::vector<int32_t>, double>> &sol, const std::vector<int64_t> &rhs, int maxCuts,
                                  const std::vector<cg::SrRow> &existing, double deadline, int sizes, double tol, SepStats *st, int nbr,
                                  long long complete45) {
  SepStats S;
  std::vector<SepCut> all = separateTriples(sol, rhs, maxCuts, existing, deadline, tol, &S);
  const double t0 = cg::steadyNow();
  if (sizes == 345 && !(deadline > 0 && cg::steadyNow() > deadline)) {
    const size_t n = rhs.size();
    std::vector<char> frac(n, 0);
    std::vector<size_t> fcols;   // fractional columns
    for (size_t k = 0; k < sol.size(); ++k) {
      const double f = sol[k].second - std::floor(sol[k].second);
      if (sol[k].second <= 1e-12) continue;
      if (f > 1e-6 && f < 1 - 1e-6) for (size_t i = 0; i < n; ++i) if (sol[k].first[i] > 0) frac[i] = 1;
    }
    std::vector<int> pos(n, -1), T;
    for (size_t i = 0; i < n; ++i) if (frac[i] && rhs[i] > 0) { pos[i] = static_cast<int>(T.size()); T.push_back(static_cast<int>(i)); }
    const size_t m = T.size();
    // per candidate type: (column, count) over every column with x > 0 (the lhs counts every column)
    std::vector<std::vector<std::pair<int, int32_t>>> colsOf(m);
    for (size_t k = 0; k < sol.size(); ++k) {
      if (sol[k].second <= 1e-12) continue;
      for (size_t i = 0; i < n; ++i)
        if (sol[k].first[i] > 0 && pos[i] >= 0) colsOf[static_cast<size_t>(pos[i])].emplace_back(static_cast<int>(k), sol[k].first[i]);
    }
    // co-occurrence weights over the fractional columns
    std::vector<std::vector<std::pair<double, int>>> nb(m), nbAll(m);
    {
      std::vector<double> wsum(m, 0.0);
      std::vector<int> seen;
      std::vector<int> loc;
      for (size_t a = 0; a < m; ++a) {
        seen.clear();
        for (const auto &e : colsOf[a]) {
          const double x = sol[static_cast<size_t>(e.first)].second;
          const double f = x - std::floor(x);
          if (f <= 1e-6 || f >= 1 - 1e-6) continue;
          const auto &col = sol[static_cast<size_t>(e.first)].first;
          for (size_t i = 0; i < n; ++i) {
            const int b = pos[i];
            if (col[i] <= 0 || b < 0 || static_cast<size_t>(b) == a) continue;
            if (wsum[static_cast<size_t>(b)] == 0) seen.push_back(b);
            wsum[static_cast<size_t>(b)] += x;
          }
        }
        for (int b : seen) { nb[a].emplace_back(-wsum[static_cast<size_t>(b)], b); wsum[static_cast<size_t>(b)] = 0; }
        std::stable_sort(nb[a].begin(), nb[a].end());
        if (complete45 > 0) nbAll[a] = nb[a];   // N1: the whole neighbourhood
        if (static_cast<int>(nb[a].size()) > nbr) nb[a].resize(static_cast<size_t>(nbr));
      }
    }
    std::set<std::vector<int>> have;   // existing cuts by (types, numerators, q)
    auto key = [](const cg::SrRow &r) {
      std::vector<int> k = r.S;
      k.push_back(-1);
      for (size_t e = 0; e < r.S.size(); ++e) k.push_back(r.mult(e));
      k.push_back(-r.q);
      return k;
    };
    for (const auto &c : existing) have.insert(key(c));
    std::unordered_set<uint64_t> done;   // evaluated type sets (hash of the sorted positions)
    std::vector<int32_t> cnt0(sol.size(), 0);
    std::vector<int> touched;
    std::vector<SepCut> more;
    bool timeout = false;
    bool pass2 = false;   // N1: the complete pass looks the first pass's sets up without inserting
    auto evalSet = [&](std::vector<int> P) {   // P: positions in T, sorted
      uint64_t h = 1469598103934665603ULL;
      for (int p : P) { h ^= static_cast<uint64_t>(p) + 0x9e3779b97f4a7c15ULL; h *= 1099511628211ULL; }
      h ^= P.size();
      if (pass2 ? done.count(h) > 0 : !done.insert(h).second) return;
      ++S.sets45;
      const size_t k = P.size();
      std::vector<int> types(k);
      for (size_t e = 0; e < k; ++e) types[e] = T[static_cast<size_t>(P[e])];
      // per touched column: its counts on the k types
      touched.clear();
      std::vector<std::array<int32_t, 5>> cc;
      std::vector<int> slot;
      for (size_t e = 0; e < k; ++e)
        for (const auto &c : colsOf[static_cast<size_t>(P[e])]) {
          int &s = cnt0[static_cast<size_t>(c.first)];
          if (s == 0) { touched.push_back(c.first); cc.push_back({0, 0, 0, 0, 0}); s = static_cast<int>(cc.size()); }
          cc[static_cast<size_t>(s - 1)][e] = c.second;
        }
      for (int c : touched) cnt0[static_cast<size_t>(c)] = 0;
      const int rot = k == 4 ? 4 : 1;
      for (int r = 0; r < rot; ++r) {
        cg::SrRow cut;
        cut.S = types;
        cut.q = 3;
        cut.u.assign(k, 1);
        if (k == 4) cut.u[static_cast<size_t>(r)] = 2;
        int64_t rr = 0;
        for (size_t e = 0; e < k; ++e) rr += static_cast<int64_t>(cut.u[e]) * rhs[static_cast<size_t>(types[e])];
        rr /= 3;
        double lhs = 0;
        for (size_t t = 0; t < touched.size(); ++t) {
          int64_t s = 0;
          for (size_t e = 0; e < k; ++e) s += static_cast<int64_t>(cut.u[e]) * cc[t][e];
          if (s >= 3) lhs += sol[static_cast<size_t>(touched[t])].second * static_cast<double>(s / 3);
        }
        const double v = lhs - static_cast<double>(rr);
        if (v <= tol) continue;
        cut.rhs = static_cast<double>(rr);
        if (have.count(key(cut))) continue;
        ++(k == 4 ? S.violated4 : S.violated5);
        more.push_back({cut, v});
      }
    };
    for (size_t a = 0; a < m && !timeout; ++a) {
      if (deadline > 0 && cg::steadyNow() > deadline) { timeout = true; break; }
      const auto &N = nb[a];
      const size_t L = N.size();
      for (size_t i1 = 0; i1 < L; ++i1)
        for (size_t i2 = i1 + 1; i2 < L; ++i2)
          for (size_t i3 = i2 + 1; i3 < L; ++i3) {
            std::vector<int> P4 = {static_cast<int>(a), N[i1].second, N[i2].second, N[i3].second};
            std::sort(P4.begin(), P4.end());
            evalSet(P4);
            for (size_t i4 = i3 + 1; i4 < L; ++i4) {
              std::vector<int> P5 = {static_cast<int>(a), N[i1].second, N[i2].second, N[i3].second, N[i4].second};
              std::sort(P5.begin(), P5.end());
              evalSet(P5);
            }
          }
    }
    if (complete45 > 0 && !timeout) {   // N1: the complete pass over every anchor's whole neighbourhood
      pass2 = true;
      std::vector<std::vector<char>> adj(m, std::vector<char>(m, 0));
      for (size_t a = 0; a < m; ++a)
        for (const auto &e : nbAll[a]) adj[a][static_cast<size_t>(e.second)] = 1;
      // S is generated by its first member (position order) adjacent to every other member
      auto canonical = [&](int a, const int *mem, int k) {
        for (int x = 0; x < k; ++x) {
          const int b = mem[x];
          if (b >= a) continue;
          bool all = true;
          for (int y = 0; y < k && all; ++y) if (y != x) all = adj[static_cast<size_t>(b)][static_cast<size_t>(mem[y])] != 0;
          if (all && adj[static_cast<size_t>(b)][static_cast<size_t>(a)]) return false;
        }
        return true;
      };
      long long work = 0;
      bool capped = false;
      for (size_t a = 0; a < m && !capped && !timeout; ++a) {
        if (deadline > 0 && cg::steadyNow() > deadline) { timeout = true; break; }
        const auto &N = nbAll[a];
        const size_t L = N.size();
        for (size_t i1 = 0; i1 < L && !capped; ++i1)
          for (size_t i2 = i1 + 1; i2 < L && !capped; ++i2)
            for (size_t i3 = i2 + 1; i3 < L && !capped; ++i3) {
              int mem4[3] = {N[i1].second, N[i2].second, N[i3].second};
              if (++work > complete45) { capped = true; break; }
              if (canonical(static_cast<int>(a), mem4, 3)) {
                std::vector<int> P4 = {static_cast<int>(a), mem4[0], mem4[1], mem4[2]};
                std::sort(P4.begin(), P4.end());
                evalSet(P4);
              }
              for (size_t i4 = i3 + 1; i4 < L; ++i4) {
                int mem5[4] = {N[i1].second, N[i2].second, N[i3].second, N[i4].second};
                if (++work > complete45) { capped = true; break; }
                if (!canonical(static_cast<int>(a), mem5, 4)) continue;
                std::vector<int> P5 = {static_cast<int>(a), mem5[0], mem5[1], mem5[2], mem5[3]};
                std::sort(P5.begin(), P5.end());
                evalSet(P5);
              }
            }
      }
      S.work45 = work;
      S.capped45 = capped;
    }
    S.timeout = S.timeout || timeout;
    S.violated += static_cast<long>(more.size());
    for (auto &c : more) all.push_back(std::move(c));
    std::stable_sort(all.begin(), all.end(), [](const SepCut &x, const SepCut &y) { return x.viol > y.viol; });
    if (static_cast<int>(all.size()) > maxCuts) all.resize(static_cast<size_t>(maxCuts));
  }
  S.t += cg::steadyNow() - t0;
  if (st) *st = S;
  return all;
}

}  // namespace lbp::bp
