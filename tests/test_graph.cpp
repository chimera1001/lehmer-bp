// test_graph.cpp — and (the search on the kept graph,
// ). Tiny instances, brute force over the paths of G:
//  (i)   the DAG pricer (GraphPricer) equals brute force over the node's paths of G: caps, excluded / forced types (ranges
//        through the rules), Ryan-Foster rules (apart / together), pair and count rows with duals, bounded patterns,
//        subset-row cuts; with the exact cutwidth limit varied (0..12 bits: the lazy B&B decides the relaxed rules); the
//        harvested paths are distinct paths of the node set with rc < -eps; KeptGraph::filter keeps exactly the paths
//        whose arcs are kept.
//  (iv)  G-relative fixing (fixingLpGraph, CG and compact forms, uniform weights, the exact certificate) and the exact arc
//        tests never remove a path of a solution with <= T bins (brute force over the multisets of paths);
// (vi): arcs with flow >= 1 in an LP solution of value <= T over G are never removed;
// (v): the arc test's θ* (compact LP over G) equals the explicit LP over the paths of G (max min_{a∋e} rc(a) - β
// over the G-feasible duals) to 1e-9 on 200 instances, and no point of a dual grid exceeds it; the dual form (
//        (4)): z_e, the LP over G with at least one unit of flow through e (column generation with the DAG pricer), equals
//        θ* + T to 1e-9;
//  (ii)  the search on G (bp::solve, space = graph, alternation): AI-like instances started at UB = OPT + 1 end with OPT bins,
//        ANI-like instances (sigma = 0, no perfect packing) are proved at UB = OPT; every graph the root holds keeps every
//        pattern of every solution with <= T bins (hook); variants: primal side off (the tree on G must find the packing),
//        DFS dive off, arc tests off, cuts on G at the root / in the tree, the compact fixing LP;
//  (iii) validity after the incumbent improves mid-search (T decreases): the graphs passed to the hook stay valid for the
//        smaller T (checked against the solutions with <= T' bins).
// Argument: scale factor (default 1).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "lbp/BranchPrice.h"
#include "lbp/ColGen.h"
#include "lbp/ColumnPool.h"
#include "lbp/GraphFinish.h"
#include "lbp/GraphPricer.h"
#include "lbp/GraphSearch.h"
#include "lbp/GCheck.h"
#include "lbp/LpBackend.h"
#include "lbp/Pricer.h"
#include "lbp/Readers.h"

using namespace lbp;

static long fails = 0, checks = 0;
#define FAIL(...) do { std::fprintf(stderr, "FAIL " __VA_ARGS__); std::fputc('\n', stderr); ++fails; } while (0)

static std::mt19937_64 rng(1616);
static int64_t uni(int64_t lo, int64_t hi) { return lo + (int64_t) (rng() % (uint64_t) (hi - lo + 1)); }
static double unif() { return (double) (rng() >> 11) * 0x1.0p-53; }

static Instance tiny(int nmax, int64_t dmax, int64_t cmin = 10, int64_t cmax = 60) {
  while (true) {
    Instance in;
    in.c = uni(cmin, cmax);
    int n = (int) uni(2, nmax);
    std::set<int64_t> used;
    for (int i = 0; i < n; ++i) {
      int64_t w = uni(1, in.c);
      if (!used.insert(w).second) continue;
      in.w.push_back(w);
      in.d.push_back(uni(1, dmax));
    }
    aggregate(in);
    in.name = "tiny";
    if (in.n() >= 2) return in;
  }
}

static void patterns(const Instance &in, const std::vector<int64_t> &cap, std::vector<std::vector<int32_t>> &out) {
  std::vector<int32_t> a(in.n(), 0);
  std::function<void(size_t, int64_t)> rec = [&](size_t j, int64_t left) {
    if (j == in.n()) {
      bool nz = false;
      for (int v : a) nz |= v != 0;
      if (nz) out.push_back(a);
      return;
    }
    for (int64_t t = 0; t <= cap[j] && t * in.w[j] <= left; ++t) { a[j] = (int32_t) t; rec(j + 1, left - t * in.w[j]); }
    a[j] = 0;
  };
  rec(0, in.c);
}

// a random kept graph of the instance: a value member with random profits and threshold (or a σ member), extracted
static bool randomGraph(const Instance &in, const std::vector<int64_t> &cap, cg::KeptGraph &G, int mode) {
  const size_t n = in.n();
  bp::GfInput I;
  I.rhs.assign(in.d.begin(), in.d.end());
  I.cap = cap;
  I.T = 1;
  bp::GfMember m;
  if (mode == 0) {   // load: patterns with load >= thr
    m.name = "sigma";
    m.load = true;
    m.m1 = cg::maxPatternLoad(in);
    m.sigma = uni(0, std::max<int64_t>(0, m.m1 / 3));
  } else {
    m.name = "v";
    m.p_int.resize(n);
    for (size_t i = 0; i < n; ++i) m.p_int[i] = uni(0, 20);
    m.thr_int = uni(0, 40);
  }
  I.members.push_back(m);
  I.stage = "none";
  I.run_ip = false;
  bp::GfResult R = bp::graphFinish(in, I);
  if (R.status != "ok") { std::fprintf(stderr, "randomGraph: status %s\n", R.status.c_str()); return false; }
  if (R.item_arcs == 0) { G = cg::KeptGraph(); G.n = (int32_t) n; G.c = in.c; G.layer = {0, (int32_t) n}; G.load = {0, -1}; G.first = {0, 0, 0}; return true; }
  const bool ok = bp::extractGraph(in, cap, 0, 10, G);
  if (!ok) std::fprintf(stderr, "randomGraph: extract failed (item arcs %lld)\n", (long long) R.item_arcs);
  return ok;
}

// ---------------------------------------------------------------- (i) the DAG pricer
static void testPricer(int count) {
  long done = 0, withRules = 0, withCuts = 0, relaxedCalls = 0, bounded = 0, noPath = 0;
  for (int t = 0; done < count && t < 20 * count; ++t) {
    Instance in = t % 5 == 4 ? tiny(10, 2, 20, 80) : tiny(7, 3);
    const size_t n = in.n();
    std::vector<int64_t> cap0(n);
    for (size_t i = 0; i < n; ++i) cap0[i] = std::min(in.d[i], in.c / in.w[i]);
    cg::KeptGraph G0;
    if (!randomGraph(in, cap0, G0, (int) (t % 3 == 0 ? 0 : 1))) { FAIL("pricer %d: graph", t); continue; }
    auto Gp = std::make_shared<cg::KeptGraph>(G0);
    // the paths of G: brute force over the patterns, and the graph's own enumeration
    std::vector<std::vector<int32_t>> P, Pall;
    patterns(in, cap0, Pall);
    for (const auto &a : Pall) if (Gp->hasPath(a)) P.push_back(a);
    {
      std::set<std::vector<int32_t>> E;
      Gp->forEachPath([&](const std::vector<int32_t> &a) { bool z = true; for (int32_t v : a) z &= v == 0; if (!z) E.insert(a); });
      ++checks;
      if (E != std::set<std::vector<int32_t>>(P.begin(), P.end())) { FAIL("pricer %d: forEachPath (%zu) != hasPath set (%zu)", t, E.size(), P.size()); continue; }
      // an empty pattern (the all-skip path) is not a column: drop it from the comparison set (P has no zero pattern)
    }
    ++done;
    // the node: caps, residual demands, rows, cuts, bounded patterns
    std::vector<int64_t> cap = cap0, dem(in.d.begin(), in.d.end());
    for (size_t i = 0; i < n; ++i) if (uni(0, 4) == 0) cap[i] = uni(0, cap[i]);
    for (size_t i = 0; i < n; ++i) if (uni(0, 3) == 0) dem[i] = 1;
    std::vector<cg::PairRow> rows;
    const int nr = (int) uni(0, t % 5 == 4 ? 8 : 4);
    for (int r = 0; r < nr; ++r) {
      cg::PairRow p;
      if (uni(0, 3) == 0) {   // count row
        p.i = p.j = (int) uni(0, (int64_t) n - 1);
        p.k = (int) uni(1, 2);
      } else {
        p.i = (int) uni(0, (int64_t) n - 2);
        p.j = (int) uni(p.i + 1, (int64_t) n - 1);
      }
      p.sense = uni(0, 1) ? 'L' : 'G';
      p.rhs = (double) uni(0, 2);
      rows.push_back(p);
    }
    std::vector<cg::SrRow> cuts;
    if (n >= 3 && t % 2 == 0) {
      const int ncut = (int) uni(1, t % 5 == 4 ? 10 : 4);
      for (int c = 0; c < ncut; ++c) {
        std::set<int> S;
        while ((int) S.size() < std::min<int>(3, (int) n)) S.insert((int) uni(0, (int64_t) n - 1));
        cg::SrRow cr;
        cr.S.assign(S.begin(), S.end());
        cr.rhs = 1;
        cuts.push_back(cr);
      }
    }
    if (!rows.empty()) ++withRules;
    if (!cuts.empty()) ++withCuts;
    // the node set (brute force): paths of G with a <= cap (hard count rows lower it), the Ryan-Foster rules, not bounded
    std::vector<int64_t> capN = cap;
    for (const auto &p : rows)
      if (p.k > 0 && p.sense == 'L' && p.rhs <= 1e-9) capN[(size_t) p.i] = std::min<int64_t>(capN[(size_t) p.i], p.k - 1);
    auto inNode = [&](const std::vector<int32_t> &a) {
      for (size_t i = 0; i < n; ++i) if (a[i] > capN[i]) return false;
      for (const auto &p : rows) {
        if (p.k > 0) continue;
        const bool hi = a[(size_t) p.i] > 0, hj = a[(size_t) p.j] > 0;
        if (p.sense == 'L' && p.rhs <= 1e-9 && hi && hj && cap[(size_t) p.i] > 0 && cap[(size_t) p.j] > 0) return false;
        if (p.sense == 'G' && p.rhs >= 1 - 1e-9 && dem[(size_t) p.i] == 1 && dem[(size_t) p.j] == 1 && hi != hj) return false;
      }
      return true;
    };
    std::vector<std::vector<int32_t>> node;
    for (const auto &a : P) if (inNode(a)) node.push_back(a);
    std::vector<cg::BoundedCol> F;
    if (!node.empty() && t % 3 == 1) {
      const int nf = (int) uni(1, std::min<int64_t>(4, (int64_t) node.size()));
      for (int f = 0; f < nf; ++f) F.push_back({node[(size_t) uni(0, (int64_t) node.size() - 1)], 0.0});
      ++bounded;
    }
    std::set<std::vector<int32_t>> Fs;
    for (const auto &f : F) Fs.insert(f.a);
    // duals over [items | rows | cuts] of the right signs (q: the pricing point; y = q here)
    std::vector<double> q(n + rows.size() + cuts.size());
    for (size_t i = 0; i < n; ++i) q[i] = unif() * 0.6;
    for (size_t r = 0; r < rows.size(); ++r) q[n + r] = (rows[r].sense == 'L' ? -1 : 1) * unif() * 0.3 * (uni(0, 3) ? 1 : 0);
    for (size_t c = 0; c < cuts.size(); ++c) q[n + rows.size() + c] = -unif() * 0.3;
    auto value = [&](const std::vector<int32_t> &a) {
      double v = 0;
      for (size_t i = 0; i < n; ++i) v += a[i] * q[i];
      for (size_t r = 0; r < rows.size(); ++r) if (cg::rowHits(rows[r], a)) v += q[n + r];
      for (size_t c = 0; c < cuts.size(); ++c) v += q[n + rows.size() + c] * (double) cg::srCoef(cuts[c], a);
      return v;
    };
    double best = -1e300;
    for (const auto &a : node) if (!Fs.count(a)) best = std::max(best, value(a));
    cg::PricerOptions po;
    po.eps = 1e-9;
    po.pair_bb_cap = 1000000;
    const int bits = (int) uni(0, 3) == 0 ? (int) uni(0, 2) : 12;
    cg::GraphPricer GP(in, Gp, po, cap, rows, F, dem, cuts, (int) uni(1, 10), bits);
    if (t % 7 == 3) GP.setDpBudget((double) uni(0, 60));   // the DP budget relaxes rules (lazy B&B)
    std::vector<cg::Candidate> out;
    if (std::getenv("DBG_T") && std::atoi(std::getenv("DBG_T")) == t) setenv("LBP_DEBUG_GP", "1", 1); else unsetenv("LBP_DEBUG_GP");
    cg::ExactInfo X = GP.exact(q, q, out);
    if (bits < 12) ++relaxedCalls;
    ++checks;
    if (!X.ok) { FAIL("pricer %d: not ok", t); continue; }
    if (best == -1e300) {
      ++noPath;
      ++checks;
      if (!out.empty()) FAIL("pricer %d: candidates without a node path", t);
      continue;
    }
    ++checks;
    if (X.nuBar < best - 1 - 1e-12) FAIL("pricer %d: nuBar %.15g below the true max - 1 = %.15g (bits %d)", t, X.nuBar, best - 1, bits);
    ++checks;
    if (X.nuBar > best - 1 + 1e-9) FAIL("pricer %d: nuBar %.15g not tight (max - 1 = %.15g, bits %d, exact %d)", t, X.nuBar, best - 1, bits, GP.lastExact());
    ++checks;
    if (!GP.lastArgmax().empty() && std::fabs(value(GP.lastArgmax()) - best) > 1e-9) FAIL("pricer %d: argmax value %.12g != %.12g", t, value(GP.lastArgmax()), best);
    std::set<std::vector<int32_t>> seen;
    for (const auto &c : out) {
      ++checks;
      const bool ok = std::find(node.begin(), node.end(), c.a) != node.end() && !Fs.count(c.a) && seen.insert(c.a).second;
      if (!ok) { FAIL("pricer %d: harvested pattern not a distinct node path", t); break; }
      ++checks;
      if (std::fabs(c.rc - (1 - value(c.a))) > 1e-9 || c.rc >= -1e-9) FAIL("pricer %d: candidate rc %.12g (value %.12g)", t, c.rc, value(c.a));
    }
    // the best path prices out iff best > 1 + eps: then a candidate must be returned
    ++checks;
    if (best > 1 + 1e-7 && out.empty()) FAIL("pricer %d: best %.9f > 1 but no candidate", t, best);
    // filter: keep a random subset of the arcs; the filtered graph's paths are exactly the paths of G using kept arcs only
    if (t % 4 == 0 && !Gp->arcs.empty()) {
      std::vector<char> keep(Gp->arcs.size());
      for (auto &k : keep) k = uni(0, 4) != 0;
      cg::KeptGraph H = Gp->filter(keep);
      std::set<std::vector<int32_t>> E;
      H.forEachPath([&](const std::vector<int32_t> &a) { E.insert(a); });   // (the empty path included on both sides)
      // the paths of G that use kept arcs only (walk G)
      std::set<std::vector<int32_t>> W;
      std::vector<int32_t> a(n, 0);
      std::function<void(int32_t)> rec = [&](int32_t v) {
        if (v == Gp->term()) { W.insert(a); return; }
        for (int32_t e = Gp->first[(size_t) v]; e < Gp->first[(size_t) v + 1]; ++e) {
          if (!keep[(size_t) e]) continue;
          const auto &x = Gp->arcs[(size_t) e];
          if (x.type >= 0) a[(size_t) x.type] += x.k;
          rec(x.head);
          if (x.type >= 0) a[(size_t) x.type] -= x.k;
        }
      };
      rec(0);
      ++checks;
      if (E != W) FAIL("filter %d: %zu paths vs %zu expected", t, E.size(), W.size());
      for (const auto &p : W) {
        ++checks;
        if (!H.hasPath(p)) { FAIL("filter %d: hasPath false on a kept path", t); break; }
      }
    }
  }
  std::printf("graph pricer (i): %ld tiny nodes (%ld with rows, %ld with cuts, %ld with bounded patterns, %ld with relaxed rules, %ld without a node path)\n",
              done, withRules, withCuts, bounded, relaxedCalls, noPath);
}

// ---------------------------------------------------------------- helpers: brute force over the paths of G
struct Brute {
  const Instance &in;
  std::vector<std::vector<int32_t>> P;
  std::map<std::vector<int64_t>, int> memo;
  explicit Brute(const Instance &i, bool pats = true) : in(i) {
    std::vector<int64_t> cap(in.n());
    for (size_t k = 0; k < in.n(); ++k) cap[k] = std::min(in.d[k], in.c / in.w[k]);
    if (pats) patterns(in, cap, P);
  }
  int opt(const std::vector<int64_t> &d) {
    bool zero = true;
    for (auto v : d) zero &= v <= 0;
    if (zero) return 0;
    auto it = memo.find(d);
    if (it != memo.end()) return it->second;
    int best = 1 << 30;
    size_t f = 0;
    while (d[f] <= 0) ++f;
    for (const auto &a : P) {
      if (a[f] == 0) continue;
      bool useful = true;
      for (size_t i = 0; i < d.size(); ++i) useful &= a[i] <= std::max<int64_t>(d[i], 0);
      if (!useful) continue;
      std::vector<int64_t> r = d;
      for (size_t i = 0; i < d.size(); ++i) r[i] -= a[i];
      best = std::min(best, 1 + opt(r));
    }
    return memo[d] = best;
  }
};

// the patterns used by some exact-coverage solution with <= T bins (each such pattern a: 1 + OPT(d - a) <= T)
static std::set<std::vector<int32_t>> solutionPatterns(const Instance &in, Brute &B, int64_t T) {
  std::set<std::vector<int32_t>> S;
  for (const auto &a : B.P) {
    std::vector<int64_t> r(in.d.begin(), in.d.end());
    bool ok = true;
    for (size_t i = 0; i < in.n(); ++i) { r[i] -= a[i]; ok &= r[i] >= 0; }
    if (ok && 1 + B.opt(r) <= T) S.insert(a);
  }
  return S;
}

// AI-like: T bins of capacity c split into 2..3 items each (a perfect packing, OPT = T, M1 = c)
static Instance aiLike(int Tmax, int maxParts = 3, int64_t maxItems = 12) {
  while (true) {
    Instance in;
    in.c = uni(12, 60);
    const int T = (int) uni(2, Tmax);
    for (int b = 0; b < T; ++b) {
      const int parts = (int) uni(2, maxParts);
      int64_t left = in.c;
      for (int p = 0; p < parts - 1; ++p) {
        const int64_t w = uni(1, std::max<int64_t>(1, left - (parts - 1 - p)));
        if (w >= left) break;
        in.w.push_back(w);
        in.d.push_back(1);
        left -= w;
      }
      in.w.push_back(left);
      in.d.push_back(1);
    }
    aggregate(in);
    in.name = "ai-like";
    if (in.n() >= 2 && in.totalDemand() <= maxItems) return in;
  }
}
static bool explicitLp(const Instance &in, const std::vector<std::vector<int32_t>> &P, double &z, std::vector<double> &lam);
// AI-like triplets (the AI generator in small: every bin three items in (c/4, c/2], perfect packing, many cross combinations)
static Instance aiTriplets(int Tmin, int Tmax) {
  while (true) {
    Instance in;
    in.c = uni(40, 120);
    const int T = (int) uni(Tmin, Tmax);
    for (int b = 0; b < T; ++b) {
      const int64_t lo = in.c / 4 + 1, hi = in.c / 2;
      const int64_t a = uni(lo, hi), bb = uni(lo, hi), cc = in.c - a - bb;
      if (cc < lo || cc > hi) { --b; continue; }
      for (int64_t w : {a, bb, cc}) { in.w.push_back(w); in.d.push_back(1); }
    }
    aggregate(in);
    in.name = "ai-triplets";
    if (in.n() >= 3) return in;
  }
}
// ANI-like: W = M1 (OPT - 1), no perfect packing (brute force), M1 = the largest load
static bool aniLike(Instance &out, int tries) {
  for (int t = 0; t < tries; ++t) {
    if (t % 2 == 1) {   // random tiny instances with the signature
      Instance J = tiny(8, 3, 10, 40);
      if (J.totalDemand() > 14) continue;
      const int64_t M1 = cg::maxPatternLoad(J);
      if (M1 <= 0 || J.totalWeight() % M1 != 0) continue;
      Brute B(J);
      const int OPT = B.opt(std::vector<int64_t>(J.d.begin(), J.d.end()));
      if (OPT != J.totalWeight() / M1 + 1) continue;
      double z;
      std::vector<double> lam;
      if (explicitLp(J, B.P, z, lam) && z <= (double) (J.totalWeight() / M1) + 1e-9) { out = J; return true; }
      continue;
    }
    Instance in = aiLike(5, 3, 14);
    // move delta from one item to another (W unchanged) and keep it only if no perfect packing remains
    if (in.n() < 2) continue;
    std::vector<int64_t> w, d;
    for (size_t i = 0; i < in.n(); ++i) for (int64_t k = 0; k < in.d[i]; ++k) w.push_back(in.w[i]);
    const size_t a = (size_t) uni(0, (int64_t) w.size() - 1), b = (size_t) uni(0, (int64_t) w.size() - 1);
    if (a == b) continue;
    const int64_t delta = uni(1, 3);
    if (w[b] - delta < 1) continue;
    w[a] += delta;
    w[b] -= delta;
    if (w[a] > in.c) continue;
    Instance J;
    J.c = in.c;
    J.name = "ani-like";
    for (int64_t x : w) { J.w.push_back(x); J.d.push_back(1); }
    aggregate(J);
    const int64_t M1 = cg::maxPatternLoad(J);
    if (M1 <= 0 || J.totalWeight() % M1 != 0) continue;
    Brute B(J);
    const int OPT = B.opt(std::vector<int64_t>(J.d.begin(), J.d.end()));
    if (OPT != J.totalWeight() / M1 + 1) continue;
    double z;
    std::vector<double> lam;
    if (explicitLp(J, B.P, z, lam) && z <= (double) (J.totalWeight() / M1) + 1e-9) { out = J; return true; }   // z_LP = W / M1: the ANI signature
  }
  return false;
}

static cg::KeptGraph sigmaGraph(const Instance &in, int64_t T) {
  const size_t n = in.n();
  std::vector<int64_t> cap(n);
  for (size_t i = 0; i < n; ++i) cap[i] = std::min(in.d[i], in.c / in.w[i]);
  bp::GfInput I;
  I.rhs.assign(in.d.begin(), in.d.end());
  I.cap = cap;
  I.T = T;
  bp::GfMember m;
  m.name = "sigma";
  m.load = true;
  m.m1 = cg::maxPatternLoad(in);
  m.sigma = m.m1 * T - in.totalWeight();
  I.members.push_back(m);
  I.stage = "none";
  I.run_ip = false;
  bp::GfResult R = bp::graphFinish(in, I);
  cg::KeptGraph G;
  if (R.status != "ok" || R.item_arcs == 0) return G;
  bp::extractGraph(in, cap, 0, 10, G);
  return G;
}
// item arcs identified by (type, tail load, k)
static std::set<std::tuple<int, int64_t, int>> itemKeys(const cg::KeptGraph &G) {
  std::set<std::tuple<int, int64_t, int>> K;
  for (const auto &x : G.arcs) if (x.type >= 0) K.insert({x.type, G.load[(size_t) x.tail], x.k});
  return K;
}
// the explicit LP over the paths P of G: min Σλ, Pλ >= d; its solution (support, values)
static bool explicitLp(const Instance &in, const std::vector<std::vector<int32_t>> &P, double &z, std::vector<double> &lam) {
  auto B = lp::makeBackend("highs");
  for (size_t i = 0; i < in.n(); ++i) B->addRow({}, 'G', (double) in.d[i]);
  for (const auto &a : P) {
    lp::SparseCol c;
    for (size_t i = 0; i < in.n(); ++i) if (a[i]) { c.idx.push_back((int) i); c.val.push_back(a[i]); }
    B->addColumn(c, 1.0, 1e30);
  }
  if (B->solve(false) != lp::Status::Optimal) return false;
  z = B->objective();
  lam = B->primal();
  lam.resize(P.size());
  return true;
}

// ---------------------------------------------------------------- (iv) + (vi): fixing on G never removes a solution's path
static void testFixingOnG(int count) {
  long done = 0, kept = 0, rounds = 0, removed = 0, flowArcs = 0, arcRemovals = 0, closed = 0;
  for (int t = 0; done < count && t < 30 * count; ++t) {
    Instance in;
    if (t % 2 == 0) in = aiLike(4);
    else if (!aniLike(in, 50)) continue;
    const size_t n = in.n();
    const int64_t M1 = cg::maxPatternLoad(in);
    if (M1 <= 0 || in.totalWeight() % M1) continue;
    const int64_t T = in.totalWeight() / M1;
    auto G = std::make_shared<cg::KeptGraph>(sigmaGraph(in, T));
    if (G->empty()) continue;
    ++done;
    Brute B(in);
    const std::set<std::vector<int32_t>> SP = solutionPatterns(in, B, T);
    std::vector<int64_t> rhs(in.d.begin(), in.d.end()), cap(n);
    for (size_t i = 0; i < n; ++i) cap[i] = std::min(in.d[i], in.c / in.w[i]);
    for (int r = 0; r < 3 && !G->empty(); ++r) {
      std::vector<std::vector<int32_t>> P;
      G->forEachPath([&](const std::vector<int32_t> &a) { bool z = true; for (int32_t v : a) z &= v == 0; if (!z) P.push_back(a); });
      double z;
      std::vector<double> lam;
      if (P.empty() || !explicitLp(in, P, z, lam)) break;
      std::vector<std::vector<int32_t>> S;
      std::vector<double> g, w;
      for (size_t k = 0; k < P.size(); ++k) if (lam[k] > 1e-9) { S.push_back(P[k]); g.push_back(1.0); w.push_back(lam[k]); }
      const std::vector<double> fl = bp::arcFlows(*G, S, w);
      std::set<std::tuple<int, int64_t, int>> must;   // (only for an LP solution of value <= T)
      if (z <= (double) T + 1e-9)
        for (size_t e = 0; e < fl.size(); ++e)
          if (G->arcs[e].type >= 0 && fl[e] >= 1 - 1e-9) must.insert({G->arcs[e].type, G->load[(size_t) G->arcs[e].tail], G->arcs[e].k});
      auto check = [&](const cg::KeptGraph &H, const char *who) {
        for (const auto &a : SP) {
          ++checks;
          ++kept;
          if (!H.hasPath(a)) { FAIL("fixing on G %d (%s, round %d): a pattern of a solution with %lld bins removed", t, who, r, (long long) T); return false; }
        }
        const auto K = itemKeys(H);
        for (const auto &k : must) {
          ++checks;
          ++flowArcs;
          if (!K.count(k)) { FAIL("fixing on G %d (%s): an arc with flow >= 1 removed ", t, who); return false; }
        }
        return true;
      };
      bp::GFixLpInput F;
      F.rhs = rhs;
      F.cap = cap;
      F.T = T;
      F.eps = (t / 2) % 3 == 0 ? 1e-6 : 1e-3;
      F.S = S;
      F.g = g;
      F.compact = (t / 2) % 2 == 1;
      F.deadline = cg::steadyNow() + 30;
      F.po.eps = 1e-9;
      bp::GFixLpResult X = bp::fixingLpGraph(in, G, F);
      ++rounds;
      if (X.cert.ok && X.status != "infeasible-dual" && X.status != "error") {
        ++checks;
        if (X.cert.dpi < (long double) T - F.eps) FAIL("fixing on G %d: certified d·pi %.12Lf < T - eps", t, X.cert.dpi);
        // the certified dual is G-feasible: every path has p·a <= den
        for (const auto &a : P) {
          long double v = 0;
          for (size_t i = 0; i < n; ++i) v += (long double) X.cert.p[i] * a[i];
          ++checks;
          if (v > (long double) X.cert.den) { FAIL("fixing on G %d: certified dual not G-feasible", t); break; }
        }
        int64_t rem = 0;
        cg::KeptGraph H = bp::filterGraph(*G, X.cert.p, cap, X.cert.thr, &rem);
        removed += rem;
        if (!check(H, F.compact ? "compact" : "cg")) break;
        G = std::make_shared<cg::KeptGraph>(std::move(H));
      }
      // exact arc tests on the fractional arcs (simplex and interior point)
      std::vector<int32_t> arcs;
      for (size_t e = 0; e < fl.size() && e < G->arcs.size(); ++e) (void) e;
      std::vector<double> fl2 = bp::arcFlows(*G, S, w);
      for (size_t e = 0; e < fl2.size(); ++e) if (G->arcs[e].type >= 0 && fl2[e] > 1e-9 && fl2[e] < 1 - 1e-9) arcs.push_back((int32_t) e);
      if (arcs.size() > 6) arcs.resize(6);
      if (!arcs.empty()) {
        bp::ArcTestResult A = bp::arcTest(*G, rhs, cap, T, arcs, cg::steadyNow() + 30, 10, r % 2 == 0);
        for (const auto &C : A.certs) {
          int64_t rem = 0;
          cg::KeptGraph H = bp::filterGraph(*G, C.p, cap, C.thr, &rem);
          arcRemovals += rem;
          if (!check(H, "arc test")) break;
          G = std::make_shared<cg::KeptGraph>(std::move(H));
        }
      }
      if (G->empty()) ++closed;
    }
  }
  std::printf("fixing on G (iv)+(vi): %ld tiny instances, %ld fixing LPs: %ld solution-pattern checks all kept, %ld arcs with flow >= 1 all kept, "
              "%lld arcs removed by fixing, %ld by arc tests, %ld graphs emptied\n", done, rounds, kept, flowArcs, (long long) removed, arcRemovals, closed);
}

// ---------------------------------------------------------------- (v): the exact arc test
static void testArcTest(int count) {
  long done = 0, positive = 0, gridPts = 0;
  double worst = 0, worstCg = 0;
  for (int t = 0; done < count && t < 50 * count; ++t) {
    Instance in = t % 2 ? aiLike(4) : tiny(6, 2);
    const size_t n = in.n();
    std::vector<int64_t> cap(n), rhs(in.d.begin(), in.d.end());
    for (size_t i = 0; i < n; ++i) cap[i] = std::min(in.d[i], in.c / in.w[i]);
    cg::KeptGraph G;
    if (!randomGraph(in, cap, G, t % 3 == 0 ? 0 : 1) || G.empty()) continue;
    std::vector<std::vector<int32_t>> P;
    G.forEachPath([&](const std::vector<int32_t> &a) { bool z = true; for (int32_t v : a) z &= v == 0; if (!z) P.push_back(a); });
    if (P.empty()) continue;
    double z;
    std::vector<double> lam;
    if (!explicitLp(in, P, z, lam)) continue;
    const int64_t T = (int64_t) std::ceil(z - 1e-9) + uni(0, 1);
    // a random item arc
    std::vector<int32_t> items;
    for (size_t e = 0; e < G.arcs.size(); ++e) if (G.arcs[e].type >= 0) items.push_back((int32_t) e);
    const int32_t e = items[(size_t) uni(0, (int64_t) items.size() - 1)];
    const auto &x = G.arcs[(size_t) e];
    bp::ArcTestResult A = bp::arcTest(G, rhs, cap, T, {e}, cg::steadyNow() + 30, 10, false);
    if (A.theta.empty() || !std::isfinite(A.theta[0])) { FAIL("arc test %d: LP not solved", t); continue; }
    ++done;
    // explicit: max t + d·pi - T  s.t.  t + pi·a <= 1 (a through e), pi·a <= 1 (all paths), 0 <= pi <= 1
    auto through = [&](const std::vector<int32_t> &a) {   // the path of a uses arc e
      int32_t v = 0;
      while (v != G.term()) {
        const int32_t l = G.layer[(size_t) v];
        const int32_t want = l < G.n ? a[(size_t) l] : 0;
        int32_t ee = -1;
        for (int32_t f = G.first[(size_t) v]; f < G.first[(size_t) v + 1]; ++f) {
          const auto &y = G.arcs[(size_t) f];
          if ((want > 0 && y.type == l && y.k == want) || (want == 0 && y.type < 0)) { ee = f; break; }
        }
        if (ee < 0) return false;
        if (ee == e) return true;
        v = G.arcs[(size_t) ee].head;
      }
      return false;
    };
    auto B = lp::makeBackend("highs");
    for (size_t k = 0; k < P.size(); ++k) B->addRow({}, 'L', 1.0);
    std::vector<int> thr;
    for (size_t k = 0; k < P.size(); ++k) if (through(P[k])) { thr.push_back((int) k); B->addRow({}, 'L', 1.0); }
    if (thr.empty()) { --done; continue; }
    for (size_t i = 0; i < n; ++i) {
      lp::SparseCol c;
      for (size_t k = 0; k < P.size(); ++k) if (P[k][i]) { c.idx.push_back((int) k); c.val.push_back(P[k][i]); }
      for (size_t q = 0; q < thr.size(); ++q) if (P[(size_t) thr[q]][i]) { c.idx.push_back((int) (P.size() + q)); c.val.push_back(P[(size_t) thr[q]][i]); }
      B->addColumn(c, -(double) rhs[i], 1.0);
    }
    {
      lp::SparseCol c;
      for (size_t q = 0; q < thr.size(); ++q) { c.idx.push_back((int) (P.size() + q)); c.val.push_back(1.0); }
      B->addColumn(c, -1.0, 1e30);   // t (free above; t <= 1 - pi·a)
    }
    if (B->solve(false) != lp::Status::Optimal) { FAIL("arc test %d: explicit LP", t); continue; }
    const double thetaE = -B->objective() - (double) T;
    ++checks;
    worst = std::max(worst, std::fabs(thetaE - A.theta[0]));
    if (std::fabs(thetaE - A.theta[0]) > 1e-9) FAIL("arc test %d: theta* %.12g (compact) != %.12g (explicit), arc type %d k %d", t, A.theta[0], thetaE, x.type, x.k);
    if (A.theta[0] > 1e-9) ++positive;
    // the dual form: θ* = z_G(flow through e >= 1) - T, by column generation over G
    {
      auto Gp = std::make_shared<cg::KeptGraph>(G);
      cg::InitData D0 = cg::computeInitFfd(in);
      cg::ColumnPool pool(in);
      cg::NodeSpec sp;
      sp.rhs = rhs;
      sp.cap = cap;
      sp.ub = -1;
      sp.graph = Gp;
      sp.exchanges = false;
      sp.force_arc = e;
      cg::CgOptions co;
      co.early_stop = false;
      co.gap_tol = 1e-12;
      co.time_limit = 30;
      co.itemfix = false;
      co.rcfix = "off";
      cg::CgResult cr = cg::runColGen(in, D0, co, pool, &sp);
      ++checks;
      const double thCg = cr.z_rmp - (double) T;
      if (cr.lp_infeasible) {
        if (A.theta[0] < 1e3) FAIL("arc test %d: dual form infeasible but theta* %.6g", t, A.theta[0]);
      } else if (std::fabs(thCg - A.theta[0]) > 1e-9) {   // (4): z_e = θ* + T (dual form)
        FAIL("arc test %d: dual form z_e - T = %.12g != theta* %.12g (status %s)", t, thCg, A.theta[0], cr.status.c_str());
      }
      worstCg = std::max(worstCg, cr.lp_infeasible ? 0.0 : std::fabs(thCg - A.theta[0]));
    }
    // a dual grid: pi_i in {0, 1/8, ..., 1}, scaled to G-feasibility; theta(pi) <= theta*
    for (int g = 0; g < 50; ++g) {
      std::vector<double> pi(n);
      for (size_t i = 0; i < n; ++i) pi[i] = (double) uni(0, 8) / 8.0;
      double mx = 0;
      for (const auto &a : P) { double v = 0; for (size_t i = 0; i < n; ++i) v += pi[i] * a[i]; mx = std::max(mx, v); }
      if (mx > 1) for (double &v : pi) v /= mx;
      double mthr = -1e300, dp = 0;
      for (int k : thr) { double v = 0; for (size_t i = 0; i < n; ++i) v += pi[i] * P[(size_t) k][i]; mthr = std::max(mthr, v); }
      for (size_t i = 0; i < n; ++i) dp += pi[i] * (double) rhs[i];
      const double th = 1 - mthr - ((double) T - dp);
      ++gridPts;
      ++checks;
      if (th > A.theta[0] + 1e-9) { FAIL("arc test %d: grid point theta %.12g > theta* %.12g", t, th, A.theta[0]); break; }
    }
  }
  std::printf("arc test (v): %ld instances, theta* compact = explicit (worst difference %.2e) = the dual form z_G(x_e >= 1) - T by CG on G "
              "(worst %.2e), %ld with theta* > 0, %ld grid points all <= theta*\n", done, worst, worstCg, positive, gridPts);
}

// ---------------------------------------------------------------- (ii) + (iii): the search on G
static void testSearch(int count) {
  // gf_root = off (no σ-graph IP before CG) and the cut rounds off where the graph must decide
  const char *variants[][4] = {{"cuts=off", "", "", ""},
                               {"alt_primal=off", "cuts=off", "", ""},
                               {"dfs_dive=off", "arc_tests=0", "cuts=off", ""},
                               {"cuts=root", "", "", ""},
                               {"cuts=tree", "alt_primal=off", "", ""},
                               {"fixlp=compact", "arc_test_lp=simplex", "cuts=off", "alt_primal=off"},
                               {"alt_primal=off", "cuts=off", "fix=off", ""},
                               {"", "", "", ""}};
  const int NV = (int) (sizeof variants / sizeof variants[0]);
  long ai = 0, ani = 0, graphs = 0, patChecks = 0, onG = 0;
  for (int t = 0; ai + ani < count && t < 40 * count; ++t) {
    Instance in;
    const bool isAi = t % 2 == 0;
    if (isAi) in = t % 4 == 0 ? aiTriplets(4, 5) : aiTriplets(6, 9);
    else if (!aniLike(in, 400)) continue;
    const bool small = in.totalDemand() <= 14;   // brute force (OPT of residuals) only for small instances
    Brute B(in);
    const int64_t M1 = cg::maxPatternLoad(in);
    const int OPT = isAi ? (int) (in.totalWeight() / M1) : B.opt(std::vector<int64_t>(in.d.begin(), in.d.end()));
    bp::BpOptions o;
    o.threads = 1;
    o.deterministic = true;
    o.time_limit = 60;
    o.space = "graph";
    o.search = "alt";
    o.gf_root = false;
    o.primal = t % 3 != 0;   // also the tree without cover / dives
    o.test_seed_singletons = true;
    if (isAi) o.ub_start = OPT + 1;
    for (int k = 0; k < 4; ++k)
      if (*variants[t % NV][k]) {
        const std::string kv = variants[t % NV][k];
        const size_t eq = kv.find('=');
        o.set(kv.substr(0, eq), kv.substr(eq + 1));
      }
    std::map<int64_t, std::set<std::vector<int32_t>>> SPof;
    bool bad = false;
    o.graph_hook = [&](const cg::KeptGraph &G, int64_t T) {
      ++graphs;
      if (!small) return;
      if (!SPof.count(T)) SPof[T] = solutionPatterns(in, B, T);
      for (int64_t Tp = T; Tp >= std::max<int64_t>(1, T - 1) && !bad; --Tp) {   // (iii): valid for T and every T' < T
        if (!SPof.count(Tp)) SPof[Tp] = solutionPatterns(in, B, Tp);
        for (const auto &a : SPof[Tp]) {
          ++patChecks;
          ++checks;
          if (!G.hasPath(a)) { FAIL("search %d: the root's G (T %lld) lost a pattern of a solution with %lld bins", t, (long long) T, (long long) Tp); bad = true; break; }
        }
      }
    };
    bp::BpResult R = bp::solve(in, o);
    ++checks;
    if (R.status != "optimal" || R.ub != OPT || !R.solution_valid)
      FAIL("search %d (%s, variant %d): status %s ub %lld OPT %d valid %d (M1 %lld W %lld)", t, isAi ? "AI-like" : "ANI-like", t % NV, R.status.c_str(),
           (long long) R.ub, OPT, R.solution_valid ? 1 : 0, (long long) M1, (long long) in.totalWeight());
    if (R.g_arcs_members >= 0 || R.price_g_calls > 0) ++onG;
    if (std::getenv("DBG_SEARCH")) std::fprintf(stderr, "search %d %s: closed_by %s alt_end %s ub_portfolio %lld ub_start %lld OPT %d lb_root %lld sigma %lld nodes %ld\n", t,
                                             isAi ? "AI" : "ANI", R.root_closed_by.c_str(), R.alt_end.c_str(), (long long) R.ub_root_portfolio, (long long) o.ub_start, OPT,
                                             (long long) R.lb_root, (long long) R.slack_auto_sigma, R.nodes);
    (isAi ? ai : ani) += 1;
  }
  std::printf("search on G (ii)+(iii): %ld AI-like (UB = OPT + 1 -> OPT) and %ld ANI-like (proved at UB = OPT) tiny instances, %ld ran on a graph; "
              "%ld root graphs checked (%ld solution-pattern checks, T and T - 1)\n", ai, ani, onG, graphs, patChecks);
}

// ---------------------------------------------------------------- (ii) + (iii) on real AI / ANI instances (known optima)
// AI: the run must end with the known optimum (UB = OPT + 1 at the start: the portfolio), and every bin of the final packing
// must be a path of every graph the root held (the patterns of an optimal solution are never outside G); ANI: the proof
// must agree with the known optimum. Variants: cuts off / on G at the root / in the tree, primal side off, the compact fixing LP.
static void testSearchReal(int count) {
  KnownOptima K;
  std::string err;
  K.load(defaultKnownOptimaPath(), &err);
  const char *names[] = {"AI/201_2500_DI_0", "ANI/201_2500_NR_0", "AI/201_2500_DI_1", "ANI/201_2500_NR_1", "AI/201_2500_DI_2", "ANI/201_2500_NR_2",
                         "AI/201_2500_DI_3", "ANI/201_2500_NR_3", "AI/201_2500_DI_4", "ANI/201_2500_NR_4", "AI/402_10000_DI_0", "ANI/201_2500_NR_5"};
  const char *variants[][3] = {{"cuts=off", "", ""}, {"cuts=root", "", ""}, {"cuts=tree", "alt_primal=off", ""}, {"fixlp=compact", "cuts=off", ""},
                               {"alt_primal=off", "cuts=off", "dfs_dive=off"}, {"cuts=off", "arc_tests=0", ""}};
  long runs = 0, solved = 0, graphsChecked = 0, binChecks = 0;
  for (int t = 0; t < count && t < (int) (sizeof names / sizeof names[0]); ++t) {
    Instance in;
    const std::string path = std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks/ANI_AI_CSP/" + names[t] + ".txt";
    if (!loadInstance(path, in, &err, &K)) { FAIL("search real: cannot read %s", path.c_str()); continue; }
    bp::BpOptions o;
    o.threads = 1;
    o.deterministic = true;
    o.time_limit = 120;
    const int v = t % (int) (sizeof variants / sizeof variants[0]);
    for (const char *kv : variants[v]) {
      if (!*kv) continue;
      const std::string s2 = kv;
      const size_t eq = s2.find('=');
      o.set(s2.substr(0, eq), s2.substr(eq + 1));
    }
    std::vector<std::shared_ptr<cg::KeptGraph>> seen;
    o.graph_hook = [&](const cg::KeptGraph &G, int64_t) { seen.push_back(std::make_shared<cg::KeptGraph>(G)); };
    bp::BpResult R = bp::solve(in, o);
    ++runs;
    ++checks;
    if (R.status == "optimal") {
      ++solved;
      if (in.opt > 0 && R.ub != in.opt) FAIL("search real %s (variant %d): optimal %lld but the known optimum is %lld", names[t], v, (long long) R.ub, (long long) in.opt);
    } else if (in.opt > 0 && (R.lb > in.opt || R.ub < in.opt)) {
      FAIL("search real %s: bounds [%lld, %lld] exclude the known optimum %lld", names[t], (long long) R.lb, (long long) R.ub, (long long) in.opt);
    }
    ++checks;
    if (!R.solution_valid) FAIL("search real %s: invalid solution", names[t]);
    if (R.status == "optimal" && R.ub == R.lb && !R.solution.empty() && in.opt > 0 && R.ub == in.opt && R.ub == R.ub_root_portfolio - 1) {
      for (const auto &G : seen) {
        ++graphsChecked;
        for (const auto &b : R.solution) {
          ++binChecks;
          ++checks;
          if (!G->hasPath(b)) { FAIL("search real %s: a bin of the optimal packing is not a path of a root graph (%lld item arcs)", names[t], (long long) G->itemArcs); break; }
        }
      }
    }
    std::printf("  %s variant %d: %s ub %lld (opt %lld) %.2f s, closed by %s, %ld nodes, %zu root graphs\n", names[t], v, R.status.c_str(), (long long) R.ub,
                (long long) in.opt, R.time, R.root_closed_by.empty() ? "-" : R.root_closed_by.c_str(), R.nodes, seen.size());
  }
  std::printf("search on G, real instances (ii)+(iii): %ld runs, %ld solved with the known optimum; %ld root graphs checked against the "
              "optimal packing's bins (%ld bin checks)\n", runs, solved, graphsChecked, binChecks);
}

// ---------------------------------------------------------------- regression (the 10 instances of size 1 002 that
// J1 arm A closed at the first node): A's closure was the full-pattern master declared infeasible after an EARLY
// stop (artificial 1.2e-7 left, z 332.0004, Farley 331.004) — a false proof of UB = 333 on the AI instances, whose expected
// optimum (the generator's, BPPLIB "Expected OPT") is 332. With the defaults, 200 s each: no result may contradict the
// expected optimum (solved with UB != expected, or LB above it).
static void testRegress1002() {
  KnownOptima K;
  std::string err;
  K.load(defaultKnownOptimaPath(), &err);
  const char *names[] = {"AI/1002_80000_DI_0", "AI/1002_80000_DI_3", "AI/1002_80000_DI_10", "AI/1002_80000_DI_13", "AI/1002_80000_DI_17",
                         "AI/1002_80000_DI_25", "AI/1002_80000_DI_44", "ANI/1002_80000_NR_7", "ANI/1002_80000_NR_17", "ANI/1002_80000_NR_45"};
  long ok = 0, closed = 0;
  for (const char *nm : names) {
    Instance in;
    const std::string path = std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks/ANI_AI_CSP/" + nm + ".txt";
    if (!loadInstance(path, in, &err, &K)) { FAIL("regress 1002: cannot read %s", path.c_str()); continue; }
    bp::BpOptions o;
    o.threads = 1;
    o.deterministic = true;
    o.time_limit = 200;
    bp::BpResult R = bp::solve(in, o);
    ++checks;
    const int64_t ex = in.opt > 0 ? in.opt : in.opt_expected;
    const bool contradicts = ex > 0 && ((R.status == "optimal" && R.ub != ex) || R.lb > ex);
    if (contradicts || ex <= 0) FAIL("regress 1002 %s: status %s ub %lld lb %lld, expected optimum %lld (closed by %s)", nm, R.status.c_str(), (long long) R.ub,
                                     (long long) R.lb, (long long) ex, R.root_closed_by.c_str());
    else ++ok;
    closed += R.status == "optimal";
    std::printf("  %s: %s ub %lld lb %lld (expected %lld) %.1f s, closed by %s\n", nm, R.status.c_str(), (long long) R.ub, (long long) R.lb,
                (long long) ex, R.time, R.root_closed_by.empty() ? "-" : R.root_closed_by.c_str());
    std::fflush(stdout);
  }
  std::printf("regression 1002: %ld of 10 consistent with the expected optimum (%ld closed)\n", ok, closed);
}

// fix: G above space_graph_max is priced by the knapsack with a G-membership filter. When every improving
// knapsack column lies outside G, the call must price G exactly; J1' declared the LP over G infeasible instead and
// closed the root with a false UB (AI-402_10000_DI_43: 133, optimum 132). Small instances with a tiny threshold
// force the filter at every node; every verdict must agree with the known optimum.
static bool runConsistent(const char *tag, const char *nm, const KnownOptima &K, const std::vector<std::string> &kvs, double tl, long &filterExact, long &closed) {
  std::string err;
  Instance in;
  const std::string path = std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks/ANI_AI_CSP/" + nm + ".txt";
  if (!loadInstance(path, in, &err, &K)) { FAIL("%s: cannot read %s", tag, path.c_str()); return false; }
  bp::BpOptions o;
  o.threads = 1;
  o.deterministic = true;
  o.time_limit = tl;
  for (const auto &kv : kvs) {
    const size_t eq = kv.find('=');
    if (!o.set(kv.substr(0, eq), kv.substr(eq + 1))) FAIL("%s: bad option %s", tag, kv.c_str());
  }
  bp::BpResult R = bp::solve(in, o);
  ++checks;
  const int64_t ex = in.opt > 0 ? in.opt : in.opt_expected;
  const bool bad = ex <= 0 || (R.status == "optimal" && R.ub != ex) || R.lb > ex || R.ub < ex;
  if (bad) FAIL("%s %s: status %s ub %lld lb %lld, optimum %lld (closed by %s)", tag, nm, R.status.c_str(), (long long) R.ub, (long long) R.lb, (long long) ex,
                R.root_closed_by.c_str());
  ++checks;
  if (!R.solution_valid) FAIL("%s %s: invalid solution", tag, nm);
  filterExact += R.gfilter_exact;
  closed += R.status == "optimal";
  std::printf("  %s %s: %s ub %lld lb %lld (opt %lld) %.1f s, closed by %s, filter iters %lld, filter exact passes %lld\n", tag, nm, R.status.c_str(),
              (long long) R.ub, (long long) R.lb, (long long) ex, R.time, R.root_closed_by.empty() ? "-" : R.root_closed_by.c_str(),
              R.cg_iters_gfilter, R.gfilter_exact);
  std::fflush(stdout);
  return !bad;
}

static void testFilter() {
  KnownOptima K;
  std::string err;
  K.load(defaultKnownOptimaPath(), &err);
  const char *names[] = {"AI/201_2500_DI_0", "AI/201_2500_DI_1", "AI/201_2500_DI_2", "AI/201_2500_DI_3", "ANI/201_2500_NR_0", "ANI/201_2500_NR_1"};
  long ok = 0, fx = 0, closed = 0;
  for (const char *nm : names)
    ok += runConsistent("filter", nm, K, {"search=alt", "space=graph", "cuts=cap", "space_graph_max=50"}, 60, fx, closed);
  ++checks;
  if (fx == 0) FAIL("filter: the exact fallback over G never ran (the test does not exercise the stall)");
  std::printf("filter on G: %ld of %zu consistent, %ld closed, %ld exact passes after a filter stall\n", ok, sizeof names / sizeof names[0], closed, fx);
}

// the instances J1' closed with a false "graph-lp-infeasible" verdict (arms C, D, E of the 16f binary)
static void testRegress16f() {
  KnownOptima K;
  std::string err;
  K.load(defaultKnownOptimaPath(), &err);
  const char *names[] = {"AI/402_10000_DI_43", "AI/600_20000_DI_35", "AI/600_20000_DI_1",  "AI/600_20000_DI_17", "AI/600_20000_DI_21", "AI/600_20000_DI_25",
                         "AI/600_20000_DI_43", "AI/600_20000_DI_45", "AI/600_20000_DI_47", "AI/600_20000_DI_5",  "AI/600_20000_DI_7",  "AI/600_20000_DI_9",
                         "AI/801_40000_DI_13", "AI/801_40000_DI_19", "AI/801_40000_DI_29", "AI/801_40000_DI_3",  "AI/801_40000_DI_33", "AI/801_40000_DI_37",
                         "AI/801_40000_DI_39", "AI/801_40000_DI_41", "AI/1002_80000_DI_26", "AI/1002_80000_DI_39"};
  long ok = 0, fx = 0, closed = 0;
  for (const char *nm : names) ok += runConsistent("regress16f", nm, K, {"search=alt", "fix_nodes=off", "cert_sigma0=on", "space=graph", "cuts=root"}, 120, fx, closed);
  std::printf("regression 16f (false graph-lp-infeasible): %ld of %zu consistent (%ld closed), %ld exact passes after a filter stall\n", ok,
              sizeof names / sizeof names[0], closed, fx);
}

// honest slices. ZG (Z + the graph proof side in slices of 1, 2, 4,... <= 20 s) on 20 AI/ANI instances
// of 201 .. 600 items: no slice may end more than 1 s after its deadline, and every verdict agrees with the known optimum
static void testSlices() {
  KnownOptima K;
  std::string err;
  K.load(defaultKnownOptimaPath(), &err);
  std::vector<std::string> names;
  for (int k : {0, 1, 2, 3}) { names.push_back("AI/201_2500_DI_" + std::to_string(k)); names.push_back("ANI/201_2500_NR_" + std::to_string(k)); }
  for (int k : {0, 3, 13, 15}) { names.push_back("AI/402_10000_DI_" + std::to_string(k)); names.push_back("ANI/402_10000_NR_" + std::to_string(k)); }
  for (int k : {10, 21}) { names.push_back("ANI/600_20000_NR_" + std::to_string(k)); names.push_back("AI/600_20000_DI_" + std::to_string(k)); }
  // the two runs whose proof slices overran by 8.8 s and 14.8 s (single LP solves), 300 s each
  names.push_back("AI/600_20000_DI_43");
  names.push_back("ANI/600_20000_NR_9");
  const std::vector<std::string> Z = {"slack_mode=full", "slack_budget=on", "finish=off", "search=off", "space=full", "cuts=off", "fix=off", "fix_nodes=off",
                                      "gf_root=off", "gf_cuts=off", "cert_sigma0=off", "cover_mode=mip", "zg=slices"};
  double worst = 0;
  long ok = 0, proofs = 0, slices = 0;
  for (const auto &nm : names) {
    Instance in;
    const std::string path = std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks/ANI_AI_CSP/" + nm + ".txt";
    if (!loadInstance(path, in, &err, &K)) { FAIL("slices: cannot read %s", path.c_str()); continue; }
    bp::BpOptions o;
    o.threads = 1;
    o.deterministic = true;
    o.time_limit = nm == "AI/600_20000_DI_43" || nm == "ANI/600_20000_NR_9" ? 300 : 60;
    for (const auto &kv : Z) { const size_t eq = kv.find('='); if (!o.set(kv.substr(0, eq), kv.substr(eq + 1))) FAIL("slices: bad option %s", kv.c_str()); }
    bp::BpResult R = bp::solve(in, o);
    ++checks;
    if ((R.status == "optimal" && R.ub != in.opt) || R.lb > in.opt || R.ub < in.opt)
      FAIL("slices %s: status %s ub %lld lb %lld, optimum %lld", nm.c_str(), R.status.c_str(), (long long) R.ub, (long long) R.lb, (long long) in.opt);
    else ++ok;
    ++checks;
    if (R.slice_overrun_max > 1.0) FAIL("slices %s: a slice overran its deadline by %.3f s", nm.c_str(), R.slice_overrun_max);
    worst = std::max(worst, R.slice_overrun_max);
    proofs += R.zg_end == "proof";
    slices += R.zg_slices_tree + R.zg_slices_proof;
    std::printf("  slices %s: %s ub %lld lb %lld (opt %lld) %.1f s, gate %s (%lld arcs), end %s, slices %ld + %ld, overrun max %.3f s, tree %.1f s, proof %.1f s\n",
                nm.c_str(), R.status.c_str(), (long long) R.ub, (long long) R.lb, (long long) in.opt, R.time, R.zg_gate.c_str(), (long long) R.zg_gate_arcs,
                R.zg_end.c_str(), R.zg_slices_tree, R.zg_slices_proof, R.slice_overrun_max, R.t_zg_tree, R.t_zg_proof);
    std::fflush(stdout);
  }
  std::printf("slices: %ld of %zu consistent, %ld closed by the proof side, %ld slices, largest overrun %.3f s\n", ok, names.size(), proofs, slices, worst);
}

// gcheck against brute force. AI-like and ANI-like tiny instances at σ = 0 (T = W / M1), G = the σ-graph or a
// random arc subset of it; brute force: is there an exact cover of d by <= T paths of G (at σ = 0 every cover is exact).
// gcheck must answer infeasible exactly when none exists, and a returned cover must be valid.
static bool coverByPaths(const std::vector<std::vector<int32_t>> &P, std::vector<int64_t> &r, int64_t T, std::map<std::vector<int64_t>, int> &memo) {
  size_t f = 0;
  while (f < r.size() && r[f] == 0) ++f;
  if (f == r.size()) return true;
  if (T <= 0) return false;
  auto it = memo.find(r);
  if (it != memo.end() && it->second >= T) return false;   // known: no cover with <= memo bins
  for (const auto &a : P) {
    if (a[f] == 0) continue;
    bool ok = true;
    for (size_t i = 0; i < r.size() && ok; ++i) ok = a[i] <= r[i];
    if (!ok) continue;
    for (size_t i = 0; i < r.size(); ++i) r[i] -= a[i];
    const bool got = coverByPaths(P, r, T - 1, memo);
    for (size_t i = 0; i < r.size(); ++i) r[i] += a[i];
    if (got) return true;
  }
  memo[r] = std::max(memo.count(r) ? memo[r] : 0, static_cast<int>(T));
  return false;
}

static void testGcheck(int count) {
  long done = 0, inf = 0, feas = 0, unres = 0, lim = 0, nodes = 0, bnd = 0, fk = 0;
  bp::BpOptions bo;
  for (int t = 0; done < count && t < 30 * count; ++t) {
    Instance in;
    if (t % 2 == 0) in = aiLike(4);
    else if (!aniLike(in, 50)) continue;
    const size_t n = in.n();
    const int64_t M1 = cg::maxPatternLoad(in);
    if (M1 <= 0 || in.totalWeight() % M1) continue;
    const int64_t T = in.totalWeight() / M1;
    cg::KeptGraph G0 = sigmaGraph(in, T);
    if (G0.empty()) continue;
    std::shared_ptr<const cg::KeptGraph> G;
    if (t % 3 == 0) {   // a random subset of the arcs (more infeasible questions)
      std::vector<char> keep(G0.arcs.size(), 1);
      for (size_t e = 0; e < keep.size(); ++e) if (G0.arcs[e].type >= 0 && unif() < 0.25) keep[e] = 0;
      G = std::make_shared<const cg::KeptGraph>(G0.filter(keep));
    } else {
      G = std::make_shared<const cg::KeptGraph>(std::move(G0));
    }
    std::vector<std::vector<int32_t>> P;
    G->forEachPath([&](const std::vector<int32_t> &a) { bool nz = false; for (int v : a) nz |= v != 0; if (nz) P.push_back(a); }, 200000);
    std::vector<int64_t> rhs(in.d.begin(), in.d.end()), cap(n);
    for (size_t i = 0; i < n; ++i) cap[i] = std::min(in.d[i], in.c / in.w[i]);
    std::map<std::vector<int64_t>, int> memo;
    std::vector<int64_t> r = rhs;
    const bool exists = !G->empty() && coverByPaths(P, r, T, memo);
    bp::GCheckResult C = bp::gcheck(in, G, rhs, cap, T, 60, bo.cg);
    ++done;
    ++checks;
    nodes += C.nodes;
    bnd += C.bound_closures;
    fk += C.farkas_closures;
    if (C.verdict == "infeasible") {
      ++inf;
      if (exists) FAIL("gcheck %d: infeasible but a cover with <= %lld paths of G exists (|P| %zu)", t, (long long) T, P.size());
    } else if (C.verdict == "feasible") {
      ++feas;
      if (!exists) FAIL("gcheck %d: feasible but brute force finds no cover", t);
      std::vector<int64_t> cov(n, 0);
      bool ok = (int64_t) C.bins.size() <= T;
      for (const auto &b : C.bins) { ok &= G->hasPath(b); for (size_t i = 0; i < n; ++i) cov[i] += b[i]; }
      for (size_t i = 0; i < n; ++i) ok &= cov[i] >= rhs[i];
      ++checks;
      if (!ok) FAIL("gcheck %d: the returned cover is not valid", t);
    } else {
      ++(C.verdict == "limit" ? lim : unres);
    }
  }
  std::printf("gcheck vs brute force: %ld questions: infeasible %ld, feasible %ld, unresolved %ld, limit %ld; nodes %ld, bound closures %ld, "
              "Farkas closures %ld\n", done, inf, feas, unres, lim, nodes, bnd, fk);
}

int main(int argc, char **argv) {
  const double scale = argc > 1 ? std::atof(argv[1]) : 1.0;
  const std::string only = std::getenv("TEST_GRAPH_ONLY") ? std::getenv("TEST_GRAPH_ONLY") : "";
  if (only.empty() || only == "pricer") testPricer((int) (3000 * scale));
  if (only.empty() || only == "fix") testFixingOnG((int) (300 * scale));
  if (only.empty() || only == "arc") testArcTest((int) (200 * scale));
  if (only.empty() || only == "search") testSearch((int) (300 * scale));
  if (only.empty() || only == "real") testSearchReal(std::max(4, (int) (12 * scale)));
  if (only.empty() || only == "filter") testFilter();
  if (only.empty() || only == "gcheck") testGcheck((int) (300 * scale));
  if (only == "regress1002") testRegress1002();   // long (about 25 min): ctest graph_regress_1002
  if (only == "regress16f") testRegress16f();
  if (only == "slices") testSlices();             // long (about 15 min): ctest graph_slices     // long (about 45 min): ctest graph_regress_16f
  std::printf("%ld checks, %ld failures\n", checks, fails);
  return fails ? 1 : 0;
}
