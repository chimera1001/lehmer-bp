// test_engine.cpp —.
//  kbest     K1: the exact-load window DP's chunk-best patterns (integerDpWindow, kAlt): every returned pattern is a full pattern within
//            the caps with the stated value, distinct, not the argmax, best first; the argmax value is the brute-force maximum; with one
//            chunk per type the values are exactly the per-type bests "largest type = t" (brute force)
//  split     K1 in the type-split pricer: price_k = 30 against price_k = 1 on random tiny nodes (pair rows, cuts): the same nuBar and
//            argmax; every column a full pattern within the caps with rc(y) recomputed equal and < -eps; distinct
//  cover     ExactCover with the completion-count opener (prio): the verdict equals the default opener's (both uncapped) and every
//            found cover is exact
// l106 and its partial form against brute force: for random packings P of perfect-packing instances and B with slack
//            S <= M1, an exact cover of items(B) (+ a dummy of weight S when S < M1) by |B| (- 1) bins exists iff |B| - 1 disjoint full
//            subsets of items(B) exist (enumeration)
//  pps       PPS on random perfect-packing instances from (L + j)-packings: the state is valid after every move (validate), every
//            packing found is perfect; the count found is reported (and must be > 0)
// p107 through the theorem pass: N_i of the σ-graph equals the enumerated count (random instances)
//  sep       N1 complete separation: on random fractional solutions the complete pass returns exactly the violated rank-1 4 / 5-sets
//            that have a member co-occurring with all the others (brute force), and contains the anchor pass's cuts
// solve the switches inside the solver (k-best, root-lift, budget cut loop, cleanup, complete separation, cut cap, rm-mip,
//            PPS interleaved and as a budget, safeguard v20) on random σ = 0 instances with and without a perfect packing: the optimum
//            equals the exact-cover answer, every run certified
// Argument: scale factor (default 1). TEST22_ONLY=name runs one test.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "lbp/BranchPrice.h"
#include "lbp/ColGen.h"
#include "lbp/ExactCover.h"
#include "lbp/GraphSearch.h"
#include "lbp/Post21.h"
#include "lbp/Pps.h"
#include "lbp/Pricer.h"
#include "lbp/Readers.h"
#include "lbp/SplitPricer.h"

using namespace lbp;

static long fails = 0, checks = 0;
#define FAIL(...) do { std::fprintf(stderr, "FAIL " __VA_ARGS__); std::fputc('\n', stderr); ++fails; } while (0)

static std::mt19937_64 rng(2222);
static int64_t uni(int64_t lo, int64_t hi) { return lo + (int64_t) (rng() % (uint64_t) (hi - lo + 1)); }
static double unif() { return (double) (rng() >> 11) * 0x1.0p-53; }

static Instance tiny(int nmax, int64_t dmax) {
  while (true) {
    Instance in;
    in.c = uni(10, 60);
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

// every pattern a <= min(d, c / w) (callback with the dense counts)
static void forPatterns(const Instance &in, const std::function<void(const std::vector<int64_t> &)> &f) {
  const size_t n = in.n();
  std::vector<int64_t> a(n, 0);
  std::function<void(size_t, int64_t)> rec = [&](size_t i, int64_t load) {
    if (i == n) { f(a); return; }
    const int64_t m = std::min(in.d[i], in.c / in.w[i]);
    for (int64_t k = 0; k <= m && load + k * in.w[i] <= in.c; ++k) { a[i] = k; rec(i + 1, load + k * in.w[i]); }
    a[i] = 0;
  };
  rec(0, 0);
}

// ---------------------------------------------------------------- K1: window DP
static void testKbest(int iters) {
  long found = 0, typeExact = 0;
  for (int it = 0; it < iters; ++it) {
    const bool unit = it % 2 == 0;   // one chunk per type: the exact per-type check
    Instance in = tiny(unit ? 10 : 7, unit ? 1 : 4);
    const size_t n = in.n();
    const int64_t M1 = cg::maxPatternLoad(in);
    if (M1 <= 0) continue;
    std::vector<int64_t> p(n);
    for (auto &v : p) v = uni(-50, 200);
    // brute force: the max over load == M1, and per largest type t the max
    int64_t best = INT64_MIN;
    std::map<int, int64_t> byLast;
    forPatterns(in, [&](const std::vector<int64_t> &a) {
      int64_t l = 0, v = 0;
      int last = -1;
      for (size_t i = 0; i < n; ++i) { l += a[i] * in.w[i]; v += a[i] * p[i]; if (a[i] > 0) last = (int) i; }
      if (l != M1 || last < 0) return;
      best = std::max(best, v);
      auto f = byLast.find(last);
      if (f == byLast.end() || v > f->second) byLast[last] = v;
    });
    std::vector<int64_t> x;
    int64_t z = 0;
    std::vector<std::pair<int64_t, std::vector<int64_t>>> alts;
    const bool ok = cg::integerDpWindow(in, p, M1, M1, x, z, 0, 1000, &alts);
    ++checks;
    if (!ok || z != best) { FAIL("kbest %d: dp %d z %lld vs brute %lld", it, ok ? 1 : 0, (long long) z, (long long) best); continue; }
    std::set<std::vector<int64_t>> seen{x};
    int64_t prev = z;
    for (const auto &a : alts) {
      ++checks;
      int64_t l = 0, v = 0;
      bool caps = true;
      for (size_t i = 0; i < n; ++i) { l += a.second[i] * in.w[i]; v += a.second[i] * p[i]; caps &= a.second[i] >= 0 && a.second[i] <= std::min(in.d[i], in.c / in.w[i]); }
      if (l != M1 || v != a.first || !caps || a.first > prev || !seen.insert(a.second).second) FAIL("kbest %d: alt load %lld value %lld/%lld prev %lld", it, (long long) l, (long long) v, (long long) a.first, (long long) prev);
      prev = a.first;
    }
    found += (long) alts.size();
    if (unit) {   // the per-type bests except one copy of z
      std::multiset<int64_t> want, got;
      for (const auto &e : byLast) want.insert(e.second);
      want.erase(want.find(z));
      for (const auto &a : alts) got.insert(a.first);
      ++checks;
      if (want != got) FAIL("kbest %d: per-type values differ (%zu vs %zu)", it, want.size(), got.size());
      else ++typeExact;
    }
  }
  std::printf("kbest: %d instances, %ld alternative patterns, %ld per-type exact\n", iters, found, typeExact);
}

// ---------------------------------------------------------------- K1: the split pricer
static void testSplit(int iters) {
  long cols1 = 0, cols30 = 0;
  for (int it = 0; it < iters; ++it) {
    Instance in = tiny(9, 2);
    const size_t n = in.n();
    const int64_t M1 = cg::maxPatternLoad(in);
    if (M1 <= 0) continue;
    std::vector<int64_t> cap(n), dem(n);
    for (size_t i = 0; i < n; ++i) { cap[i] = std::min(in.d[i], in.c / in.w[i]); dem[i] = in.d[i]; }
    std::vector<cg::PairRow> rows;
    const int nr = (int) uni(0, 2);
    for (int r = 0; r < nr; ++r) {
      cg::PairRow pr;
      pr.i = (int) uni(0, (int64_t) n - 2);
      pr.j = (int) uni(pr.i + 1, (int64_t) n - 1);
      pr.sense = rng() & 1 ? 'L' : 'G';
      pr.rhs = 1;
      rows.push_back(pr);
    }
    std::vector<cg::SrRow> cuts;
    if (n >= 3 && (rng() & 1)) { cg::SrRow c; c.S = {0, 1, 2}; c.rhs = 1; cuts.push_back(c); }
    std::vector<double> y(n + rows.size() + cuts.size());
    for (size_t i = 0; i < n; ++i) y[i] = unif() * 1.3 * (double) in.w[i] / (double) M1;
    for (size_t r = 0; r < rows.size(); ++r) y[n + r] = (rows[r].sense == 'L' ? -1 : 1) * 0.2 * unif();
    for (size_t k = 0; k < cuts.size(); ++k) y[n + rows.size() + k] = -0.3 * unif();
    cg::PricerOptions po;
    po.eps = 1e-9;
    cg::ExactInfo E[2];
    std::vector<cg::Candidate> out[2];
    std::vector<int32_t> arg[2];
    for (int v = 0; v < 2; ++v) {
      po.price_k = v == 0 ? 1 : 30;
      cg::SplitPricer S(in, po, cap, rows, dem, cuts, M1, 10);
      E[v] = S.exact(y, y, out[v]);
      arg[v] = S.lastArgmax();
      ++checks;
      std::set<std::vector<int32_t>> seen;
      for (const auto &c : out[v]) {
        int64_t l = 0;
        bool caps = true;
        for (size_t i = 0; i < n; ++i) { l += c.a[i] * in.w[i]; caps &= c.a[i] >= 0 && c.a[i] <= cap[i]; }
        const double rc = S.reducedCost(c.a, y);
        if (l != M1 || !caps || std::fabs(rc - c.rc) > 1e-12 || !(c.rc < -1e-9) || !seen.insert(c.a).second)
          FAIL("split %d k%d: column load %lld rc %.3g vs %.3g", it, v ? 30 : 1, (long long) l, c.rc, rc);
      }
    }
    cols1 += (long) out[0].size();
    cols30 += (long) out[1].size();
    ++checks;
    if (E[0].ok != E[1].ok || (E[0].ok && E[0].nuBar != E[1].nuBar) || arg[0] != arg[1]) FAIL("split %d: nuBar %.17g vs %.17g", it, E[0].nuBar, E[1].nuBar);
    if (out[1].size() < out[0].size()) FAIL("split %d: fewer columns with price_k 30", it);
  }
  std::printf("split: %d nodes, columns %ld (price_k 1) / %ld (price_k 30)\n", iters, cols1, cols30);
}

// ---------------------------------------------------------------- perfect-packing instances
struct PP {
  Instance in;
  int64_t L = 0;
  std::vector<std::vector<int64_t>> bins;   // the planted packing (weights)
};
// L bins of load exactly c, 2 .. 4 items each (weights >= 1); weights merged into types
static PP planted(int Lmax, int64_t cmin, int64_t cmax, int kmin = 2, int kmax = 4) {
  PP P;
  P.in.c = uni(cmin, cmax);
  P.L = uni(2, Lmax);
  std::map<int64_t, int64_t> cnt;
  for (int64_t b = 0; b < P.L; ++b) {
    const int k = (int) uni(kmin, kmax);
    std::vector<int64_t> cutsV;
    for (int q = 0; q < k - 1; ++q) cutsV.push_back(uni(1, P.in.c - 1));
    std::sort(cutsV.begin(), cutsV.end());
    cutsV.erase(std::unique(cutsV.begin(), cutsV.end()), cutsV.end());
    std::vector<int64_t> ws;
    int64_t prev = 0;
    for (int64_t v : cutsV) { ws.push_back(v - prev); prev = v; }
    ws.push_back(P.in.c - prev);
    for (int64_t w : ws) ++cnt[w];
    P.bins.push_back(ws);
  }
  for (const auto &e : cnt) { P.in.w.push_back(e.first); P.in.d.push_back(e.second); }
  aggregate(P.in);
  P.in.name = "planted";
  return P;
}
// a random packing (first fit over a random item order), dense counts
static std::vector<std::vector<int32_t>> randomPacking(const Instance &in, int64_t cap) {
  std::vector<int> items;
  for (size_t i = 0; i < in.n(); ++i) for (int64_t k = 0; k < in.d[i]; ++k) items.push_back((int) i);
  std::shuffle(items.begin(), items.end(), rng);
  std::vector<std::vector<int32_t>> bins;
  std::vector<int64_t> load;
  for (int t : items) {
    size_t b = 0;
    while (b < bins.size() && load[b] + in.w[(size_t) t] > cap) ++b;
    if (b == bins.size()) { bins.emplace_back(in.n(), 0); load.push_back(0); }
    ++bins[b][(size_t) t];
    load[b] += in.w[(size_t) t];
  }
  return bins;
}
// is there a set of q disjoint subsets of the multiset `ws` each of weight `load`? (enumeration)
static bool disjointFull(std::vector<int64_t> ws, int64_t load, int q) {
  if (q == 0) return true;
  std::sort(ws.begin(), ws.end());
  if (ws.empty()) return false;
  // the first remaining item opens a bin or stays out; enumerate subsets containing it, else drop it
  const size_t m = ws.size();
  for (uint32_t mask = 0; mask < (1u << (m - 1)); ++mask) {
    int64_t s = ws[0];
    for (size_t k = 1; k < m; ++k) if (mask >> (k - 1) & 1u) s += ws[k];
    if (s != load) continue;
    std::vector<int64_t> rest;
    for (size_t k = 1; k < m; ++k) if (!(mask >> (k - 1) & 1u)) rest.push_back(ws[k]);
    if (disjointFull(rest, load, q - 1)) return true;
  }
  std::vector<int64_t> rest(ws.begin() + 1, ws.end());
  return disjointFull(rest, load, q);
}

static void testCover(int iters) {
  long found = 0, inf = 0;
  for (int it = 0; it < iters; ++it) {
    PP P = planted(5, 12, 40);
    Instance &in = P.in;
    // perturb half of them (no perfect packing in general)
    if (it % 2 && in.n() >= 2) { const size_t a = (size_t) uni(0, (int64_t) in.n() - 1); if (in.w[a] > 1) { --in.w[a]; in.w.push_back(1); in.d.push_back(1); --in.d[a]; if (in.d[a] == 0) { in.w.erase(in.w.begin() + (long) a); in.d.erase(in.d.begin() + (long) a); } aggregate(in); } }
    std::vector<int64_t> w = in.w, cnt = in.d;
    std::vector<double> prio(w.size());
    for (auto &v : prio) v = (double) uni(0, 1000);
    const bp::ExactCoverResult A = bp::exactCover(w, cnt, in.c, P.L, -1, 0), B = bp::exactCover(w, cnt, in.c, P.L, -1, 0, &prio);
    ++checks;
    if (A.status != B.status) FAIL("cover %d: %s vs %s", it, A.status.c_str(), B.status.c_str());
    for (const bp::ExactCoverResult *X : {&A, &B}) {
      if (X->status != "found") continue;
      std::vector<int64_t> cov(w.size(), 0);
      bool ok = (int64_t) X->bins.size() == P.L;
      for (const auto &b : X->bins) { int64_t l = 0; for (size_t i = 0; i < w.size(); ++i) { l += b[i] * w[i]; cov[i] += b[i]; } ok &= l == in.c; }
      ok &= cov == cnt;
      ++checks;
      if (!ok) FAIL("cover %d: invalid cover", it);
    }
    found += A.status == "found";
    inf += A.status == "infeasible";
  }
  std::printf("cover: %d instances, %ld found, %ld infeasible, verdicts equal with the MRV opener\n", iters, found, inf);
}

static void testL106(int iters) {
  long yes = 0, no = 0, partial = 0;
  for (int it = 0; it < iters; ++it) {
    PP P = planted(4, 12, 30);
    const Instance &in = P.in;
    const int64_t M1 = in.c;
    auto pk = randomPacking(in, M1);
    if ((int64_t) pk.size() <= P.L) continue;
    // B: at least two non-full bins (slack S <= M1), then 0 .. 2 full bins (at most 14 items)
    std::vector<int> nf, fu;
    for (size_t b = 0; b < pk.size(); ++b) {
      int64_t l = 0;
      for (size_t i = 0; i < in.n(); ++i) l += pk[b][i] * in.w[i];
      (l < M1 ? nf : fu).push_back((int) b);
    }
    std::shuffle(nf.begin(), nf.end(), rng);
    std::shuffle(fu.begin(), fu.end(), rng);
    std::vector<int> B;
    int64_t S = 0;
    size_t items = 0, nN = 0;
    const int kf = (int) uni(0, 2);
    const size_t tN = nf.size() >= 2 ? (size_t) uni(2, (int64_t) nf.size()) : 2;   // non-full bins wanted (fewer: partial, S < M1)
    for (int pass = 0; pass < 2; ++pass)
      for (int b : pass == 0 ? nf : fu) {
        if (pass == 0 && B.size() >= tN) break;
        if (pass == 1 && (int) (B.size() - nN) >= kf) break;
        int64_t l = 0;
        size_t k = 0;
        for (size_t i = 0; i < in.n(); ++i) { l += pk[(size_t) b][i] * in.w[i]; k += (size_t) pk[(size_t) b][i]; }
        if (S + (M1 - l) > M1 || items + k > 14) continue;
        B.push_back(b);
        S += M1 - l;
        items += k;
        if (pass == 0) nN = B.size();
      }
    if (nN < 2) continue;
    if (B.size() < 2 || S == 0) continue;
    std::vector<int64_t> ws;
    std::map<int64_t, int64_t> byW;
    for (int b : B) for (size_t i = 0; i < in.n(); ++i) for (int32_t q = 0; q < pk[(size_t) b][i]; ++q) { ws.push_back(in.w[i]); ++byW[in.w[i]]; }
    const int q = (int) B.size() - 1;
    const bool brute = disjointFull(ws, M1, q);
    if (S < M1) ++byW[S];
    std::vector<int64_t> w, cnt;
    for (const auto &e : byW) { w.push_back(e.first); cnt.push_back(e.second); }
    const bp::ExactCoverResult X = bp::exactCover(w, cnt, M1, S < M1 ? (int64_t) B.size() : q, -1, 0);
    ++checks;
    if ((X.status == "found") != brute) FAIL("l106 %d: cover %s vs brute %d (S %lld of %lld, |B| %zu)", it, X.status.c_str(), brute ? 1 : 0, (long long) S, (long long) M1, B.size());
    (brute ? yes : no) += 1;
    partial += S < M1;
  }
  std::printf("l106: %ld covers, %ld none (brute force agrees), %ld partial (S < M1)\n", yes, no, partial);
}

static void testPps(int iters) {
  long found = 0, runs = 0, invalid = 0, validated = 0, l106 = 0;
  std::map<std::string, long> by;
  for (int it = 0; it < iters; ++it) {
    PP P = planted(8, 20, 80);
    const Instance &in = P.in;
    const int64_t M1 = cg::maxPatternLoad(in);
    if (M1 != in.c) continue;
    auto pk = randomPacking(in, M1);
    if ((int64_t) pk.size() <= P.L) continue;
    bp::PpsOptions po;
    po.validate = true;
    po.seed = (uint64_t) it;
    po.restart_unit = 200;
    bp::Pps S(in, M1, po);
    if (!S.addSeed(pk)) { FAIL("pps %d: seed rejected (%zu bins, L %lld)", it, pk.size(), (long long) P.L); continue; }
    ++runs;
    S.run(0.05);
    const auto &T = S.stats();
    invalid += T.invalid;
    validated += T.validated;
    l106 += T.l106_viol;
    if (S.found()) {
      ++found;
      ++by[T.found_by];
      const auto B = S.packing();
      std::vector<int64_t> cov(in.n(), 0);
      bool ok = (int64_t) B.size() == P.L;
      for (const auto &b : B) { int64_t l = 0; for (size_t i = 0; i < in.n(); ++i) { l += b[i] * in.w[i]; cov[i] += b[i]; } ok &= l == M1; }
      ok &= cov == in.d;
      ++checks;
      if (!ok) FAIL("pps %d: the packing found is not perfect", it);
    }
  }
  checks += validated;
  if (invalid) FAIL("pps: %ld invalid states of %ld", invalid, validated);
  if (l106) FAIL("pps: %ld violations", l106);
  if (runs > 0 && found == 0) FAIL("pps: no perfect packing found in %ld runs", runs);
  std::string s;
  for (const auto &e : by) s += " " + e.first + ":" + std::to_string(e.second);
  std::printf("pps: %ld runs from random packings, %ld perfect packings found (by%s), %ld states validated\n", runs, found, s.c_str(), validated);
}

static void testP107(int iters) {
  long chk = 0, viol = 0, inst = 0;
  for (int it = 0; it < iters; ++it) {
    Instance in = tiny(10, 3);
    const int64_t M1 = cg::maxPatternLoad(in), W = in.totalWeight();
    if (M1 <= 0) continue;
    bp::BpResult R;
    R.ub = (W + M1 - 1) / M1 + 1;
    bp::theoremPass(in, R, 10);
    const long c = std::atol(R.x21["th_p107_chk"].c_str()), v = std::atol(R.x21["th_p107_viol"].c_str());
    chk += c;
    viol += v;
    inst += c > 0;
  }
  checks += chk;
  if (viol) FAIL("p107: %ld violations of %ld", viol, chk);
  if (chk == 0) FAIL("p107: nothing checked");
  std::printf("p107: %ld instances, %ld per-type counts checked against enumeration, %ld violations\n", inst, chk, viol);
}

// ---------------------------------------------------------------- N1: complete separation
static void testSep(int iters) {
  long cutsC = 0, cutsA = 0;
  for (int it = 0; it < iters; ++it) {
    const bool big = it % 2 == 1;   // neighbourhoods beyond the anchor pass's 12
    const size_t n = big ? (size_t) uni(16, 22) : (size_t) uni(6, 12);
    std::vector<int64_t> rhs(n, 1);
    std::vector<std::pair<std::vector<int32_t>, double>> sol;
    const int cols = big ? (int) uni(14, 26) : (int) uni(5, 14);
    for (int k = 0; k < cols; ++k) {
      std::vector<int32_t> a(n, 0);
      const int sz = big ? (int) uni(3, 6) : (int) uni(2, 4);
      for (int q = 0; q < sz; ++q) a[(size_t) uni(0, (int64_t) n - 1)] = 1;
      sol.emplace_back(a, 0.1 + 0.8 * unif());
    }
    bp::SepStats sA, sC;
    const auto A = bp::separateRank1(sol, rhs, 1000000, {}, 0, 345, 1e-6, &sA, 12, 0);
    const auto C = bp::separateRank1(sol, rhs, 1000000, {}, 0, 345, 1e-6, &sC, 12, 1LL << 40);
    auto key = [](const cg::SrRow &r) { std::vector<int> k = r.S; k.push_back(-1); for (size_t e = 0; e < r.S.size(); ++e) k.push_back(r.mult(e)); k.push_back(-r.q); return k; };
    std::set<std::vector<int>> ka, kc;
    for (const auto &c : A) if (c.cut.S.size() >= 4) ka.insert(key(c.cut));
    for (const auto &c : C) if (c.cut.S.size() >= 4) kc.insert(key(c.cut));
    // brute force: the fractional support, its co-occurrence (fractional columns), every 4- / 5-set with a member adjacent to all others
    std::vector<int> T;
    std::vector<std::vector<char>> adj(n, std::vector<char>(n, 0));
    std::vector<char> inT(n, 0);
    for (const auto &c : sol) {
      const double f = c.second - std::floor(c.second);
      if (f <= 1e-6 || f >= 1 - 1e-6) continue;
      for (size_t i = 0; i < n; ++i) if (c.first[i] > 0) { inT[i] = 1; for (size_t j = 0; j < n; ++j) if (j != i && c.first[j] > 0) adj[i][j] = 1; }
    }
    for (size_t i = 0; i < n; ++i) if (inT[i]) T.push_back((int) i);
    std::set<std::vector<int>> want;
    auto evalCut = [&](const cg::SrRow &cut) {
      double lhs = 0;
      for (const auto &c : sol) lhs += c.second * (double) cg::srCoef(cut, c.first);
      return lhs - (double) cg::srFloor(cut, rhs);
    };
    const size_t m = T.size();
    std::vector<int> pick;
    std::function<void(size_t, size_t)> rec = [&](size_t s, size_t k) {
      if (pick.size() == k) {
        bool hub = false;
        for (int a : pick) { bool all = true; for (int b : pick) if (b != a && !adj[(size_t) a][(size_t) b]) all = false; hub |= all; }
        if (!hub) return;
        const int rot = k == 4 ? 4 : 1;
        for (int r = 0; r < rot; ++r) {
          cg::SrRow cut;
          cut.S = pick;
          cut.q = 3;
          cut.u.assign(k, 1);
          if (k == 4) cut.u[(size_t) r] = 2;
          int64_t rr = 0;
          for (size_t e = 0; e < k; ++e) rr += cut.u[e] * rhs[(size_t) pick[e]];
          cut.rhs = (double) (rr / 3);
          if (evalCut(cut) > 1e-6) want.insert(key(cut));
        }
        return;
      }
      for (size_t q = s; q < m; ++q) { pick.push_back(T[q]); rec(q + 1, k); pick.pop_back(); }
    };
    rec(0, 4);
    rec(0, 5);
    ++checks;
    if (kc != want) FAIL("sep %d: complete pass %zu cuts vs brute force %zu", it, kc.size(), want.size());
    for (const auto &k : ka) if (!kc.count(k)) { FAIL("sep %d: an anchor-pass cut missing from the complete pass", it); break; }
    cutsC += (long) kc.size();
    cutsA += (long) ka.size();
  }
  std::printf("sep: %d solutions, 4/5-cuts %ld (anchor pass) / %ld (complete pass = brute force)\n", iters, cutsA, cutsC);
}

// ---------------------------------------------------------------- the switches in the solver
static void testSolve(int iters) {
  const std::vector<std::vector<std::string>> arms = {
      {"preset=engine-ablation"},
      {"preset=engine-ablation", "price_k=10", "safeguard=v20", "cut_nodes=root-lift"},
      {"preset=engine-ablation", "price_k=30", "cut_loop=budget", "cut_root_rounds=40", "cut_cleanup=on", "cut_sep45=complete", "cut_node_cap=3"},
      {"preset=engine-ablation", "pps=on", "interleave=on", "slice0_work=0.001", "rm_mip=on", "rm_mip_s=2"},
      {"preset=engine-ablation", "pps=on", "pps_budget=0.01", "price_k=10", "cut_loop=budget", "cut_cleanup=on", "safeguard=v20", "cut_nodes=root-lift"},
      // the engine forced: an (L + 1)-packing to start (ub_start), no root primal side: PPS and the rm-MIP must act
      {"preset=engine-ablation", "pps=on", "interleave=on", "slice0_work=0.0005", "primal=off", "root_restarts=0"},
      {"preset=engine-ablation", "pps=on", "pps_budget=0.05", "primal=off", "root_restarts=0", "rm_mip=on", "rm_mip_s=2"}};
  long runs = 0, ok = 0, perfect = 0, ppsFound = 0;
  std::map<std::string, long> engine;
  for (int it = 0; it < iters; ++it) {
    PP P = planted(7, 20, 60);
    Instance in = P.in;
    if (it % 2) {   // move weight between two items of different planted bins: often no perfect packing (W unchanged)
      std::map<int64_t, int64_t> cnt;
      for (size_t i = 0; i < in.n(); ++i) cnt[in.w[i]] = in.d[i];
      auto take = [&](int64_t w) { if (--cnt[w] == 0) cnt.erase(w); };
      const auto &b0 = P.bins[0], &b1 = P.bins[1];
      const int64_t a = b0[0], b = b1[0];
      if (b > 1) { take(a); take(b); ++cnt[a + 1]; ++cnt[b - 1]; }
      in.w.clear();
      in.d.clear();
      for (const auto &e : cnt) { in.w.push_back(e.first); in.d.push_back(e.second); }
      aggregate(in);
    }
    const bp::ExactCoverResult X = bp::exactCover(in.w, in.d, in.c, P.L, -1, 0);
    if (X.status == "limit") continue;
    perfect += X.status == "found";
    int64_t ref = -1;
    for (size_t ai = 0; ai < arms.size(); ++ai) {
      const auto &kv = arms[ai];
      bp::BpOptions o;
      o.time_limit = 30;
      o.threads = 1;
      o.deterministic = true;
      for (const auto &s : kv) {
        const size_t eq = s.find('=');
        if (!o.set(s.substr(0, eq), s.substr(eq + 1))) { FAIL("solve: option %s", s.c_str()); return; }
      }
      if (ai >= 5) o.ub_start = P.L + 1;
      const bp::BpResult R = bp::solve(in, o);
      ++runs;
      for (const char *k : {"pps_on", "il_on"}) { auto f = R.x21.find(k); if (f != R.x21.end() && f->second == "1") ++engine[k]; }
      { auto f = R.x21.find("rm_status"); if (f != R.x21.end() && f->second != "off") ++engine["rm:" + f->second]; }
      { auto f = R.x21.find("inc_who"); if (f != R.x21.end()) ++engine["inc:" + f->second]; }
      ++checks;
      if (R.status != "optimal" || !R.solution_valid) { FAIL("solve %d arm %zu: status %s valid %d", it, ai, R.status.c_str(), R.solution_valid ? 1 : 0); continue; }
      if (ref < 0) ref = R.ub;
      bool good = R.ub == ref;
      if (X.status == "found") good &= R.ub == P.L;
      else good &= R.ub > P.L;
      if (!good) FAIL("solve %d arm %zu: UB %lld (first arm %lld, L %lld, perfect %s)", it, ai, (long long) R.ub, (long long) ref, (long long) P.L, X.status.c_str());
      ok += good;
      auto f = R.x21.find("pps_found");
      ppsFound += f != R.x21.end() && f->second == "1";
      auto v = R.x21.find("th_l106_viol");
      if (v != R.x21.end() && v->second != "0" && !v->second.empty()) FAIL("solve %d: violated", it);
    }
  }
  std::string e;
  for (const auto &kv : engine) e += " " + kv.first + ":" + std::to_string(kv.second);
  std::printf("solve: %ld runs (%zu arms), %ld optimal and correct, %ld instances with a perfect packing, PPS found %ld packings;%s\n", runs, arms.size(), ok,
              perfect, ppsFound, e.c_str());
  if (engine["pps_on"] == 0 && engine["rm:packing"] == 0) FAIL("solve: the engine never ran");
}

// I1: the interleaving (slices, deterministic; and the thread mode) on AI-201 / ANI-201 instances with the root's primal side (dives,
// restarts) off, so that the root stays open at σ = 0 with the portfolio's UB = L1 + 1: every run certified with the known optimum
// (AI: L1, ANI: L1 + 1); the engine and the tree both act
static void testInterleave(int iters) {
  long runs = 0, il = 0, byP = 0, byT = 0, found = 0;
  const char *names[] = {"AI/201_2500_DI_0", "AI/201_2500_DI_1", "AI/201_2500_DI_10", "AI/201_2500_DI_20", "AI/201_2500_DI_5", "ANI/201_2500_NR_2",
                         "ANI/201_2500_NR_1", "AI/201_2500_DI_30"};
  const int nn = std::min<int>(8, std::max(2, iters));
  for (int it = 0; it < nn; ++it) {
    Instance in;
    std::string err;
    const std::string path = std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks/ANI_AI_CSP/" + names[it] + ".txt";
    if (!readCsp(path, in, &err)) { FAIL("interleave: %s", err.c_str()); continue; }
    const int64_t W = in.totalWeight(), L1 = (W + in.c - 1) / in.c;
    const bool ani = std::string(names[it]).rfind("ANI", 0) == 0;
    for (int thr : {1, 2}) {
      bp::BpOptions o;
      o.time_limit = 120;
      o.threads = thr;
      o.deterministic = thr == 1;
      for (const char *kv : {"preset=engine-ablation", "pps=on", "interleave=on", "primal=off", "root_restarts=0", "price_k=10"}) {
        const std::string s = kv;
        const size_t eq = s.find('=');
        if (!o.set(s.substr(0, eq), s.substr(eq + 1))) { FAIL("interleave: option %s", kv); return; }
      }
      const bp::BpResult R = bp::solve(in, o);
      ++runs;
      ++checks;
      auto g = [&](const char *k) { auto f = R.x21.find(k); return f == R.x21.end() ? std::string() : f->second; };
      if (std::getenv("TEST22_VERBOSE"))
        std::printf("  %s thr %d: %s UB %lld L1 %lld t %.1f il %s mode %s closed %s pps_found %s inc %s slices %s/%s work %s/%s\n", names[it], thr, R.status.c_str(),
                    (long long) R.ub, (long long) L1, R.time, g("il_on").c_str(), g("il_mode").c_str(), g("il_closed_by").c_str(), g("pps_found").c_str(),
                    g("inc_who").c_str(), g("il_slices_p").c_str(), g("il_slices_t").c_str(), g("il_work_p").c_str(), g("il_work_t").c_str());
      if (R.status == "optimal" && (!R.solution_valid || R.ub != (ani ? L1 + 1 : L1)))
        FAIL("interleave %s (threads %d): UB %lld, known %lld", names[it], thr, (long long) R.ub, (long long) (ani ? L1 + 1 : L1));
      if (R.status == "optimal" && R.ub > R.lb) FAIL("interleave %s: optimal with UB > LB", names[it]);
      il += g("il_on") == "1";
      byP += g("il_closed_by") == "primal";
      byT += g("il_closed_by") == "tree";
      found += g("pps_found") == "1";
      if (!g("th_l106_viol").empty() && g("th_l106_viol") != "0") FAIL("interleave %s: violated", names[it]);
    }
  }
  if (il == 0) FAIL("interleave: never interleaved");
  std::printf("interleave: %ld runs, %ld interleaved (closed by the engine %ld, by the tree %ld), PPS packings %ld\n", runs, il, byP, byT, found);
}

// regression: the interleaving's engine slice
// runs into the deadline with tree nodes left; the run must end at timeout, never optimal with open nodes. A huge first slice makes the
// engine take the whole time after the root.
static void testInterleaveTimeout() {
  long runs = 0;
  for (const char *nm : {"AI/201_2500_DI_0", "AI/201_2500_DI_5"}) {
    Instance in;
    std::string err;
    if (!readCsp(std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks/ANI_AI_CSP/" + nm + ".txt", in, &err)) { FAIL("interleave-timeout: %s", err.c_str()); continue; }
    const int64_t L1 = (in.totalWeight() + in.c - 1) / in.c;
    bp::BpOptions o;
    o.time_limit = 6;
    o.threads = 1;
    o.deterministic = true;
    for (const char *kv : {"preset=engine-ablation", "pps=on", "interleave=on", "primal=off", "root_restarts=0", "price_k=30", "slice0_work=1e6", "slice_cap_work=1e6"}) {
      const std::string s = kv;
      const size_t eq = s.find('=');
      if (!o.set(s.substr(0, eq), s.substr(eq + 1))) { FAIL("interleave-timeout: option %s", kv); return; }
    }
    const bp::BpResult R = bp::solve(in, o);
    ++runs;
    ++checks;
    auto f = R.x21.find("il_on");
    std::printf("  %s: status %s UB %lld LB %lld L1 %lld il %s t %.1f\n", nm, R.status.c_str(), (long long) R.ub, (long long) R.lb, (long long) L1,
                f == R.x21.end() ? "-" : f->second.c_str(), R.time);
    if (R.status == "optimal" && R.ub != L1) FAIL("interleave-timeout %s: optimal with UB %lld != L1 %lld", nm, (long long) R.ub, (long long) L1);
    if (R.status == "optimal" && R.lb != R.ub) FAIL("interleave-timeout %s: optimal with LB %lld < UB %lld", nm, (long long) R.lb, (long long) R.ub);
  }
  // the deterministic form: the loop ends after one tree slice with nodes left (test_il_stop), as when a tree slice's last node ends
  // at the deadline: the run must not be optimal
  for (const char *nm : {"AI/201_2500_DI_0", "AI/201_2500_DI_5"}) {
    Instance in;
    std::string err;
    if (!readCsp(std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks/ANI_AI_CSP/" + nm + ".txt", in, &err)) continue;
    const int64_t L1 = (in.totalWeight() + in.c - 1) / in.c;
    bp::BpOptions o;
    o.time_limit = 60;
    o.threads = 1;
    o.deterministic = true;
    for (const char *kv : {"preset=engine-ablation", "pps=on", "interleave=on", "primal=off", "root_restarts=0", "price_k=30", "slice0_work=0.001", "test_il_stop=1"}) {
      const std::string s = kv;
      const size_t eq = s.find('=');
      o.set(s.substr(0, eq), s.substr(eq + 1));
    }
    const bp::BpResult R = bp::solve(in, o);
    ++runs;
    ++checks;
    std::printf("  %s (test_il_stop): status %s UB %lld LB %lld L1 %lld nodes %ld\n", nm, R.status.c_str(), (long long) R.ub, (long long) R.lb, (long long) L1, R.nodes);
    if (R.status == "optimal" && (R.ub != L1 || R.lb != R.ub)) FAIL("interleave-timeout %s: optimal with open nodes (UB %lld, L1 %lld)", nm, (long long) R.ub, (long long) L1);
  }
  std::printf("interleave-timeout: %ld runs\n", runs);
}

int main(int argc, char **argv) {
  const double scale = argc > 1 ? std::atof(argv[1]) : 1.0;
  const char *only = std::getenv("TEST22_ONLY");
  auto run = [&](const char *name) { return !only || std::string(only) == name; };
  const auto t0 = std::chrono::steady_clock::now();
  if (run("kbest")) testKbest(std::max(10, (int) (3000 * scale)));
  if (run("split")) testSplit(std::max(10, (int) (2000 * scale)));
  if (run("cover")) testCover(std::max(10, (int) (1000 * scale)));
  if (run("l106")) testL106(std::max(10, (int) (2000 * scale)));
  if (run("pps")) testPps(std::max(10, (int) (300 * scale)));
  if (run("p107")) testP107(std::max(10, (int) (300 * scale)));
  if (run("sep")) testSep(std::max(10, (int) (500 * scale)));
  if (run("solve")) testSolve(std::max(4, (int) (60 * scale)));
  if (run("interleave")) testInterleave(std::max(4, (int) (60 * scale)));
  if (run("iltimeout")) testInterleaveTimeout();
  std::printf("test_engine: %ld checks, %ld failures, %.1f s\n", checks, fails,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return fails ? 1 : 0;
}
