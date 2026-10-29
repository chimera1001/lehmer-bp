// test_heuristics.cpp — Part C: Theorem 2 (SS-inf = FFD) checked with
// ssknap at s = (c+1) ln N + 1 on 500 random CSP instances (and mismatches at
// s = 3); heuristics and bounds against brute-force optima on tiny instances;
// a smoke test on benchmark files against the BPPLIB optima.
#include <algorithm>
#include <cmath>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "lbp/Bounds.h"
#include "lbp/Heuristics.h"
#include "lbp/Readers.h"

using namespace lbp;

static long fails = 0, checks = 0;
#define FAIL(...) do { std::fprintf(stderr, "FAIL " __VA_ARGS__); std::fputc('\n', stderr); ++fails; } while (0)

static uint64_t rs = 777;
static uint64_t rnd() {
  uint64_t z = (rs += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
static int64_t uni(int64_t lo, int64_t hi) { return lo + (int64_t) (rnd() % (uint64_t) (hi - lo + 1)); }

static Instance randomInstance(int64_t cmin, int64_t cmax, int nmax, int dmax) {
  Instance in;
  in.c = uni(cmin, cmax);
  int n = (int) uni(1, nmax);
  std::vector<int64_t> ws;
  for (int i = 0; i < n; ++i) {
    int64_t w = uni(1, in.c);
    bool dup = false;
    for (int64_t x : ws) dup |= x == w;
    if (dup) continue;
    ws.push_back(w);
  }
  std::sort(ws.rbegin(), ws.rend());
  for (int64_t w : ws) { in.w.push_back(w); in.d.push_back(uni(1, dmax)); }
  return in;
}

static void theorem32(int count) {
  long mism_big = 0, mism3 = 0, skipped = 0, f0 = fails;
  for (int k = 0; k < count; ++k) {
    Instance in = randomInstance(10, 40, 8, 4);
    double N = (double) in.totalDemand();
    double s = (double) (in.c + 1) * std::log(std::max(N, 2.0)) + 1;
    double wmin = (double) in.w.back(), wmax = (double) in.w.front();
    if (s * std::log(wmax / wmin) > 700) { ++skipped; continue; }   // double profits would underflow
    heur::Packing F = heur::ffd(in);
    heur::SsOptions o;
    o.s = s;
    heur::SsResult R = heur::ssHeuristic(in, o);
    ++checks;
    if (R.status != "ok" || R.engine != "ssknap") { FAIL("SS big s status %s", R.status.c_str()); continue; }
    if (!heur::validPacking(in, R.packing)) FAIL("SS big s invalid packing");
    if (R.packing.bins != F.bins) {
      ++mism_big;
      if (mism_big <= 3) FAIL("Theorem 2: SS(s=%.1f) != FFD (c=%lld, N=%.0f, %lld vs %lld bins)", s, (long long) in.c, N,
                              (long long) R.packing.nbins(), (long long) F.nbins());
    }
    o.s = 3;
    heur::SsResult R3 = heur::ssHeuristic(in, o);
    if (R3.packing.bins != F.bins) ++mism3;
  }
  std::printf("Theorem 3.2: %d instances (%ld skipped for underflow), SS(s=(c+1)lnN+1) != FFD: %ld; SS-3 != FFD (bin sequence): %ld; failures %ld\n",
              count, skipped, mism_big, mism3, fails - f0);
  if (mism3 == 0) FAIL("expected SS-3 to differ from FFD on some instances");
}

// brute-force optimum by recursion over residual demands (the bin with the
// largest remaining item is enumerated first)
static std::map<std::vector<int64_t>, int> memo;
static int optRec(const Instance &in, std::vector<int64_t> &r) {
  int i0 = -1;
  for (size_t i = 0; i < r.size(); ++i) if (r[i] > 0) { i0 = (int) i; break; }   // weights non-increasing
  if (i0 < 0) return 0;
  auto it = memo.find(r);
  if (it != memo.end()) return it->second;
  int best = 1 << 30;
  std::vector<int64_t> a(r.size(), 0);
  // enumerate patterns containing one copy of item i0
  r[i0]--;
  int64_t cap = in.c - in.w[i0];
  std::function<void(size_t, int64_t)> rec = [&](size_t j, int64_t left) {
    if (j == r.size()) {
      for (size_t q = 0; q < r.size(); ++q) r[q] -= a[q];
      best = std::min(best, 1 + optRec(in, r));
      for (size_t q = 0; q < r.size(); ++q) r[q] += a[q];
      return;
    }
    for (int64_t t = 0; t <= r[j] && t * in.w[j] <= left; ++t) { a[j] = t; rec(j + 1, left - t * in.w[j]); }
    a[j] = 0;
  };
  rec(0, cap);
  r[i0]++;
  memo[r] = best;
  return best;
}

static void smallExact(int count) {
  long f0 = fails, ss_opt = 0, ffd_opt = 0;
  const double ss[] = {1, 1.5, 2, 3, INFINITY};
  for (int k = 0; k < count; ++k) {
    Instance in = randomInstance(10, 60, 5, 3);
    memo.clear();
    std::vector<int64_t> r = in.d;
    int opt = optRec(in, r);
    int64_t l1 = bounds::L1(in), l2 = bounds::L2(in);
    ++checks;
    if (!(l1 <= l2 && l2 <= opt)) FAIL("bounds: L1=%lld L2=%lld OPT=%d", (long long) l1, (long long) l2, opt);
    for (double s : {1.0, 1.5, 2.0, 3.0, 4.0, 6.0}) {
      bounds::LehmerLB lb = bounds::lehmerBound(in, s);
      if (lb.status != "ok" || lb.lb > opt) FAIL("LB(%g)=%lld > OPT=%d (%s)", s, (long long) lb.lb, opt, lb.status.c_str());
      if (s == 1 && lb.lb < l1) FAIL("LB(1)=%lld < L1=%lld", (long long) lb.lb, (long long) l1);
    }
    std::vector<heur::Packing> packs = {heur::ffd(in), heur::bfd(in)};
    for (double s : ss)
      for (heur::Seed sd : {heur::Seed::None, heur::Seed::Largest, heur::Seed::LargeItems}) {
        heur::SsOptions o; o.s = s; o.seed = sd;
        heur::SsResult R = heur::ssHeuristic(in, o);
        if (R.status != "ok") FAIL("SS status %s", R.status.c_str());
        packs.push_back(R.packing);
        if (s == 2 && sd == heur::Seed::None && R.packing.nbins() == opt) ++ss_opt;
      }
    if (packs[0].nbins() == opt) ++ffd_opt;
    for (const auto &P : packs) {
      if (!heur::validPacking(in, P)) FAIL("invalid packing");
      if (P.nbins() < opt) FAIL("heuristic below the optimum: %lld < %d", (long long) P.nbins(), opt);
    }
    heur::FfStats f = heur::firstFitRandom(in, true, 20, 5), g = heur::firstFitRandom(in, false, 20, 5);
    if (f.best < opt || g.best < opt || f.mean < f.best || g.mean < g.best) FAIL("FF stats");
    heur::Portfolio P = heur::portfolio(in, {1, 1.5, 2, 3, INFINITY}, {heur::Seed::None, heur::Seed::Largest}, 0, 2);
    int64_t mn = 1 << 30;
    for (const auto &rr : P.runs) mn = std::min(mn, rr.packing.nbins());
    if (P.ub != mn || P.ub < opt) FAIL("portfolio ub");
    for (const auto &pat : P.patterns) {
      int64_t load = 0;
      for (size_t i = 0; i < in.n(); ++i) load += pat[i] * in.w[i];
      if (load > in.c) FAIL("portfolio pattern infeasible");
    }
  }
  std::printf("tiny instances vs brute-force optimum: %d (FFD optimal on %ld, SS-2 on %ld), failures %ld\n", count, ffd_opt, ss_opt, fails - f0);
}

static void benchmarkSmoke() {
  std::map<std::string, int64_t> opt;
  std::ifstream f(std::string(LBP_REPO_DIR) + "/paper/known_optima.csv");
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    std::vector<std::string> v;
    std::stringstream ss(line);
    std::string t;
    while (std::getline(ss, t, ',')) v.push_back(t);
    if (v.size() > 3 && !v[3].empty()) opt[v[1]] = std::stoll(v[3]);
  }
  const char *files[] = {"Falkenauer_CSP/Falkenauer_U/Falkenauer_u120_00.txt", "Falkenauer_CSP/Falkenauer_T/Falkenauer_t60_00.txt",
                         "Scholl_CSP/Scholl_1/N1C1W1_A.txt", "Scholl_CSP/Scholl_2/N1W1B1R0.txt", "Scholl_CSP/Scholl_3/HARD0.txt",
                         "Schwerin_CSP/Schwerin_1/Schwerin1_BPP1.txt", "Waescher_CSP/Waescher_TEST0005.txt", "Hard28_CSP/Hard28_BPP13.txt",
                         "Randomly_Generated_CSP/BPP_100_100_0.1_0.7_0.txt", "ANI_AI_CSP/ANI/201_2500_NR_0.txt"};
  long f0 = fails;
  for (const char *fn : files) {
    Instance in;
    std::string err;
    if (!readCsp(std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks/" + fn, in, &err)) { FAIL("%s", err.c_str()); continue; }
    int64_t o = opt.count(in.name) ? opt[in.name] : -1;
    heur::Portfolio P = heur::portfolio(in, 60, 4);   // default portfolio
    int64_t l2 = bounds::L2(in);
    ++checks;
    for (const auto &r : P.runs) if (r.status == "ok" && !heur::validPacking(in, r.packing)) FAIL("%s: invalid packing", fn);
    if (o > 0 && (P.ub < o || l2 > o)) FAIL("%s: UB %lld / L2 %lld vs OPT %lld", fn, (long long) P.ub, (long long) l2, (long long) o);
    std::printf("  %-50s OPT %3lld  L2 %3lld  portfolio UB %3lld  patterns %zu\n", fn, (long long) o, (long long) l2, (long long) P.ub, P.patterns.size());
  }
  std::printf("benchmark smoke: failures %ld\n", fails - f0);
}

// SS-1+ picks, bin by bin, the max-load pattern of maximal
// T = sum a_i w_i ln w_i (brute force over the residual); both engines (ssknap with
// s = 1 + 1/(4 c ln c), and bouknap on lexicographic integer profits). Plus: the
// bitset SS-1 picks a max-load pattern; the default portfolio is valid, ub = min, and
// its pattern list does not depend on the thread count; bouknap-scaled runs are valid.
static void ssPlusAndPortfolio(int count) {
  long f0 = fails, tie_cases = 0;
  for (int k = 0; k < count; ++k) {
    Instance in = randomInstance(10, 60, 6, 3);
    for (int eng = 0; eng < 2; ++eng) {
      heur::SsOptions o;
      o.plus = true;
      if (eng == 1) o.dp_budget = 0;   // force bouknap-lex
      heur::SsResult R = heur::ssHeuristic(in, o);
      ++checks;
      if (R.status != "ok" || R.engine != (eng ? "bouknap-lex" : "ssknap")) { FAIL("SS-1+ status %s engine %s", R.status.c_str(), R.engine.c_str()); continue; }
      if (!heur::validPacking(in, R.packing)) { FAIL("SS-1+ invalid packing"); continue; }
      std::vector<int64_t> r = in.d;
      for (const auto &bin : R.packing.bins) {
        // brute force over the residual r: max load, then max T
        int64_t bestL = -1, nties = 0;
        double bestT = -1;
        std::vector<int64_t> a(in.n(), 0);
        std::function<void(size_t, int64_t)> rec = [&](size_t j, int64_t left) {
          if (j == in.n()) {
            int64_t L = in.c - left;
            double T = 0;
            for (size_t i = 0; i < in.n(); ++i) T += (double) a[i] * (double) in.w[i] * std::log((double) in.w[i]);
            if (L > bestL || (L == bestL && T > bestT + 1e-9)) { bestL = L; bestT = T; nties = 1; }
            else if (L == bestL && std::fabs(T - bestT) <= 1e-9) ++nties;
            return;
          }
          for (int64_t t = 0; t <= r[j] && t * in.w[j] <= left; ++t) { a[j] = t; rec(j + 1, left - t * in.w[j]); }
          a[j] = 0;
        };
        rec(0, in.c);
        int64_t L = 0;
        double T = 0;
        for (size_t i = 0; i < in.n(); ++i) {
          L += bin[i] * in.w[i];
          T += (double) bin[i] * (double) in.w[i] * std::log((double) in.w[i]);
          r[i] -= bin[i];
        }
        if (L != bestL || std::fabs(T - bestT) > 1e-9 * (1 + bestT)) {
          FAIL("SS-1+ (%s): bin load %lld T %.12g, best load %lld T %.12g", R.engine.c_str(), (long long) L, T, (long long) bestL, bestT);
          break;
        }
        if (nties > 1) ++tie_cases;
      }
    }
    // bitset SS-1: every bin has the maximum load of its residual
    {
      heur::SsOptions o;
      o.s = 1;
      heur::SsResult R = heur::ssHeuristic(in, o);
      if (R.status != "ok" || R.engine != "bitset" || !heur::validPacking(in, R.packing)) FAIL("SS-1 bitset status %s engine %s", R.status.c_str(), R.engine.c_str());
      heur::SsOptions q = o;
      q.plus = true;
      heur::SsResult Q = heur::ssHeuristic(in, q);
      std::vector<int64_t> r = in.d;
      for (size_t b = 0; b < R.packing.bins.size(); ++b) {
        std::function<int64_t(size_t, int64_t)> best = [&](size_t j, int64_t left) -> int64_t {
          if (j == in.n()) return in.c - left;
          int64_t m = 0;
          for (int64_t t = 0; t <= r[j] && t * in.w[j] <= left; ++t) m = std::max(m, best(j + 1, left - t * in.w[j]));
          return m;
        };
        int64_t L = 0, Lb = best(0, in.c);
        for (size_t i = 0; i < in.n(); ++i) { L += R.packing.bins[b][i] * in.w[i]; r[i] -= R.packing.bins[b][i]; }
        if (L != Lb) { FAIL("SS-1 bitset: bin %zu load %lld, max %lld", b, (long long) L, (long long) Lb); break; }
      }
      if (!Q.packing.bins.empty() && !R.packing.bins.empty()) {   // first bins: same load
        int64_t a = 0, b = 0;
        for (size_t i = 0; i < in.n(); ++i) { a += R.packing.bins[0][i] * in.w[i]; b += Q.packing.bins[0][i] * in.w[i]; }
        if (a != b) FAIL("SS-1 and SS-1+ first-bin loads differ: %lld vs %lld", (long long) a, (long long) b);
      }
    }
    // bouknap-scaled (forced) and the default portfolio
    {
      heur::SsOptions o;
      o.s = 1.5;
      o.large_c = 0;
      heur::SsResult R = heur::ssHeuristic(in, o);
      if (R.status != "ok" || R.engine != "bouknap-scaled" || !heur::validPacking(in, R.packing)) FAIL("bouknap-scaled status %s", R.status.c_str());
      heur::Portfolio P1 = heur::portfolio(in, 0, 1), P4 = heur::portfolio(in, 0, 4);
      int64_t mn = 1 << 30;
      for (const auto &rr : P1.runs) { if (rr.status != "ok" || !heur::validPacking(in, rr.packing)) FAIL("portfolio run invalid"); mn = std::min(mn, rr.packing.nbins()); }
      if (P1.ub != mn || P1.runs.size() != 8 || P1.names[0] != "SS-1" || P1.runs[P1.best].packing.nbins() != P1.ub) FAIL("default portfolio ub");
      if (P1.patterns != P4.patterns || P1.ub != P4.ub) FAIL("default portfolio depends on the thread count");
    }
  }
  std::printf("SS-1+ vs brute force (max load, then max T), both engines; bitset SS-1 max load; default portfolio: %d instances (%ld bins with exact (load,T) ties), failures %ld\n",
              count, tie_cases, fails - f0);
}

int main(int argc, char **argv) {
  setenv("LBP_KERNEL_CHECK", "all", 1);   // validate every kernel call in this test
  int n32 = argc > 1 ? std::atoi(argv[1]) : 500;
  theorem32(n32);
  smallExact(300);
  ssPlusAndPortfolio(300);
  benchmarkSmoke();
  std::printf("%ld checks, %ld failures\n", checks, fails);
  return fails ? 1 : 0;
}
