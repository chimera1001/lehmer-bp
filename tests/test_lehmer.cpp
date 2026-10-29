// test_lehmer.cpp — Part B: Lehmer library. Mandatory checks:
// Theorem 1 (dominance => Z_F1(s) >= Z_F2(s) for s >= 1, 1e5 random pairs;
// counterexamples expected at s = 0.5) and (envelope with its
// equality cases). Plus numerics against long double direct evaluation.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "lbp/Instance.h"
#include "lbp/Lehmer.h"

using namespace lbp;
using namespace lbp::lehmer;

static long fails = 0, checks = 0;
#define FAIL(...) do { std::fprintf(stderr, "FAIL " __VA_ARGS__); std::fputc('\n', stderr); ++fails; } while (0)

static uint64_t rs = 12345;
static uint64_t rnd() {
  uint64_t z = (rs += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
static long uni(long lo, long hi) { return lo + (long) (rnd() % (uint64_t) (hi - lo + 1)); }

static long double Zdirect(const Pattern &a, double s) {
  long double z = 0;
  for (size_t i = 0; i < a.w.size(); ++i) z += (long double) a.a[i] * std::pow((long double) a.w[i], (long double) s);
  return z;
}

static void numerics() {
  const double ss[] = {-1, 0, 0.5, 1, 1.5, 2, 3, 4, 6};
  long f0 = fails;
  for (int k = 0; k < 2000; ++k) {
    Pattern a;
    int m = (int) uni(1, 10);
    for (int i = 0; i < m; ++i) a.add((double) uni(1, 1000), (double) uni(1, 5));
    for (double s : ss) {
      long double zd = Zdirect(a, s), zd1 = Zdirect(a, s - 1);
      double kk = K(a, s);
      ++checks;
      if (std::fabs(kk - (double) std::log(zd)) > 1e-12 * (1 + std::fabs((double) std::log(zd)))) FAIL("K s=%g: %.17g vs %.17Lg", s, kk, std::log(zd));
      double ll = L(a, s), lref = (double) (zd / zd1);
      if (std::fabs(ll - lref) > 1e-11 * lref) FAIL("L s=%g: %.17g vs %.17g", s, ll, lref);
      // derivatives vs finite differences
      double h = 1e-4, kp = (K(a, s + h) - K(a, s - h)) / (2 * h);
      if (std::fabs(Kprime(a, s) - kp) > 1e-6 * (1 + std::fabs(kp))) FAIL("Kprime s=%g: %.12g vs %.12g", s, Kprime(a, s), kp);
      double h2 = 1e-3, kpp = (K(a, s + h2) - 2 * K(a, s) + K(a, s - h2)) / (h2 * h2);
      if (std::fabs(Kpp(a, s) - kpp) > 1e-4 * (1 + std::fabs(kpp))) FAIL("Kpp s=%g: %.12g vs %.12g", s, Kpp(a, s), kpp);
    }
    // Jeffreys identity: Lambda'(s) = int_{s-1}^{s} K'' (Simpson)
    double s = 1.7, integ = 0;
    const int N = 2000;
    for (int i = 0; i <= N; ++i) {
      double u = s - 1 + (double) i / N, wgt = (i == 0 || i == N) ? 1 : (i % 2 ? 4 : 2);
      integ += wgt * Kpp(a, u);
    }
    integ /= 3.0 * N;
    if (std::fabs(jeffreysSlope(a, s) - integ) > 1e-8 * (1 + std::fabs(integ))) FAIL("Jeffreys: %.12g vs %.12g", jeffreysSlope(a, s), integ);
  }
  // single distinct weight: Lambda = log w exactly, Kpp = 0
  for (int k = 0; k < 200; ++k) {
    Pattern a;
    double w = (double) uni(1, 100000);
    a.add(w, (double) uni(1, 9));
    if (uni(0, 1)) a.add(w, 2);
    for (double s : ss) {
      ++checks;
      if (Lambda(a, s) != std::log(w)) FAIL("Lambda one weight s=%g", s);
      if (std::fabs(Kpp(a, s)) > 1e-14) FAIL("Kpp one weight");
    }
  }
  std::printf("numerics (K, L, K', K'', Jeffreys, single weight): failures %ld\n", fails - f0);
}

// Theorem 1 on random dominating pairs
static void theorem11(int pairs) {
  const double sge1[] = {1, 1.5, 2, 3, 4, 6};
  long viol = 0, f0 = fails, below[2] = {0, 0};
  for (int k = 0; k < pairs; ++k) {
    int k2 = (int) uni(1, 8), l = (int) uni(1, k2);
    std::vector<double> f2(k2);
    std::vector<int> blk(k2);
    for (int i = 0; i < k2; ++i) { f2[i] = (double) uni(1, 100); blk[i] = i < l ? i : (int) uni(0, l - 1); }   // every block non-empty
    Pattern F1, F2;
    std::vector<double> bsum(l, 0);
    for (int i = 0; i < k2; ++i) { F2.add(f2[i], 1); bsum[blk[i]] += f2[i]; }
    for (int h = 0; h < l; ++h) F1.add(bsum[h] + (double) uni(0, uni(0, 1) ? 0 : 20), 1);   // w_{i_h} >= block sum
    int extra = (int) uni(0, 3);
    for (int e = 0; e < extra; ++e) F1.add((double) uni(1, 100), 1);
    for (double s : sge1) {
      ++checks;
      if (K(F1, s) < K(F2, s) - 1e-12) { ++viol; if (viol <= 5) FAIL("Theorem 1 violated at s=%g", s); }
    }
    if (K(F1, 0.5) < K(F2, 0.5) - 1e-12) ++below[0];
    if (K(F1, 0.0) < K(F2, 0.0) - 1e-12) ++below[1];
  }
  std::printf("Theorem 1.1: %d dominating pairs, violations at s >= 1 (grid): %ld; Z_F1 < Z_F2 at s = 0.5: %ld pairs, at s = 0: %ld pairs; failures %ld\n",
              pairs, viol, below[0], below[1], fails - f0);
  if (below[0] == 0) FAIL("expected counterexamples at s = 0.5");
}

// Z_a(s) <= w_j^s + (c - w_j)^s for s >= 1; equality iff
// a = {j, c - w_j} or a = {c} for s > 1; at s = 1 equality iff the bin is full
static void corollary13(int count) {
  const double sgt1[] = {1.5, 2, 3, 4, 6};
  long f0 = fails, eqcases = 0, full = 0;
  for (int k = 0; k < count; ++k) {
    long c = uni(10, 1000);
    Pattern a;
    long load = 0;
    int kind = (int) uni(0, 4);
    if (kind == 0) {                       // equality case {j, c - wj}
      long wj = uni((c + 1) / 2, c - 1);
      a.add((double) wj, 1); a.add((double) (c - wj), 1); load = c;
    } else if (kind == 1) {                // equality case {c}
      a.add((double) c, 1); load = c;
    } else {                               // random feasible pattern (kind 2: full)
      int m = (int) uni(2, 8);
      for (int i = 0; i < m && load < c; ++i) {
        long w = uni(1, std::max(1L, (c - load) / (kind == 2 ? 1 : 2)));
        if (load + w > c) break;
        a.add((double) w, 1); load += w;
      }
      if (kind == 2 && load < c) { a.add((double) (c - load), 1); load = c; }
      if (a.w.empty()) { a.add(1, 1); load = 1; }
    }
    bool eqcase = kind <= 1;
    // a two-item full bin, or a single item of weight c, is an equality case
    if (!eqcase && (a.w.size() == 2 || a.w.size() == 1) && load == c) eqcase = true;   // {j, c-wj} or {c}
    eqcases += eqcase;
    full += load == c;
    ++checks;
    double r1 = rigidityProfile(a, (double) c, 1.0);
    if (std::fabs(r1 - std::log((double) load / (double) c)) > 1e-12) FAIL("rho(1) != log(load/c)");
    for (double s : sgt1) {
      double r = rigidityProfile(a, (double) c, s);
      if (r > 1e-12) FAIL(" violated: rho=%g s=%g", r, s);
      if (eqcase && std::fabs(r) > 1e-12) FAIL(" equality case not tight: rho=%g s=%g", r, s);
      if (!eqcase && s == std::floor(s)) {   // strictness, exactly in integers (gaps can be below double resolution)
        __extension__ typedef __int128 i128;
        i128 zz = 0, wj = (i128) a.largest(), e = 1, rr = 1;
        for (size_t i = 0; i < a.w.size(); ++i) { i128 t = 1; for (int q = 0; q < (int) s; ++q) t *= (i128) a.w[i]; zz += t * (i128) a.a[i]; }
        for (int q = 0; q < (int) s; ++q) { e *= wj; rr *= ((i128) c - wj); }
        if (!(zz < e + rr)) FAIL("equality outside the equality cases (s=%g, %zu items, load %ld/%ld)", s, a.w.size(), load, c);
      }
    }
    double R = rigidity(a, (double) c);
    if (R > 1e-12 || (eqcase && std::fabs(R) > 1e-12)) FAIL("rigidity R_omega=%g", R);
  }
  std::printf("Corollary 1.3: %d patterns (%ld equality cases, %ld full bins), failures %ld\n", count, eqcases, full, fails - f0);
}

static void misc() {
  Pattern a, b, c2;
  a.add(5, 1); a.add(3, 2); a.add(9, 1);
  b.add(5, 2); b.add(3, 4); b.add(9, 2);   // b = 2a: same Lehmer curve
  c2.add(5, 1); c2.add(4, 2); c2.add(9, 1);
  Grid g;
  ++checks;
  if (curveDistance(curve(a, g), curve(b, g), g) > 1e-13) FAIL("curveDistance(a, 2a) != 0");
  if (!(curveDistance(curve(a, g), curve(c2, g), g) > 1e-6)) FAIL("curveDistance(a, c) = 0");
  Instance in;
  in.c = 10; in.w = {6, 4, 3}; in.d = {1, 2, 3};
  // M_2 = max sum of squares over patterns: {6,4} = 52 is maximal (6+3 = 45, 4+4 = 32, 3+3+3 = 27)
  double lb = dualBound(in, 2, 52.0);   // (36 + 2*16 + 3*9)/52 = 95/52
  if (std::fabs(lb - 95.0 / 52.0) > 1e-15) FAIL("dualBound");
  if (std::fabs(envelopeLogE(7, 10, 2) - std::log(58.0)) > 1e-14 || envelopeLogE(10, 10, 3) != 3 * std::log(10.0)) FAIL("envelopeLogE");
}

int main(int argc, char **argv) {
  int pairs = argc > 1 ? std::atoi(argv[1]) : 100000;
  numerics();
  theorem11(pairs);
  corollary13(20000);
  misc();
  std::printf("%ld checks, %ld failures\n", checks, fails);
  return fails ? 1 : 0;
}
