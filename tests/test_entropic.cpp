// test_entropic.cpp — driver tests.
//  3. nuBar_s >= nu (exact pricing by bouknap on 2^30-scaled duals, x* evaluated in
//     double), F(s)/s non-increasing in s, nuBar_s - nu <= log|A|/s (+ scaling slack),
//     on 200 BPP instances at column-generation duals (a minimal CG: HiGHS RMP +
//     bouknap pricing; duals of the first, a middle and the last iteration);
//  4. theta_s <= theta <= z_LP, Farley/Lagrangian <= z_LP, mean/Lehmer lower bounds
//     <= nu at random pi >= 0 on tiny instances (z_LP from the explicit LP);
//  5. entropic ascent reaches z_LP - 1e-3 on 100 tiny instances within 3000
// iterations (iterations recorded);.7 at a converged maximizer
// (coverage residual, complementary slackness, gap = U H(P~)/s);.8 over
//     200 trials (RMP over the sampled seed <= the stated bound in >= 99 %).
// Optional argument: number of BPP instances for test 3 (default 200).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "lbp/Entropic.h"
#include "lbp/Heuristics.h"
#include "lbp/Kernels.h"
#include "lbp/LpBackend.h"
#include "lbp/Readers.h"

using namespace lbp;

static long fails = 0, checks = 0;
#define FAIL(...) do { std::fprintf(stderr, "FAIL " __VA_ARGS__); std::fputc('\n', stderr); ++fails; } while (0)

using Pat = std::vector<int32_t>;

static std::vector<Pat> allPatterns(const Instance &in) {
  std::vector<Pat> out;
  Pat a(in.n(), 0);
  std::function<void(size_t, int64_t)> rec = [&](size_t j, int64_t left) {
    if (j == in.n()) {
      for (int32_t v : a) if (v) { out.push_back(a); break; }
      return;
    }
    for (int64_t t = 0; t <= in.d[j] && t * in.w[j] <= left; ++t) { a[j] = (int32_t) t; rec(j + 1, left - t * in.w[j]); }
    a[j] = 0;
  };
  rec(0, in.c);
  return out;
}

// LP over the given columns: min sum lambda, A lambda >= d; returns +inf if infeasible
static double lpValue(const Instance &in, const std::vector<Pat> &cols, std::vector<double> *duals = nullptr) {
  auto B = lp::makeBackend("highs");
  for (size_t i = 0; i < in.n(); ++i) B->addRow({}, 'G', (double) in.d[i]);
  for (const Pat &a : cols) {
    lp::SparseCol c;
    for (size_t i = 0; i < in.n(); ++i) if (a[i]) { c.idx.push_back((int) i); c.val.push_back(a[i]); }
    B->addColumn(c, 1.0, 1e30);
  }
  if (B->solve(false) != lp::Status::Optimal) return INFINITY;
  if (duals) *duals = B->duals();
  return B->objective();
}

static double vmax(const std::vector<Pat> &P, const std::vector<double> &pi) {
  double m = -INFINITY;
  for (const Pat &a : P) { double v = 0; for (size_t i = 0; i < a.size(); ++i) v += a[i] * pi[i]; m = std::max(m, v); }
  return m;
}

static std::mt19937_64 rng(808);
static int64_t uni(int64_t lo, int64_t hi) { return lo + (int64_t) (rng() % (uint64_t) (hi - lo + 1)); }

static Instance tiny(int nmax, int64_t cmax, int dmax) {
  Instance in;
  in.c = uni(8, cmax);
  int n = (int) uni(1, nmax);
  std::set<int64_t> used;
  for (int i = 0; i < n; ++i) {
    int64_t w = uni(1, in.c);
    if (used.count(w)) continue;
    used.insert(w);
    in.w.push_back(w);
    in.d.push_back(uni(1, dmax));
  }
  return in;
}

// ------------------------------------------------------------------ test 4
static void boundsTiny(int count) {
  long f0 = fails;
  for (int k = 0; k < count; ++k) {
    Instance in = tiny(5, 30, 3);
    std::vector<Pat> P = allPatterns(in);
    double zlp = lpValue(in, P), U = (double) heur::ffd(in).nbins();
    cg::Ensemble E(in);
    for (int r = 0; r < 5; ++r) {
      std::vector<double> pi(in.n());
      for (double &v : pi) v = (double) uni(0, 1200) / 1000.0;
      double nu = vmax(P, pi) - 1, dpi = 0;
      for (size_t i = 0; i < in.n(); ++i) dpi += in.d[i] * pi[i];
      double theta = dpi - U * std::max(0.0, nu);
      for (double s : {0.5, 2.0, 10.0, 50.0, 400.0}) {
        cg::EntropicBounds b = cg::entropicBound(E, pi, s, U, true);
        ++checks;
        if (b.thetaS > theta + 1e-12) FAIL("theta_s %.12g > theta %.12g", b.thetaS, theta);
        if (theta > zlp + 1e-9) FAIL("theta %.12g > z_LP %.12g", theta, zlp);
        if (b.best > zlp + 1e-9) FAIL("bound %.12g > z_LP %.12g (s=%g)", b.best, zlp, s);
        if (b.nuBar < nu - 1e-12) FAIL("nuBar %.12g < nu %.12g", b.nuBar, nu);
        if (b.meanLower > nu + 1e-9) FAIL("E[v]-1 %.12g > nu %.12g", b.meanLower, nu);
        if (s > 1 && b.lehmerLower > nu + 1e-9) FAIL("Lehmer lower %.12g > nu %.12g", b.lehmerLower, nu);
        if (b.nuBar - nu > E.logCount() / s + 1e-9) FAIL("nuBar - nu > log|A|/s");
      }
    }
  }
  std::printf("test 4 (theta_s <= theta <= z_LP and the nu bounds): %d tiny instances x 5 duals x 5 orders, failures %ld\n", count, fails - f0);
}

// ------------------------------------------------------------------ test 5
static void ascentTiny(int count) {
  long f0 = fails;
  std::vector<int> itersToReach;
  int reached = 0;
  for (int k = 0; k < count; ++k) {
    Instance in = tiny(5, 30, 3);
    std::vector<Pat> P = allPatterns(in);
    double zlp = lpValue(in, P), U = (double) heur::ffd(in).nbins();
    cg::Ensemble E(in);
    std::vector<double> pi0(in.n());
    for (size_t i = 0; i < in.n(); ++i) pi0[i] = (double) in.w[i] / (double) in.c;   // Lehmer start w/c
    cg::AscentOptions o;
    o.iters = 3000;
    o.eval_s = 1e7;
    cg::AscentResult R = cg::entropicAscent(E, pi0, U, o);
    ++checks;
    if (R.bound > zlp + 1e-9) FAIL("ascent bound %.12g > z_LP %.12g", R.bound, zlp);
    int at = -1;
    for (const auto &t : R.trace) if (t.bound >= zlp - 1e-3) { at = t.it + 1; break; }
    if (R.bound >= zlp - 1e-3) { ++reached; itersToReach.push_back(at < 0 ? 0 : at); }
    else FAIL("ascent did not reach z_LP - 1e-3: bound %.9g z_LP %.9g (s %g, %d it)", R.bound, zlp, R.s, R.iters);
  }
  std::sort(itersToReach.begin(), itersToReach.end());
  double mean = 0;
  for (int v : itersToReach) mean += v;
  std::printf("test 5a (ascent to z_LP - 1e-3 within 3000 iterations): %d / %d reached; iterations mean %.1f median %d max %d; failures %ld\n",
              reached, count, itersToReach.empty() ? 0 : mean / itersToReach.size(),
              itersToReach.empty() ? 0 : itersToReach[itersToReach.size() / 2], itersToReach.empty() ? 0 : itersToReach.back(), fails - f0);
}

static void dualityTiny(int count, int trialsPerInstance) {
  long f0 = fails;
  int trials = 0, good = 0;
  double worstRes = 0, worstGap = 0;
  for (int k = 0; k < count; ++k) {
    Instance in = tiny(4, 20, 2);
    std::vector<Pat> P = allPatterns(in);
    double zlp = lpValue(in, P), U = std::max((double) heur::ffd(in).nbins(), zlp + 1);
    const double s = 6;
    cg::Ensemble E(in);
    std::vector<double> pi0(in.n(), 0.5);
    cg::AscentOptions o;
    o.s0 = s; o.iters = 40000; o.box = false; o.continuation = false;
    cg::AscentResult R = cg::entropicAscent(E, pi0, U, o);
    // 7 at the converged maximizer
    kern::GibbsStats st;
    E.forward(R.last, s, st);
    std::vector<double> Ea, Ec;
    E.marginals(&Ea, &Ec);
    double dpi = 0, res = 0;
    for (size_t i = 0; i < in.n(); ++i) {
      double m = U * Ec[i];
      dpi += in.d[i] * R.last[i];
      res = std::max(res, in.d[i] - m);                                   // coverage
      if (R.last[i] > 1e-8) res = std::max(res, std::fabs(in.d[i] - m));  // equality where pi_i > 0
    }
    double PA = std::exp(st.logPhi - s - st.logPhiCost);
    double theta_s = dpi - U * st.logPhiCost / s;
    double Ht = st.logPhiCost - s * PA * (st.meanValue - 1);   // H(P~) by the Gibbs identity on A u {0}
    double gap = U * PA - theta_s - U * Ht / s;
    worstRes = std::max(worstRes, res);
    worstGap = std::max(worstGap, std::fabs(gap));
    ++checks;
    if (res > 1e-6) FAIL(".7: residual %.3g (s=%g, %d it)", res, s, R.iters);
    if (std::fabs(gap) > 1e-6) FAIL(".7: 1·lambda - theta_s - U H/s = %.3g", gap);
    if (!(theta_s <= zlp + 1e-9 && zlp <= U * PA + 1e-6)) FAIL(".7 (iii): %.9g <= %.9g <= %.9g", theta_s, zlp, U * PA);
    // 8: sampled seed; scale U so that U' E[a_i] >= d_i holds exactly (remark 3)
    double rho = 1;
    for (size_t i = 0; i < in.n(); ++i) rho = std::max(rho, in.d[i] / (U * Ec[i]));
    const double Up = rho * U, eta = 0.5, delta = 0.01;
    int64_t dmin = *std::min_element(in.d.begin(), in.d.end());
    int m = (int) std::ceil(2.0 * (double) in.nMax() * Up * std::log(2.0 * in.n() / delta) / (eta * eta * (double) dmin));
    double bound = (Up * PA + Up * std::sqrt(std::log(2 / delta) / (2.0 * m))) / (1 - eta);
    for (int t = 0; t < trialsPerInstance; ++t) {
      std::vector<std::vector<int32_t>> S = E.sample(m, 1000 + 97 * (uint64_t) k + (uint64_t) t);
      std::mt19937_64 g(5 + 31 * (uint64_t) t + (uint64_t) k);
      std::set<Pat> cols;
      for (int j = 0; j < m; ++j)
        if ((double) (g() >> 11) * 0x1.0p-53 < PA) cols.insert(S[(size_t) j]);   // P~ = P(A) P_s + (1 - P(A)) delta_0
      double v = lpValue(in, std::vector<Pat>(cols.begin(), cols.end()));
      ++trials;
      if (v <= bound + 1e-9) ++good;
    }
  }
  ++checks;
  if (good < 0.99 * trials) FAIL(".8: %d / %d trials within the bound", good, trials);
  std::printf("test 5b (7 at converged maximizers, %d instances): max residual %.2e, max |gap - U H/s| %.2e; "
              "test 5c (8): %d / %d trials within the bound; failures %ld\n",
              count, worstRes, worstGap, good, trials, fails - f0);
}

// ------------------------------------------------------------------ test 3
static std::vector<std::string> bppSample(int count) {
  // stratified over the folders, instances with c <= 10^4 (GI excluded), deterministic
  std::map<std::string, std::vector<std::string>> by;
  std::string root = std::string(LBP_BENCH_DIR) + "/BPP_Benchmarks";
  for (auto &e : std::filesystem::recursive_directory_iterator(root)) {
    if (!e.is_regular_file() || e.path().extension() != ".txt") continue;
    std::string p = e.path().string();
    if (p.find("Irnich") != std::string::npos) continue;
    by[e.path().parent_path().string()].push_back(p);
  }
  std::vector<std::string> out;
  for (auto &kv : by) std::sort(kv.second.begin(), kv.second.end());
  size_t round = 0;
  while ((int) out.size() < count) {
    bool any = false;
    for (auto &kv : by) {
      size_t step = std::max<size_t>(1, kv.second.size() / 20);
      size_t idx = round * step;
      if (idx < kv.second.size() && (int) out.size() < count) {
        Instance in;
        std::string err;
        if (readCsp(kv.second[idx], in, &err) && in.c <= 10000) out.push_back(kv.second[idx]);
        any = true;
      }
    }
    if (!any) break;
    ++round;
  }
  return out;
}

static void cgDuals(int count) {
  long f0 = fails;
  int ninst = 0, npts = 0;
  for (const std::string &file : bppSample(count)) {
    Instance in;
    std::string err;
    readCsp(file, in, &err);
    const int n = (int) in.n();
    // minimal CG: RMP (HiGHS) over FFD bins + singletons, bouknap pricing on 2^30-scaled duals
    auto B = lp::makeBackend("highs");
    for (int i = 0; i < n; ++i) B->addRow({}, 'G', (double) in.d[i]);
    auto addCol = [&](const std::vector<int64_t> &a) {
      lp::SparseCol c;
      for (int i = 0; i < n; ++i) if (a[i]) { c.idx.push_back(i); c.val.push_back((double) a[i]); }
      B->addColumn(c, 1.0, 1e30);
    };
    for (const auto &b : heur::ffd(in).bins) addCol(std::vector<int64_t>(b.begin(), b.end()));
    std::vector<std::vector<double>> pis;
    for (int it = 0; it < 40; ++it) {
      if (B->solve(true) != lp::Status::Optimal) { FAIL("%s: RMP", file.c_str()); break; }
      std::vector<double> pi = B->duals();
      for (double &v : pi) v = std::max(0.0, v);
      pis.push_back(pi);
      std::vector<int64_t> p(n);
      for (int i = 0; i < n; ++i) p[i] = (int64_t) std::floor(std::ldexp(pi[i], 30));
      kern::BouknapOut o;
      kern::bouknapSolveLarge(n, in.c, p.data(), in.w.data(), in.d.data(), 0, 0, false, 0, kern::Limits(), o);
      double v = 0;
      for (int i = 0; i < n; ++i) v += o.x[i] * pi[i];
      if (v <= 1 + 1e-9) break;
      addCol(o.x);
    }
    std::vector<std::vector<double>> pick = {pis.front(), pis[pis.size() / 2], pis.back()};
    cg::Ensemble E(in);
    const double logN = E.logCount(), slack = (double) in.nMax() / std::ldexp(1.0, 30);
    for (const auto &pi : pick) {
      std::vector<int64_t> p(n);
      for (int i = 0; i < n; ++i) p[i] = (int64_t) std::floor(std::ldexp(pi[i], 30));
      kern::BouknapOut o;
      kern::bouknapSolveLarge(n, in.c, p.data(), in.w.data(), in.d.data(), 0, 0, false, 0, kern::Limits(), o);
      double vstar = 0;   // a pattern's exact value: nu >= vstar - 1
      for (int i = 0; i < n; ++i) vstar += o.x[i] * pi[i];
      double prev = INFINITY;
      ++npts;
      for (double s : {1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0}) {
        cg::EntropicBounds b = cg::entropicBound(E, pi, s, 1e9);
        ++checks;
        if (b.nuBar < vstar - 1 - 1e-12) FAIL("%s s=%g: nuBar %.12g < nu >= %.12g", file.c_str(), s, b.nuBar, vstar - 1);
        if (b.nuBar - (vstar - 1) > logN / s + slack + 1e-9) FAIL("%s s=%g: nuBar - nu %.3g > log|A|/s %.3g", file.c_str(), s, b.nuBar - (vstar - 1), logN / s);
        if (b.nuBar + 1 > prev + 1e-9) FAIL("%s: F(s)/s increased at s=%g", file.c_str(), s);
        prev = b.nuBar + 1;
      }
    }
    ++ninst;
  }
  std::printf("test 3 (nuBar >= nu, F(s)/s non-increasing, gap <= log|A|/s at CG duals): %d BPP instances, %d dual points, 7 orders; failures %ld\n",
              ninst, npts, fails - f0);
}

int main(int argc, char **argv) {
  setenv("LBP_KERNEL_CHECK", "all", 1);
  int nbpp = argc > 1 ? std::atoi(argv[1]) : 200;
  boundsTiny(200);
  ascentTiny(100);
  dualityTiny(20, 10);
  cgDuals(nbpp);
  std::printf("%ld checks, %ld failures\n", checks, fails);
  return fails ? 1 : 0;
}
