// test_colgen.cpp — and.

//  - tiny instances (n <= 8): z_LP of column generation (early stop off) equals the LP
//    over the explicit full pattern set to 1e-8, for every pricing variant, selection
//    rule, stabilization (incl. entropic, du Merle) and init;
//  - with early stop on, the reported integer bound never exceeds ceil(z_LP);
//  - determinism: two runs with --threads 1 give identical results and so do runs with 4
//    pricing threads (fixed merge order).

//  - the new default and its switches (harvest off, K-best via fknap, lp dual / primal / auto,
//    DOI pairs / pairs+triples (as specified and demand-safe), coarse Gibbs seed) against the
//    explicit LP (1e-8; gap_tol 1e-12 so that CG runs to the kernel's resolution);
//    lp_method auto = dual (1e-8); DOI primal recovery covers d at the same cost;
//  - v13 stops: the integer bound is in [ceil(z_LP - tau), ceil(z_LP)] after an early stop,
//    and z_RMP - z_LP <= gap_tol max(1, z) after an optimal stop;
// - slack budget (3) on 1 000 brute-force instances: the root bound never exceeds OPT,
//    a closed root has UB = OPT; at sigma = 0 (UB forced to z0 + 1 on perfect-packing instances)
//    the full-pattern master's z_LP equals z0 when the plain z_LP does (1e-8);
// - reduced-cost fixing (2): a column / item removed by the tests is in no solution of
//    value <= UB - 1 (brute force over all patterns, UB = OPT + 1 and OPT + 2).
// Argument: number of tiny instances (default 500).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "lbp/ColGen.h"
#include "lbp/LpBackend.h"
#include "lbp/Pricer.h"

using namespace lbp;

static long fails = 0, checks = 0;
#define FAIL(...) do { std::fprintf(stderr, "FAIL " __VA_ARGS__); std::fputc('\n', stderr); ++fails; } while (0)

static std::mt19937_64 rng(1111);
static int64_t uni(int64_t lo, int64_t hi) { return lo + (int64_t) (rng() % (uint64_t) (hi - lo + 1)); }

static Instance tiny(int nmax = 8, int64_t dmax = 4) {
  Instance in;
  in.c = uni(10, 60);
  int n = (int) uni(1, nmax);
  std::set<int64_t> used;
  for (int i = 0; i < n; ++i) {
    int64_t w = uni(1, in.c);
    if (!used.insert(w).second) continue;
    in.w.push_back(w);
    in.d.push_back(uni(1, dmax));
  }
  aggregate(in);
  in.name = "tiny";
  return in;
}

// a perfect packing: nb bins of load exactly c cut into 2..4 parts (z0 = nb when M1 = c)
static Instance perfect() {
  Instance in;
  in.c = uni(12, 40);
  const int nb = (int) uni(2, 5);
  std::map<int64_t, int64_t> cnt;
  for (int b = 0; b < nb; ++b) {
    int parts = (int) uni(2, 3);
    int64_t left = in.c;
    for (int p = 0; p < parts - 1 && left > 1; ++p) {
      int64_t w = uni(1, left - 1);
      cnt[w]++;
      left -= w;
    }
    cnt[left]++;
  }
  for (auto it = cnt.rbegin(); it != cnt.rend(); ++it) { in.w.push_back(it->first); in.d.push_back(it->second); }
  aggregate(in);
  in.name = "perfect";
  return in;
}

static void patterns(const Instance &in, const std::vector<int64_t> &cap, std::vector<std::vector<int>> &out) {
  std::vector<int> a(in.n(), 0);
  std::function<void(size_t, int64_t)> rec = [&](size_t j, int64_t left) {
    if (j == in.n()) {
      bool nz = false;
      for (int v : a) nz |= v != 0;
      if (nz) out.push_back(a);
      return;
    }
    for (int64_t t = 0; t <= cap[j] && t * in.w[j] <= left; ++t) { a[j] = (int) t; rec(j + 1, left - t * in.w[j]); }
    a[j] = 0;
  };
  rec(0, in.c);
}

// LP over all patterns with a <= cap (cap = d: the master; cap = c / w: patterns without the demand bound)
static double explicitLp(const Instance &in, bool demandBound = true) {
  auto B = lp::makeBackend("highs");
  for (size_t i = 0; i < in.n(); ++i) B->addRow({}, 'G', (double) in.d[i]);
  std::vector<std::vector<int>> P;
  std::vector<int64_t> cap = in.d;
  if (!demandBound)
    for (size_t i = 0; i < in.n(); ++i) cap[i] = in.c / in.w[i];
  patterns(in, cap, P);
  for (const auto &a : P) {
    lp::SparseCol c;
    for (size_t i = 0; i < in.n(); ++i) if (a[i]) { c.idx.push_back((int) i); c.val.push_back(a[i]); }
    B->addColumn(c, 1.0, 1e30);
  }
  B->solve(false);
  return B->objective();
}

// brute-force bin-packing optimum for every residual demand vector (DP over demand vectors)
struct Brute {
  const Instance &in;
  std::vector<std::vector<int>> P;
  std::map<std::vector<int64_t>, int> memo;
  explicit Brute(const Instance &i) : in(i) { patterns(in, in.d, P); }
  int opt(const std::vector<int64_t> &d) {
    bool zero = true;
    for (auto v : d) zero &= v <= 0;
    if (zero) return 0;
    auto it = memo.find(d);
    if (it != memo.end()) return it->second;
    int best = 1 << 30;
    // the pattern covers the first type with remaining demand (w.l.o.g.)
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
  // min value of a solution using pattern a at least once
  int withPattern(const std::vector<int> &a) {
    std::vector<int64_t> r = in.d;
    for (size_t i = 0; i < r.size(); ++i) r[i] = std::max<int64_t>(0, r[i] - a[i]);
    return 1 + opt(r);
  }
};

static cg::CgResult runArm(const Instance &in, const cg::InitData &D, const std::string &arm, std::vector<std::string> sets = {},
                           const std::string &lpName = "") {
  cg::CgOptions o;
  if (!cg::CgOptions::arm(arm, o)) { FAIL("unknown arm %s", arm.c_str()); return {}; }
  for (const auto &kv : sets) {
    size_t eq = kv.find('=');
    if (!o.set(kv.substr(0, eq), kv.substr(eq + 1))) FAIL("bad set %s", kv.c_str());
  }
  if (!lpName.empty()) o.lp = lpName;
  o.time_limit = 60;
  cg::ColumnPool pool(in);
  return cg::runColGen(in, D, o, pool);
}

static bool lpDone(const cg::CgResult &R) { return R.status == "optimal" || R.status == "certified" || R.status == "resolution"; }

int main(int argc, char **argv) {
  setenv("LBP_KERNEL_CHECK", "all", 1);
  const int count = argc > 1 ? std::atoi(argv[1]) : 500;
  // arms on the configuration
  const char *arms11[] = {"early-off", "init-ffd", "init-ss1", "init-ss2", "init-gibbs", "stab-none", "stab-wc", "stab-entropic",
                          "stab-merle", "sel-all", "sel-gibbs", "price-bouknap", "price-split", "price-coarse", "cert-on", "highs"};
  // default and switches
  struct Arm11b { const char *name; std::vector<std::string> sets; };
  const std::vector<Arm11b> arms11b = {{"default", {}}, {"harvest-off", {}}, {"kbest5", {}}, {"kbest20", {}}, {"lp-dual", {}},
                                       {"lp-primal", {}}, {"doi-pairs", {"doi_safe=off"}}, {"doi-triples", {"doi_safe=off"}},
                                       {"doi-pairs", {}}, {"doi-triples", {}}, {"default", {"doi=none"}}, {"init-gibbs-coarse", {"coarse_c=7"}},
                                       {"init-gibbs-coarse", {}}, {"stab-lehmer", {}}, {"default", {"rcfix=remove"}},
                                       {"highs", {}}};
  long runs = 0, early = 0, doiOverd = 0, doiRuns = 0, doiExch = 0, harvested = 0, rcMarked = 0;
  long doiSpecRuns = 0, doiSpecLow = 0, doiSpecOverd = 0, doiSafeRuns = 0;
  double doiSpecMaxDev = 0;
  long autoDual = 0, autoPrimalSolves = 0;
  for (int k = 0; k < count; ++k) {
    Instance in = tiny();
    const double zlp = explicitLp(in);
    cg::InitData D0 = cg::computeInit(in, 0, 1);
    // the LP comparisons run without the incumbent (no pruning at L2 = UB, which is the usual
    // outcome on tiny instances); U = total demand in the Lagrangian bounds
    cg::InitData D = D0;
    D.ub = -1;
    for (const char *arm : arms11) {
      cg::CgOptions o;
      cg::CgOptions::arm(std::string("task11-") + arm, o);
      o.early_stop = false;
      o.time_limit = 60;
      if (std::string(arm) == "early-off" && k % 2) o.lp = "highs";
      cg::ColumnPool pool(in);
      cg::CgResult R = cg::runColGen(in, D, o, pool);
      ++checks; ++runs;
      if (R.status == "pruned") {   // allowed: the bound met the portfolio UB; then ceil(z_LP) >= UB
        if (std::ceil(zlp - 1e-9) < (double) D.ub) FAIL("%s: pruned with ceil(z_LP) %.9g < UB %lld", arm, zlp, (long long) D.ub);
        continue;
      }
      if (!lpDone(R)) { FAIL("instance %d arm task11-%s: status %s", k, arm, R.status.c_str()); continue; }
      if (std::fabs(R.z_rmp - zlp) > 1e-8 * std::max(1.0, zlp)) FAIL("instance %d arm task11-%s (%s): z %.12g explicit LP %.12g", k, arm, o.lp.c_str(), R.z_rmp, zlp);
      if (R.farley > zlp + 1e-7) FAIL("instance %d arm task11-%s: bound %.12g > z_LP %.12g", k, arm, R.farley, zlp);
      if (R.slack > 1e-9) FAIL("instance %d arm task11-%s: slack %.3g in the final solution", k, arm, R.slack);
    }
    // arms, CG to the kernel's resolution
    double zAuto = -1, zDual = -1;
    const double zcap = explicitLp(in, false);   // LP over patterns bounded by capacity only (<= z_LP)
    for (const auto &A : arms11b) {
      std::vector<std::string> sets = A.sets;
      sets.push_back("early_stop=off");
      sets.push_back("gap_tol=1e-12");
      cg::CgResult R = runArm(in, D, A.name, sets);
      ++checks; ++runs;
      std::string tag = std::string(A.name) + (A.sets.empty() ? "" : "[" + A.sets[0] + "]");
      if (R.status == "pruned") {
        if (std::ceil(zlp - 1e-9) < (double) D.ub) FAIL("%s: pruned with ceil(z_LP) %.9g < UB %lld", tag.c_str(), zlp, (long long) D.ub);
        continue;
      }
      if (!lpDone(R)) { FAIL("instance %d arm %s: status %s", k, tag.c_str(), R.status.c_str()); continue; }
      // DOI as specified (exchanges into any type):.1's proof needs a - e_i + 1_S <= d,
      // which the master's patterns (a <= d) do not guarantee. Measured, not asserted: the RMP
      // value lies in [z_LP over capacity-bounded patterns, z_LP].
      const bool doiSpec = !A.sets.empty() && A.sets[0] == "doi_safe=off";
      if (doiSpec) {
        ++doiSpecRuns;
        doiSpecOverd += R.doi_overd;
        if (R.z_rmp < zlp - 1e-8 * std::max(1.0, zlp)) { ++doiSpecLow; doiSpecMaxDev = std::max(doiSpecMaxDev, zlp - R.z_rmp); }
        if (R.z_rmp < zcap - 1e-8 * std::max(1.0, zcap) || R.z_rmp > zlp + 1e-8 * std::max(1.0, zlp))
          FAIL("instance %d arm %s: z %.12g outside [z_cap %.12g, z_LP %.12g]", k, tag.c_str(), R.z_rmp, zcap, zlp);
        if (R.farley > zlp + 1e-7) FAIL("instance %d arm %s: bound %.12g > z_LP %.12g", k, tag.c_str(), R.farley, zlp);
        if (R.doi_cols > 0 && R.doi_recovered != 1) FAIL("instance %d arm %s: DOI recovery failed", k, tag.c_str());
        continue;
      }
      if (std::string(A.name).rfind("doi-", 0) == 0) ++doiSafeRuns;
      if (std::fabs(R.z_rmp - zlp) > 1e-8 * std::max(1.0, zlp)) FAIL("instance %d arm %s: z %.12g explicit LP %.12g", k, tag.c_str(), R.z_rmp, zlp);
      if (R.farley > zlp + 1e-7) FAIL("instance %d arm %s: bound %.12g > z_LP %.12g", k, tag.c_str(), R.farley, zlp);
      if (R.slack > 1e-9) FAIL("instance %d arm %s: slack %.3g in the final solution", k, tag.c_str(), R.slack);
      if (R.lb > (int64_t) std::ceil(zlp - 1e-9)) FAIL("instance %d arm %s: lb %lld > ceil(z_LP)", k, tag.c_str(), (long long) R.lb);
      if (R.coarse_infeasible) FAIL("instance %d arm %s: %ld infeasible coarse seed columns", k, tag.c_str(), R.coarse_infeasible);
      if (std::isfinite(R.z_coarse_lb) && R.z_coarse_lb > zlp + 1e-7) {
        FAIL("instance %d arm %s: z_coarse_lb %.9g > z_LP %.9g (g %lld)", k, tag.c_str(), R.z_coarse_lb, zlp, (long long) R.coarse_g);
        std::fprintf(stderr, "  c=%lld:", (long long) in.c);
        for (size_t i = 0; i < in.n(); ++i) std::fprintf(stderr, " %lldx%lld", (long long) in.w[i], (long long) in.d[i]);
        std::fprintf(stderr, "\n");
      }
      if (R.doi_cols > 0) {
        ++doiRuns;
        doiExch += R.doi_used > 1e-9;
        doiOverd += R.doi_overd;
        if (R.doi_recovered != 1) FAIL("instance %d arm %s: DOI recovery failed", k, tag.c_str());
        if (R.doi_overd) FAIL("instance %d arm %s: demand-safe DOI recovered %ld patterns with a > d", k, tag.c_str(), R.doi_overd);
        // the recovered solution covers d at value z_RMP
        double cost = 0;
        for (const auto &l : R.lambda) cost += l.second;
        if (std::fabs(cost - R.z_rmp) > 1e-7 * std::max(1.0, R.z_rmp)) FAIL("instance %d arm %s: recovered cost %.9g vs z %.9g", k, tag.c_str(), cost, R.z_rmp);
      }
      harvested += R.harvest_added;
      rcMarked += R.rcfix_marked;
      if (std::string(A.name) == "default" && A.sets.empty()) { zAuto = R.z_rmp; autoPrimalSolves += R.lp_primal; }
      if (std::string(A.name) == "lp-dual") zDual = R.z_rmp;
    }
    if (zAuto >= 0 && zDual >= 0) {
      ++checks; ++autoDual;
      if (std::fabs(zAuto - zDual) > 1e-8 * std::max(1.0, zDual)) FAIL("instance %d: lp auto z %.12g vs dual %.12g", k, zAuto, zDual);
    }
    // v13 stops of the default (early stop on, gap_tol 1e-6), with and without the incumbent
    for (const cg::InitData *Dp : {&D, &D0}) {
      const cg::InitData &D = *Dp;
      cg::CgResult R = runArm(in, D, "default");
      ++checks;
      if (R.status == "early") ++early;
      const double tau = cg::CgOptions().early_tau;
      const int64_t up = (int64_t) std::ceil(zlp - 1e-9), lo = (int64_t) std::ceil(zlp - tau - 1e-9);
      if (R.lb > up) FAIL("instance %d default: lb %lld > ceil(z_LP %.9g)", k, (long long) R.lb, zlp);
      if ((R.status == "early" || R.status == "optimal") && R.lb < lo && R.lb < D.ub)
        FAIL("instance %d default (%s): lb %lld < ceil(z_LP - tau) %lld", k, R.status.c_str(), (long long) R.lb, (long long) lo);
      if (R.status == "optimal" && R.z_rmp - zlp > 1e-6 * std::max(1.0, R.z_rmp) + 1e-9)
        FAIL("instance %d default: optimal with z_RMP %.12g > z_LP %.12g + gap_tol", k, R.z_rmp, zlp);
      // configuration (early stop on): bound valid
      cg::CgResult T = runArm(in, D, "task11-default");
      ++checks;
      if ((double) T.lb > std::ceil(zlp - 1e-9)) FAIL("task11 early stop: lb %lld > ceil(z_LP) %.9g", (long long) T.lb, zlp);
    }
    // determinism (1 thread twice, 4 threads), and defaults
    if (k % 10 == 0) {
      for (const char *arm : {"task11-default", "default"}) {
        std::vector<std::string> sig;
        for (int t : {1, 1, 4}) {
          cg::CgOptions o;
          cg::CgOptions::arm(arm, o);
          o.early_stop = false;
          o.threads = t;
          o.deterministic = true;
          cg::ColumnPool pool(in);
          cg::CgResult R = cg::runColGen(in, D, o, pool);
          char b[256];
          std::snprintf(b, sizeof b, "%ld %ld %zu %.17g %ld", R.iters, R.cols_added, R.cols_pool, R.z_rmp, R.exact_calls);
          sig.push_back(b);
        }
        ++checks;
        if (sig[0] != sig[1] || sig[0] != sig[2]) FAIL("determinism %s: %s | %s | %s", arm, sig[0].c_str(), sig[1].c_str(), sig[2].c_str());
      }
    }
  }
  std::printf("tiny instances: %d, %ld CG runs vs the explicit LP, early stops %ld; "
              "lp auto = dual on %ld (auto: %ld primal re-solves); DOI runs %ld (exchanges used in %ld, recovered patterns with a > d: %ld); "
              "harvested columns %ld; rc-fixed pool columns %ld\n",
              count, runs, std::size(arms11), arms11b.size(), early, autoDual, autoPrimalSolves, doiRuns, doiExch, doiOverd, harvested, rcMarked);
  std::printf("DOI as specified (pairs, pairs+triples): %ld runs, z_RMP < z_LP on %ld (max deficit %.4g), recovered patterns with a > d: %ld; "
              "demand-safe DOI: %ld runs, all z_RMP = z_LP (1e-8)\n", doiSpecRuns, doiSpecLow, doiSpecMaxDev, doiSpecOverd, doiSafeRuns);

  // ---------------------------------------------------------------- slack budget, rc fixing (brute force)
  const int nb = count >= 500 ? 1000 : 2 * count;
  long budgetClosed = 0, budgetModes[4] = {0, 0, 0, 0}, sigma0 = 0, sigma0eq = 0, rcCols = 0, rcItems = 0;
  for (int k = 0; k < nb; ++k) {
    const bool perf = k % 4 == 3;
    Instance in = perf ? perfect() : tiny(5, 3);
    Brute BF(in);
    const int OPT = BF.opt(in.d);
    cg::InitData D = cg::computeInit(in, 0, 1);
    // budget on / off with the portfolio UB
    for (int on : {0, 1}) {
      cg::CgResult R = runArm(in, D, "default", {std::string("slack_budget=") + (on ? "on" : "off")});
      ++checks;
      if (R.lb > OPT) FAIL("budget %d instance %d: lb %lld > OPT %d (UB %lld, sigma %lld, status %s)", on, k, (long long) R.lb, OPT,
                           (long long) D.ub, R.sigma, R.status.c_str());
      if (D.ub > 0 && R.lb >= D.ub && D.ub != OPT) FAIL("budget %d instance %d: closed with UB %lld != OPT %d", on, k, (long long) D.ub, OPT);
      if (on) { budgetModes[R.budget_mode]++; budgetClosed += D.ub > 0 && R.lb >= D.ub; }
    }
    // forced incumbents UB = OPT + 1 (an improving solution exists: the bound must stay <= OPT)
    {
      cg::InitData D2 = D;
      D2.ub = OPT + 1;
      cg::CgResult R = runArm(in, D2, "default", {"slack_budget=on"});
      ++checks;
      if (R.lb > OPT) FAIL("budget UB=OPT+1 instance %d: lb %lld > OPT %d (sigma %lld)", k, (long long) R.lb, OPT, R.sigma);
    }
    // sigma = 0: UB = z0 + 1 when z0 = W / M1 is an integer
    {
      const int64_t M1 = cg::maxPatternLoad(in), W = in.totalWeight();
      if (M1 > 0 && W % M1 == 0) {
        cg::InitData D2 = D;
        D2.ub = W / M1 + 1;
        const double z0 = (double) (W / M1);
        const double zl = explicitLp(in);
        cg::CgResult R = runArm(in, D2, "default", {"slack_budget=on", "early_stop=off", "gap_tol=1e-12"});
        ++checks; ++sigma0;
        if (std::max(D2.l1, D2.l2) >= D2.ub) {   // pruned before any CG iteration
          if (R.status != "pruned" || R.iters != 0) FAIL("sigma0 instance %d: max(L1, L2) >= UB but status %s, %ld iterations", k, R.status.c_str(), R.iters);
          continue;
        }
        if (R.budget_mode != 2) FAIL("sigma0 instance %d: budget mode %d", k, R.budget_mode);
        if (std::fabs(zl - z0) <= 1e-8 * std::max(1.0, z0)) {
          ++sigma0eq;
          if (!(lpDone(R) && std::fabs(R.z_rmp - z0) <= 1e-8 * std::max(1.0, z0)))
            FAIL("sigma0 instance %d: full-pattern z %.12g (%s) vs z0 %.12g = z_LP", k, R.z_rmp, R.status.c_str(), z0);
        }
        if (R.lb > OPT) FAIL("sigma0 instance %d: lb %lld > OPT %d", k, (long long) R.lb, OPT);
      }
    }
    // reduced-cost fixing against brute force: duals of the plain root LP, UB = OPT + 1, OPT + 2
    {
      cg::InitData D2 = D;
      D2.ub = -1;
      cg::CgResult R = runArm(in, D2, "default", {"early_stop=off", "gap_tol=1e-12"});
      if (!lpDone(R) || R.duals.empty() || !(R.nu_bar > -1)) continue;
      std::vector<double> piF(in.n());
      for (size_t i = 0; i < in.n(); ++i) piF[i] = R.duals[i] / (1 + R.nu_bar);
      double LB = 0;
      for (size_t i = 0; i < in.n(); ++i) LB += (double) in.d[i] * piF[i];
      for (int64_t UB : {(int64_t) OPT + 1, (int64_t) OPT + 2}) {
        for (const auto &a : BF.P) {
          std::vector<int32_t> a32(a.begin(), a.end());
          ++checks;
          if (cg::rcFixColumn(piF, LB, UB, a32)) {
            ++rcCols;
            if (BF.withPattern(a) <= UB - 1) FAIL("rcfix column instance %d: removed a pattern of a solution of value %d <= UB-1 = %lld", k, BF.withPattern(a), (long long) (UB - 1));
          }
        }
        for (size_t i = 0; i < in.n(); ++i)
          for (int64_t kk = 1; kk <= in.d[i]; ++kk) {
            ++checks;
            if (!cg::rcFixItem(in, piF, LB, UB, i, kk)) continue;
            ++rcItems;
            for (const auto &a : BF.P)
              if (a[i] >= kk && BF.withPattern(a) <= UB - 1)
                FAIL("rcfix item instance %d: a_%zu <= %lld removed a solution of value %d", k, i, (long long) (kk - 1), BF.withPattern(a));
          }
      }
    }
  }
  std::printf("brute force: %d instances; slack budget modes off/window/full/UB-optimal %ld/%ld/%ld/%ld, closed roots %ld; "
              "sigma = 0 forced %ld (z_LP = z0 on %ld); rc-fixed columns %ld, items %ld\n",
              nb, budgetModes[0], budgetModes[1], budgetModes[2], budgetModes[3], budgetClosed, sigma0, sigma0eq, rcCols, rcItems);
  std::printf("%ld checks, %ld failures\n", checks, fails);
  return fails ? 1 : 0;
}
