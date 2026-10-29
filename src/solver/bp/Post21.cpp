// Post21.cpp — see Post21.h (ensemble pass, theorem pass).
#include "lbp/Post21.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>

#include "lbp/ColGen.h"
#include "lbp/Entropic.h"
#include "lbp/Fixing.h"
#include "lbp/Gibbs.h"
#include "lbp/GraphFinish.h"
#include "lbp/LpBackend.h"
#include "lbp/Pricer.h"

namespace lbp::bp {
namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
std::string g10(double v) {
  if (!std::isfinite(v)) return "";
  char b[48];
  std::snprintf(b, sizeof b, "%.10g", v);
  return b;
}

// one theorem's tally: checked, violated, worst (largest |residual| or, with minimize, smallest margin)
struct Tally {
  long chk = 0, viol = 0;
  double worst = std::numeric_limits<double>::quiet_NaN();
  bool minimize = false;
  void add(bool violated, double v) {
    ++chk;
    if (violated) ++viol;
    if (!std::isfinite(v)) return;
    const double x = minimize ? v : std::fabs(v);
    if (!std::isfinite(worst)) worst = x;
    else worst = minimize ? std::min(worst, x) : std::max(worst, x);
  }
};
void putTally(BpResult &R, const std::string &k, const Tally &t) {
  // merge with an engine tally of the same key (none for the ensemble keys)
  R.x21["th_" + k + "_chk"] = std::to_string(t.chk);
  R.x21["th_" + k + "_viol"] = std::to_string(t.viol);
  R.x21["th_" + k + "_worst"] = t.chk ? g10(t.worst) : "";
}

}  // namespace

void ensemblePass(const Instance &in, BpResult &R, const EnsembleOptions &O) {
  const double t0 = now();
  auto left = [&] { return O.cap - (now() - t0); };
  auto &X = R.x21;
  const size_t n = in.n();
  FILE *f = O.csv.empty() ? nullptr : std::fopen(O.csv.c_str(), "w");
  if (f)
    std::fprintf(f, "instance,point,s,logN,F,nubar_s,Ev_minus1,H,Var,gibbs_res,vstar_lo,vstar_hi,sandwich_ok,logL,lehmer_ok,ent_farley,ent_lagr,"
                    "z_lp,farley_exact,effN,Nstar,pred_p,obs_p,samples,t_pass_s,note\n");
  Tally l81, t82, t83, c84, t88, l810;
  t83.minimize = true;
  l810.minimize = true;
  c84.minimize = true;
  t88.minimize = true;
  auto finish = [&](const std::string &status) {
    X["ens_status"] = status;
    X["t_ensemble_s"] = g10(now() - t0);
    putTally(R, "l81", l81);
    putTally(R, "t82", t82);
    putTally(R, "t83", t83);
    putTally(R, "c84", c84);
    putTally(R, "t88", t88);
    putTally(R, "l810", l810);
    if (f) std::fclose(f);
  };
  if (R.pi_star.size() != n || n == 0) { finish("no-duals"); return; }
  // DP cost O(c Σ min(d_i, c / w_i)) per pass; ~2e8 log-sum-exp terms per second
  long double ops = 0;
  for (size_t i = 0; i < n; ++i) ops += static_cast<long double>(in.c) * static_cast<long double>(std::min<int64_t>(in.d[i], in.c / std::max<int64_t>(1, in.w[i])));
  const double estPass = static_cast<double>(ops) / 2e8;
  X["ens_ops"] = g10(static_cast<double>(ops));
  if (estPass > O.cap / 8) { finish("too-large"); return; }
  std::vector<double> pi(n);
  int clipped = 0;
  for (size_t i = 0; i < n; ++i) { pi[i] = std::max(0.0, R.pi_star[i]); clipped += R.pi_star[i] < 0; }
  X["ens_clipped"] = std::to_string(clipped);
  if (const char *dp = std::getenv("LBP_DUMP_PI")) {   // debugging: the clipped π* (w d π per line)
    if (FILE *fd = std::fopen(dp, "w")) {
      for (size_t i = 0; i < n; ++i) std::fprintf(fd, "%lld %lld %.17g\n", (long long) in.w[i], (long long) in.d[i], pi[i]);
      std::fclose(fd);
    }
  }
  double dpi = 0;
  for (size_t i = 0; i < n; ++i) dpi += static_cast<double>(in.d[i]) * pi[i];
  const double zlp = R.z_lp_root;
  const double U = static_cast<double>(R.ub_root_portfolio > 0 ? R.ub_root_portfolio : R.init.ub);
  // the exact kernel's v* at π* (30-bit interval) and its time
  cg::PricerOptions po;
  cg::Pricer P(in, po);
  std::vector<cg::Candidate> cands;
  const double tk0 = now();
  const cg::ExactInfo XI = P.exact(pi, pi, cands);
  const double tExact = now() - tk0;
  const int64_t nmax = in.nMax();
  const double vlo = XI.ok ? std::ldexp(static_cast<double>(XI.Pstar), -30) : std::numeric_limits<double>::quiet_NaN();
  const double vhi = XI.ok ? std::ldexp(static_cast<double>(XI.Pstar + nmax), -30) : std::numeric_limits<double>::quiet_NaN();
  const double farleyExact = XI.ok ? dpi / (1 + std::max(0.0, XI.nuBar)) : std::numeric_limits<double>::quiet_NaN();
  X["ens_vstar_lo"] = g10(vlo);
  X["ens_vstar_hi"] = g10(vhi);
  X["ens_farley_exact"] = g10(farleyExact);
  cg::Ensemble E(in);
  kern::GibbsStats st;
  double tPass1 = -1;
  const double logN = E.logCount();
  X["ens_logN"] = g10(logN);
  auto row = [&](const char *point, double s, double F, double nub, double Ev, double H, double Var, double gres, int sw, double logL, int lok,
                 double ef, double el, double effN, const std::string &Nstar, double pred, double obs, int ns, double tp, const char *note) {
    if (!f) return;
    std::fprintf(f, "%s,%s,%g,%s,%s,%s,%s,%s,%s,%s,%s,%s,%d,%s,%d,%s,%s,%s,%s,%s,%s,%s,%s,%d,%.4f,%s\n", in.name.c_str(), point, s, g10(logN).c_str(),
                 g10(F).c_str(), g10(nub).c_str(), g10(Ev).c_str(), g10(H).c_str(), g10(Var).c_str(), g10(gres).c_str(), (std::string(point) == "pistar" ? g10(vlo) : std::string()).c_str(),
                 (std::string(point) == "pistar" ? g10(vhi) : std::string()).c_str(), sw, g10(logL).c_str(), lok, g10(ef).c_str(), g10(el).c_str(), g10(zlp).c_str(), (std::string(point) == "pistar" ? g10(farleyExact) : std::string()).c_str(),
                 g10(effN).c_str(), Nstar.c_str(), g10(pred).c_str(), g10(obs).c_str(), ns, tp, note);
  };
  const double sv[4] = {1, 10, 100, 1000};
  double Hlast = std::numeric_limits<double>::quiet_NaN();
  bool capped = false;
  for (double s : sv) {
    const double need = (tPass1 > 0 ? tPass1 : estPass) * 4 + 0.05;
    if (left() < need) { capped = true; row("pistar", s, NAN, NAN, NAN, NAN, NAN, NAN, -1, NAN, -1, NAN, NAN, NAN, "", NAN, NAN, 0, 0, "cap"); continue; }
    const double tp0 = now();
    if (!E.forward(pi, s, st)) { row("pistar", s, NAN, NAN, NAN, NAN, NAN, NAN, -1, NAN, -1, NAN, NAN, NAN, "", NAN, NAN, 0, 0, "kernel-error"); continue; }
    const double tp = now() - tp0;
    if (s == 1) tPass1 = tp;
    const double F = st.logPhi, Ev = st.meanValue, H = st.entropy, Var = st.varValue;
    const double mg = cg::Ensemble::margin(st, F);
    const double nub = (F + mg) / s - 1;
    // identity (6): F'(s) = E[v] by a central difference (h = 1e-3 s): the residual F - s F' - H, relative to max(1, |F|)
    kern::GibbsStats sp, sm;
    const double h = 1e-3 * s;
    double gres = std::numeric_limits<double>::quiet_NaN();
    if (E.forward(pi, s + h, sp) && E.forward(pi, s - h, sm)) {
      const double Fp = (sp.logPhi - sm.logPhi) / (2 * h);
      gres = (F - s * Fp - H) / std::max(1.0, std::fabs(F));
      l81.add(std::fabs(gres) > 1e-4, gres);
    }
    // Theorem 7(1): E[v] <= v* <= F(s)/s; F/s - v* <= H/s; v* - E[v] <= H/s (v* in [vlo, vhi])
    const double tol = 2 * mg / s + 1e-12 * std::max(1.0, std::fabs(F) / s), wv = std::isfinite(vhi) ? vhi - vlo : 0;
    int sw = -1;
    if (std::isfinite(vlo)) {
      // the H inequalities are E[v] <= v* <= F/s rearranged (H = F - s E[v], identity (6)): with the kernel's H they carry the cancellation
      // error of F - s E[v], hence the tolerance 1e-9 |F| / s
      const double tolH = tol + 1e-9 * std::max(1.0, std::fabs(F)) / s;
      const bool ok = Ev <= vhi + tol && vlo <= (F + mg) / s + tol && (F / s - vlo) <= H / s + wv + tolH && (vhi - Ev) <= H / s + wv + tolH;
      sw = ok ? 1 : 0;
      t82.add(!ok, std::max({Ev - vhi, vlo - (F + mg) / s, (F / s - vlo) - H / s - wv, (vhi - Ev) - H / s - wv, 0.0}));
    }
    // Theorem 7(4), the Lehmer sandwich (s > 1): v* - H_{s-1}/(s-1) <= E_{s-1}[v] <= log L_x(s) <= E_s[v] <= v*
    double logL = std::numeric_limits<double>::quiet_NaN();
    int lok = -1;
    kern::GibbsStats s1;
    if (s > 1 && E.forward(pi, s - 1, s1)) {
      logL = F - s1.logPhi;
      const double tl = tol + 2 * cg::Ensemble::margin(s1, s1.logPhi);
      const bool ok = (!std::isfinite(vlo) || vlo - s1.entropy / (s - 1) <= s1.meanValue + tl) && s1.meanValue <= logL + tl && logL <= Ev + tl &&
                      (!std::isfinite(vhi) || Ev <= vhi + tl);
      lok = ok ? 1 : 0;
      t82.add(!ok, std::max({s1.meanValue - logL, logL - Ev, 0.0}));
    }
    // Theorem 7(iv): the entropic master bounds d·π/(1 + nuBar_s) and d·π - U [nuBar_s]_+ never exceed z_LP
    const double ef = nub > -1 ? dpi / (1 + nub) : std::numeric_limits<double>::quiet_NaN();
    const double el = dpi - U * std::max(0.0, nub);
    if (zlp > 0) {
      if (std::isfinite(ef)) t83.add(ef > zlp + 1e-9, zlp - ef);
      t83.add(el > zlp + 1e-9, zlp - el);
    }
    Hlast = H;
    row("pistar", s, F, nub, Ev - 1, H, Var, gres, sw, logL, lok, ef, el, s == 1000 ? std::exp(H) : NAN, "", NAN, NAN, 0, tp, "");
  }
  X["ens_capped"] = capped ? "1" : "0";
  X["ens_effN_1000"] = g10(std::isfinite(Hlast) ? std::exp(Hlast) : NAN);
  X["ens_cost_ratio"] = tPass1 > 0 && tExact > 0 ? g10(tPass1 / tExact) : "";
  X["ens_t_pass_s"] = g10(tPass1);
  X["ens_t_exact_s"] = g10(tExact);
  // N*: the patterns tight at π* (π·a >= v*_lo - 1e-9), counted by the enumeration kernel (sink), capped at 1e9 / the time cap
  if (std::isfinite(vlo) && left() > 0.5) {
    EnumInput EI;
    EI.y = pi;
    EI.rhs.assign(in.d.begin(), in.d.end());
    EI.cap.resize(n);
    for (size_t i = 0; i < n; ++i) EI.cap[i] = std::min<int64_t>(in.d[i], in.c / in.w[i]);
    EI.beta = 1 - vlo + 1e-9;
    EI.K = 1000000000L;
    EI.time = std::min(10.0, left() * 0.5);
    long long cnt = 0;
    EI.sink = [&](const std::vector<int32_t> &) { ++cnt; };
    const EnumSet S = enumeratePatterns(in, EI);
    X["ens_Nstar"] = std::to_string(S.kept > 0 ? S.kept : cnt);
    X["ens_Nstar_status"] = S.status;
  }
  // at the duals of root iterations 1, 10, 100
  for (size_t k = 0; k < R.pi_iter.size() && k < R.pi_iter_at.size(); ++k) {
    std::vector<double> q(n);
    for (size_t i = 0; i < n; ++i) q[i] = std::max(0.0, R.pi_iter[k][i]);
    const std::string point = "it" + std::to_string(R.pi_iter_at[k]);
    for (double s : sv) {
      if (left() < (tPass1 > 0 ? tPass1 : estPass) * 2 + 0.05) { capped = true; row(point.c_str(), s, NAN, NAN, NAN, NAN, NAN, NAN, -1, NAN, -1, NAN, NAN, NAN, "", NAN, NAN, 0, 0, "cap"); continue; }
      const double tp0 = now();
      if (!E.forward(q, s, st)) continue;
      const double F = st.logPhi, Ev = st.meanValue;
      const double nub = (F + cg::Ensemble::margin(st, F)) / s - 1;
      double pred = std::numeric_limits<double>::quiet_NaN(), obs = pred;
      int ns = 0;
      if (Ev > 1 + 1e-12 && nub > 0) {
        pred = std::min(1.0, (Ev - 1) / nub);
        // per-instance seeds
        uint64_t hs = 1469598103934665603ULL ^ O.seed;
        for (char ch : in.name) { hs ^= static_cast<uint64_t>(static_cast<unsigned char>(ch)); hs *= 1099511628211ULL; }
        const auto smp = E.sample(O.samples, hs + 7919ULL * k + 104729ULL * static_cast<uint64_t>(s));
        long good = 0;
        for (const auto &a : smp) {
          double v = 0;
          for (size_t i = 0; i < n; ++i) v += q[i] * a[i];
          good += v > 1 + 1e-12;
        }
        ns = static_cast<int>(smp.size());
        if (ns > 0) {
          obs = static_cast<double>(good) / ns;
          const double sd = std::sqrt(std::max(0.0, pred * (1 - pred)) / ns);
          c84.add(obs < pred - 5 * sd - 1.0 / ns, obs - pred);   // one-sided 5 σ (binomial; ~3e-7 per check)
        }
      }
      row(point.c_str(), s, F, nub, Ev - 1, st.entropy, st.varValue, NAN, -1, NAN, -1, NAN, NAN, NAN, "", pred, obs, ns, now() - tp0, "");
    }
  }
  // identity (6)0: the coarse relaxation (w⁻ = floor(w / g), c' = floor(c / g), g = ceil(c / 2000)) bound <= z_LP
  const int64_t g = (in.c + 1999) / 2000;
  if (g >= 2 && zlp > 0 && left() > 1) {
    Instance cin;
    cin.name = in.name + "-coarse";
    cin.c = in.c / g;
    bool ok = true;
    for (size_t i = 0; i < n; ++i) {
      cin.w.push_back(in.w[i] / g);
      cin.d.push_back(in.d[i]);
      if (in.w[i] / g == 0 && in.d[i] > 64) ok = false;
    }
    if (ok) {
      const double tc0 = now();
      cg::Ensemble EC(cin);
      double best = -std::numeric_limits<double>::infinity();
      for (double s : sv) {
        if (left() < 0.2) break;
        kern::GibbsStats sc;
        if (!EC.forward(pi, s, sc)) continue;
        const double nub = (sc.logPhi + cg::Ensemble::margin(sc, sc.logPhi)) / s - 1;
        if (nub > -1) best = std::max(best, dpi / (1 + nub));
      }
      if (std::isfinite(best)) {
        l810.add(best > zlp + 1e-9, zlp - best);
        X["ens_coarse_g"] = std::to_string(g);
        X["ens_coarse_lb"] = g10(best);
        X["ens_coarse_t_s"] = g10(now() - tc0);
        row("coarse", static_cast<double>(g), NAN, NAN, NAN, NAN, NAN, NAN, -1, NAN, -1, best, NAN, NAN, "", NAN, NAN, 0, now() - tc0, "");
      }
    } else {
      X["ens_coarse_g"] = std::to_string(g) + "-skip";
    }
  }
  // Theorem 10 (oneshot): the restricted master over m escort samples at an entropic-ascent iterate
  if (O.oneshot && zlp > 0 && left() > 2) {
    const double to0 = now();
    cg::AscentOptions ao;
    ao.iters = 60;
    ao.max_s = 1e3;   // the one-shot master needs a spread escort (the continuation otherwise drives s to 1e10 and the samples to a few patterns)
    ao.time_limit = std::min(10.0, left() * 0.4);
    const cg::AscentResult A = cg::entropicAscent(E, pi, U, ao);
    const double s = A.s;
    kern::GibbsStats so;
    if (s > 0 && E.forward(A.pi, s, so)) {
      std::vector<double> Ea, EaCost;
      E.marginals(nullptr, &EaCost);
      double rho = 0;
      int64_t dmin = INT64_MAX;
      for (size_t i = 0; i < n; ++i) {
        if (in.d[i] > 0) dmin = std::min(dmin, in.d[i]);
        rho = std::max(rho, EaCost[i] > 0 ? static_cast<double>(in.d[i]) / (U * EaCost[i]) : 1e300);
      }
      const double PtA = std::exp(so.logPhi - s - so.logPhiCost);
      // m from Theorem 10's sample-size condition at η = ½ with U' = ρU (2 000 <= m <= 200 000), so the bound is not vacuous
      const double Ur0 = rho < 1e299 ? rho * U : 1e300;
      const double mNeed = 8.0 * static_cast<double>(nmax) * Ur0 * std::log(2.0 * static_cast<double>(n) / 0.05) / std::max<double>(1.0, static_cast<double>(dmin));
      const int m = static_cast<int>(std::min(200000.0, std::max(2000.0, std::ceil(mNeed))));
      const int K = static_cast<int>(std::lround(m * std::min(1.0, PtA)));
      const auto smp = E.sample(K, O.seed + 104729ULL);
      std::set<std::vector<int32_t>> cols(smp.begin(), smp.end());
      auto B = lp::makeBackend("highs");
      double val = std::numeric_limits<double>::quiet_NaN();
      std::string verdict = "lp-error";
      if (B) {
        for (size_t i = 0; i < n; ++i) B->addRow({}, 'G', static_cast<double>(in.d[i]));
        for (const auto &a : cols) {
          lp::SparseCol sc;
          for (size_t i = 0; i < n; ++i) if (a[i]) { sc.idx.push_back(static_cast<int>(i)); sc.val.push_back(a[i]); }
          B->addColumn(sc, 1.0, 1e30);
        }
        const lp::Status ls = B->solve(false);
        if (ls == lp::Status::Optimal) { val = B->objective(); verdict = "optimal"; }
        else verdict = std::string("lp-") + lp::toString(ls);
      }
      // the ρ-scaled escort of the remark after Theorem 9 — U' = ρU gives the coverage
      // U' E_P~[a_i] >= d_i for every i, the hypothesis of Theorem 10 — and the theorem's general bound for an approximate maximizer,
      // 1·λ' <= (U' P~(A) + U' sqrt(ln(2/δ) / 2m)) / (1 - η), η from m with U'
      const double delta = 0.05;
      const double Ur = rho < 1e299 ? rho * U : std::numeric_limits<double>::infinity();
      const double eta = std::sqrt(2.0 * static_cast<double>(nmax) * Ur * std::log(2.0 * static_cast<double>(n) / delta) / (m * static_cast<double>(dmin)));
      const double bound = eta < 1 ? (Ur * std::min(1.0, PtA) + Ur * std::sqrt(std::log(2 / delta) / (2.0 * m))) / (1 - eta)
                                   : std::numeric_limits<double>::infinity();
      if (verdict == "lp-infeasible" || verdict == "lp-Infeasible") val = std::numeric_limits<double>::infinity();   // samples do not cover
      X["ens_oneshot_s"] = g10(s);
      X["ens_oneshot_rho"] = g10(rho);
      X["ens_oneshot_Urho"] = g10(Ur);
      X["ens_oneshot_cols"] = std::to_string(cols.size());
      X["ens_oneshot_val"] = g10(val);
      X["ens_oneshot_bound"] = std::isfinite(bound) ? g10(bound) : "vacuous";
      X["ens_oneshot_verdict"] = verdict;
      if (std::isfinite(bound) && verdict != "lp-error") t88.add(!(val <= bound + 1e-9), bound - val);   // with probability >= 1 - δ
      row("oneshot", s, NAN, NAN, NAN, NAN, NAN, NAN, -1, NAN, -1, val, bound, NAN, "", NAN, NAN, static_cast<int>(cols.size()), now() - to0, verdict.c_str());
    }
  }
  X["ens_capped"] = capped ? "1" : "0";
  finish(capped ? "capped" : "ok");
}

void theoremPass(const Instance &in, BpResult &R, double tcap) {
  const double t0 = now();
  auto &X = R.x21;
  Tally t, t69;
  t69.minimize = true;
  // remark: the fixing LP (D_S) over the converged root LP's support with g = λ has objective <= (z_LP - T) + ε, T = floor(z_LP)
  if (R.z_lp_root > 0 && !R.root_support.empty()) {
    FixLpInput F;
    const size_t n = in.n();
    F.rhs.assign(in.d.begin(), in.d.end());
    F.cap.resize(n);
    for (size_t i = 0; i < n; ++i) F.cap[i] = std::min<int64_t>(in.d[i], in.c / in.w[i]);
    F.T = static_cast<int64_t>(std::floor(R.z_lp_root + 1e-7));
    F.eps = 1e-6;
    F.S = R.root_support;
    F.g = R.root_lam;
    F.po.split = true;
    F.po.harvest = true;
    F.deadline = cg::steadyNow() + std::max(0.5, tcap * 0.3);
    const FixLpResult L = fixingLP(in, F);
    X["thm_fix_status"] = L.status;
    if (L.status == "ok") {
      const double bound = R.z_lp_root - static_cast<double>(F.T) + F.eps;
      t69.add(L.obj > bound + 1e-7 * std::max(1.0, R.z_lp_root), bound - L.obj);
      X["thm_fix_obj"] = g10(L.obj);
    }
  }
  X["t_fix69_s"] = g10(now() - t0);
  auto done = [&](const std::string &status) {
    X["thm_status"] = status;
    X["t_theorem_s"] = g10(now() - t0);
    putTally(R, "p67v", t);
    putTally(R, "p69", t69);
  };
  const size_t n = in.n();
  const int64_t M1 = cg::maxPatternLoad(in), W = in.totalWeight();
  const int64_t ub = R.ub > 0 ? R.ub : R.init.ub;
  if (M1 <= 0 || ub <= 0) { done("n/a"); return; }
  __extension__ typedef __int128 i128;
  const i128 sg = static_cast<i128>(M1) * (ub - 1) - W;
  if (sg < 0 || sg >= M1) { done(sg < 0 ? "sigma<0" : "sigma>=M1"); return; }
  const int64_t sigma = static_cast<int64_t>(sg);
  X["thm_sigma"] = std::to_string(sigma);
  std::vector<int64_t> cap(n);
  for (size_t i = 0; i < n; ++i) cap[i] = std::min<int64_t>(in.d[i], in.c / in.w[i]);
  // the patterns with load >= M1 - σ (exact integer enumeration, at most 1e6)
  EnumInput EI;
  EI.rhs.assign(in.d.begin(), in.d.end());
  EI.cap = cap;
  EI.p_int = in.w;
  EI.thr_int = M1 - sigma;
  EI.K = 1000001;
  EI.time = std::max(0.1, tcap * 0.4);
  long long cnt = 0;
  std::vector<long long> perType(n, 0);   // the patterns holding each type (enumeration)
  EI.sink = [&](const std::vector<int32_t> &a) {
    ++cnt;
    for (size_t i = 0; i < n && i < a.size(); ++i) if (a[i] > 0) ++perType[i];
  };
  const EnumSet S = enumeratePatterns(in, EI);
  const long long pats = S.kept > 0 ? S.kept : cnt;
  X["thm_patterns"] = std::to_string(pats);
  if (S.status != "ok") { done("enum-" + S.status); return; }
  GfInput I;
  I.rhs.assign(in.d.begin(), in.d.end());
  I.cap = cap;
  I.T = ub - 1;
  GfMember m;
  m.name = "sigma";
  m.load = true;
  m.sigma = sigma;
  m.m1 = M1;
  I.members.push_back(m);
  I.equality = sigma == 0;
  I.stage = "none";
  I.run_ip = false;
  I.force_members = true;
  I.time = std::max(0.1, tcap - (now() - t0));
  I.mem_bytes = 4LL << 30;
  const GfResult G0 = graphFinish(in, I);
  if (G0.status != "ok") { done("graph-" + G0.status); return; }
  cg::KeptGraph K;
  if (G0.item_arcs <= 0) {
    t.add(pats != 0, static_cast<double>(pats));
    X["thm_paths"] = "0";
    done("ok");
    return;
  }
  if (!extractGraph(in, cap, I.mem_bytes, std::max(0.1, tcap - (now() - t0)), K)) { done("extract"); return; }
  std::vector<long double> paths(static_cast<size_t>(K.nv()), 0);
  paths[0] = 1;
  for (int32_t v = 0; v < K.nv(); ++v)
    for (int32_t e = K.first[static_cast<size_t>(v)]; e < K.first[static_cast<size_t>(v) + 1]; ++e) {
      const auto &a = K.arcs[static_cast<size_t>(e)];
      if (a.type >= 0 && a.k > cap[static_cast<size_t>(a.type)]) continue;
      paths[static_cast<size_t>(a.head)] += paths[static_cast<size_t>(v)];
    }
  const long double np = paths[static_cast<size_t>(K.term())];
  X["thm_paths"] = g10(static_cast<double>(np));
  t.add(np != static_cast<long double>(pats), static_cast<double>(np - static_cast<long double>(pats)));
  // N_i by one forward / backward pass equals the enumerated count of patterns holding type i
  // (when the sink saw every pattern: S.kept == cnt)
  if (cnt == pats) {
    Tally t107;
    std::vector<long double> Ni;
    long double tot = 0;
    cg::graphCompletionCounts(K, Ni, &tot, nullptr, &cap);
    long types = 0;
    for (size_t i = 0; i < n; ++i) {
      if (perType[i] == 0 && Ni[i] == 0) continue;
      ++types;
      t107.add(Ni[i] != static_cast<long double>(perType[i]), static_cast<double>(Ni[i] - static_cast<long double>(perType[i])));
    }
    t107.add(tot != static_cast<long double>(pats), static_cast<double>(tot - static_cast<long double>(pats)));
    putTally(R, "p107", t107);
    X["thm_p107_types"] = std::to_string(types);
  }
  done("ok");
}

}  // namespace lbp::bp
