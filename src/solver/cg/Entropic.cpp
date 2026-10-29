// Entropic.cpp — see Entropic.h.
#include "lbp/Entropic.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

#include "lbp/Kernels.h"

namespace lbp::cg {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kUnit = 0x1.0p-53;   // unit roundoff

double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double dot(const std::vector<int64_t> &d, const std::vector<double> &pi) {
  double s = 0;
  for (size_t i = 0; i < d.size(); ++i) s += static_cast<double>(d[i]) * pi[i];
  return s;
}

}  // namespace

Ensemble::Ensemble(const Instance &in) : in_(in) {
  const int n = static_cast<int>(in.n());
  if (kern::fitsSmall(n, in.c, in.w.data())) impl_ = kern::makeGibbsSmall(n, in.c, in.w.data(), in.d.data());
  else impl_ = kern::makeGibbsLarge(n, in.c, in.w.data(), in.d.data());
}

bool Ensemble::forward(const std::vector<double> &pi, double s, kern::GibbsStats &st) {
  ++passes_;
  const double t = nowSec();
  const bool ok = impl_->forward(pi.data(), s, st) == kern::kOk;
  tPass_ = nowSec() - t;
  return ok;
}

void Ensemble::marginals(std::vector<double> *Ea, std::vector<double> *EaCost) {
  const size_t n = in_.n();
  if (Ea) Ea->assign(n, 0.0);
  if (EaCost) EaCost->assign(n, 0.0);
  const double t = nowSec();
  impl_->marginals(Ea ? Ea->data() : nullptr, EaCost ? EaCost->data() : nullptr);
  tMarg_ = nowSec() - t;
}

std::vector<std::vector<int32_t>> Ensemble::sample(int nsamp, uint64_t seed) {
  const size_t n = in_.n();
  std::vector<int32_t> x(static_cast<size_t>(nsamp) * n + 1);
  std::vector<std::vector<int32_t>> out;
  if (impl_->sample(nsamp, seed, x.data()) != kern::kOk) return out;
  for (int j = 0; j < nsamp; ++j) out.emplace_back(x.begin() + static_cast<long>(j * n), x.begin() + static_cast<long>((j + 1) * n));
  return out;
}

double Ensemble::logCount() {
  if (logN_ < 0) {
    kern::GibbsStats st;
    std::vector<double> zero(in_.n(), 0.0);
    forward(zero, 0.0, st);
    logN_ = st.logPhi;
  }
  return logN_;
}

double Ensemble::margin(const kern::GibbsStats &st, double F) {
  return (st.ops + 2) * kUnit * (1 + std::fabs(F));
}

double regimeIndex(const std::vector<double> &pi) {
  double a = 0, b = 0;
  for (double p : pi) { a += p * p * p * p; b += p * p; }
  return b > 0 ? a / (b * b) : 0;
}

namespace {

// everything one forward(+backward) pass gives at (pi, s)
struct Eval {
  double thetaRaw = -kInf;   // d·pi - U logPhiCost / s (for the optimizer)
  EntropicBounds B;
  std::vector<double> grad;  // d - U E_{P~}[a]
  std::vector<double> EaCost;
  double primalUB = kInf, residual = 0;
};

Eval evaluate(Ensemble &E, const std::vector<double> &pi, double s, double U, bool needGrad) {
  Eval ev;
  const Instance &in = E.instance();
  kern::GibbsStats st;
  E.forward(pi, s, st);
  const double dpi = dot(in.d, pi);
  EntropicBounds &B = ev.B;
  B.s = s;
  B.logPhi = st.logPhi;
  B.logPhiCost = st.logPhiCost;
  B.entropy = st.entropy;
  B.var = st.varValue;
  B.nuBar = (st.logPhi + Ensemble::margin(st, st.logPhi)) / s - 1;
  B.farley = B.nuBar > -1 ? dpi / (1 + B.nuBar) : -kInf;
  B.lagrangian = dpi - U * std::max(0.0, B.nuBar);
  ev.thetaRaw = dpi - U * st.logPhiCost / s;
  B.thetaS = dpi - U * (st.logPhiCost + Ensemble::margin(st, st.logPhiCost)) / s;
  B.best = std::max({B.farley, B.lagrangian, B.thetaS});
  B.meanLower = st.meanValue - 1;
  B.lehmerLower = -kInf;
  B.PtildeA = std::isfinite(st.logPhi) ? std::exp(st.logPhi - s - st.logPhiCost) : 0;
  if (needGrad) {
    E.marginals(nullptr, &ev.EaCost);
    ev.grad.resize(in.n());
    double rho = 0;
    for (size_t i = 0; i < in.n(); ++i) {
      const double m = U * ev.EaCost[i];
      ev.grad[i] = static_cast<double>(in.d[i]) - m;
      ev.residual = std::max(ev.residual, ev.grad[i]);
      rho = std::max(rho, m > 0 ? static_cast<double>(in.d[i]) / m : kInf);
    }
    ev.primalUB = rho * U * B.PtildeA;
  }
  return ev;
}

}  // namespace

EntropicBounds entropicBound(Ensemble &E, const std::vector<double> &pi, double s, double U, bool lehmer) {
  Eval ev = evaluate(E, pi, s, U, false);
  if (lehmer && s > 1) {
    kern::GibbsStats st;
    E.forward(pi, s - 1, st);
    ev.B.lehmerLower = ev.B.logPhi - st.logPhi - 1;
  }
  return ev.B;
}

Freezing freezingOrder(Ensemble &E, const std::vector<double> &pi, double deadline) {
  Freezing F;
  const long long p0 = E.passes();
  auto late = [&] { return deadline > 0 && nowSec() + E.lastPassSec() > deadline; };   // no pass expected to end after it
  F.logN = E.logCount();
  const double target = 0.5 * F.logN;
  kern::GibbsStats st;
  auto H = [&](double s) { E.forward(pi, s, st); return st.entropy; };
  double lo = 0, hi = 1;
  while (!late() && H(hi) > target && hi < 1e12) { lo = hi; hi *= 2; }
  for (int k = 0; k < 60 && hi - lo > 1e-9 * hi && !late(); ++k) {
    double mid = 0.5 * (lo + hi);
    if (H(mid) > target) lo = mid; else hi = mid;
  }
  F.s_c = 0.5 * (lo + hi);
  for (int k = -6; k <= 20 && !late(); ++k) {
    double s = std::ldexp(1.0, k);
    E.forward(pi, s, st);
    if (st.varValue > F.var_peak) { F.var_peak = st.varValue; F.s_peak = s; }
  }
  F.passes = static_cast<int>(E.passes() - p0);
  return F;
}

AscentResult entropicAscent(Ensemble &E, const std::vector<double> &pi0, double U, const AscentOptions &o) {
  AscentResult R;
  const Instance &in = E.instance();
  const size_t n = in.n();
  const long long p0 = E.passes();
  const double t0 = nowSec();
  const double logN1 = [&] { double l = E.logCount(); return l + std::log1p(std::exp(-l)); }();   // log(1 + |A|)
  const double nmax = static_cast<double>(in.nMax());
  auto proj = [&](std::vector<double> &x) {
    for (double &v : x) v = std::max(0.0, o.box ? std::min(1.0, v) : v);
  };
  auto late = [&] { return o.deadline > 0 && nowSec() + E.lastPassSec() > o.deadline; };   // no pass expected to end after it
  if (late()) {   // no time for one pass: the start point, no bound
    R.pi = pi0;
    proj(R.pi);
    R.last = R.pi;
    R.s = o.s0 > 0 ? o.s0 : 1;
    R.bound = -kInf;
    R.passes = E.passes() - p0;
    return R;
  }
  double s = o.s0 > 0 ? o.s0 : std::max(1e-3, freezingOrder(E, pi0, o.deadline).s_c);
  std::vector<double> x = pi0;
  proj(x);
  Eval ex = evaluate(E, x, s, U, true);
  std::vector<double> y = x;
  Eval ey = ex;
  double t = 1, L = std::max(1e-12, U * s * nmax * nmax * 1e-3);
  R.pi = x;
  R.bound = ex.B.best;
  int sinceBest = 0;
  for (int it = 0; it < o.iters; ++it) {
    if (o.time_limit > 0 && nowSec() - t0 > o.time_limit) break;
    if (late()) break;
    // backtracking step from y
    std::vector<double> xn(n);
    Eval en;
    bool lateStep = false;
    for (int bt = 0; bt < 60; ++bt) {
      if (bt > 0 && late()) { lateStep = true; break; }
      for (size_t i = 0; i < n; ++i) xn[i] = y[i] + ey.grad[i] / L;
      proj(xn);
      en = evaluate(E, xn, s, U, true);
      double lin = 0, sq = 0;
      for (size_t i = 0; i < n; ++i) { double dlt = xn[i] - y[i]; lin += ey.grad[i] * dlt; sq += dlt * dlt; }
      if (en.thetaRaw >= ey.thetaRaw + lin - 0.5 * L * sq - 1e-12 * (1 + std::fabs(ey.thetaRaw))) break;
      L *= 2;
    }
    if (lateStep) break;   // the step was not accepted: keep x
    {
      double b = en.B.best;
      if (o.eval_s > 0) b = std::max(b, entropicBound(E, xn, o.eval_s, U).best);
      if (b > R.bound) { R.bound = b; R.pi = xn; sinceBest = 0; }
      else ++sinceBest;
    }
    // monotone FISTA: restart the momentum when the objective decreases
    if (en.thetaRaw < ex.thetaRaw) {
      t = 1;
      y = x; ey = ex;
      L *= 2;
    } else {
      const double tn = 0.5 * (1 + std::sqrt(1 + 4 * t * t));
      std::vector<double> yn(n);
      for (size_t i = 0; i < n; ++i) yn[i] = xn[i] + (t - 1) / tn * (xn[i] - x[i]);
      proj(yn);
      x = xn; ex = en; t = tn;
      if (yn == x || late()) { y = x; ey = ex; } else { y = yn; ey = evaluate(E, y, s, U, true); }
      L *= 0.8;
    }
    R.trace.push_back({it, s, ex.B.thetaS, R.bound, ex.primalUB, ex.B.entropy, ex.B.var, regimeIndex(x), L});
    R.iters = it + 1;
    // continuation (remark 4)
    const double smooth = U * logN1 / s, gap = ex.primalUB - ex.B.thetaS;
    if (o.continuation && s < o.max_s && (smooth > gap || sinceBest >= o.stall) && !late()) {
      s = std::min(o.max_s, 2 * s);
      L *= 2;
      t = 1;
      ex = evaluate(E, x, s, U, true);
      y = x; ey = ex;
      sinceBest = 0;
      if (ex.B.best > R.bound) { R.bound = ex.B.best; R.pi = x; }
    }
  }
  R.last = x;
  R.thetaS = ex.B.thetaS;
  R.s = s;
  R.primalUB = ex.primalUB;
  R.residual = ex.residual;
  R.passes = E.passes() - p0;
  return R;
}

}  // namespace lbp::cg
