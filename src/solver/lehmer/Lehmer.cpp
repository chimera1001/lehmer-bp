// Lehmer.cpp — see Lehmer.h. Log-space evaluation (log-sum-exp, escort weights).
#include "lbp/Lehmer.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace lbp::lehmer {
namespace {

// log-sum-exp of t_i = log a_i + s log w_i over the active entries
double lse(const Pattern &a, double s) {
  double mx = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < a.w.size(); ++i)
    if (a.a[i] > 0) mx = std::max(mx, std::log(a.a[i]) + s * std::log(a.w[i]));
  if (!std::isfinite(mx)) return mx;
  double sum = 0;
  for (size_t i = 0; i < a.w.size(); ++i)
    if (a.a[i] > 0) sum += std::exp(std::log(a.a[i]) + s * std::log(a.w[i]) - mx);
  return mx + std::log(sum);
}

bool oneWeight(const Pattern &a, double &w) {
  bool found = false;
  for (size_t i = 0; i < a.w.size(); ++i) {
    if (a.a[i] <= 0) continue;
    if (!found) { w = a.w[i]; found = true; }
    else if (a.w[i] != w) return false;
  }
  return found;
}

// escort moments of log w at order u: mean and variance
void escort(const Pattern &a, double u, double &mean, double &var) {
  double k = lse(a, u), m = 0, m2 = 0;
  for (size_t i = 0; i < a.w.size(); ++i) {
    if (a.a[i] <= 0) continue;
    double q = std::exp(std::log(a.a[i]) + u * std::log(a.w[i]) - k), lw = std::log(a.w[i]);
    m += q * lw;
    m2 += q * lw * lw;
  }
  mean = m;
  double mm = 0;   // two-pass variance for accuracy
  for (size_t i = 0; i < a.w.size(); ++i) {
    if (a.a[i] <= 0) continue;
    double q = std::exp(std::log(a.a[i]) + u * std::log(a.w[i]) - k), d = std::log(a.w[i]) - m;
    mm += q * d * d;
  }
  (void) m2;
  var = mm;
}

}  // namespace

double Pattern::largest() const {
  double mx = 0;
  for (size_t i = 0; i < w.size(); ++i)
    if (a[i] > 0) mx = std::max(mx, w[i]);
  return mx;
}

double K(const Pattern &a, double s) { return lse(a, s); }
double Z(const Pattern &a, double s) { return std::exp(lse(a, s)); }
double Lambda(const Pattern &a, double s) {
  double w;
  if (oneWeight(a, w)) return std::log(w);
  return lse(a, s) - lse(a, s - 1);
}
double L(const Pattern &a, double s) { return std::exp(Lambda(a, s)); }
double Kprime(const Pattern &a, double u) { double m, v; escort(a, u, m, v); return m; }
double Kpp(const Pattern &a, double u) { double m, v; escort(a, u, m, v); return v; }
double jeffreysSlope(const Pattern &a, double s) { return Kprime(a, s) - Kprime(a, s - 1); }

std::vector<double> curve(const Pattern &a, const Grid &g) {
  std::vector<double> v;
  v.reserve(g.s.size());
  for (double s : g.s) v.push_back(Lambda(a, s));
  return v;
}

double curveDistance(const std::vector<double> &la, const std::vector<double> &lb, const Grid &g,
                     double s0, double s1) {
  double d = 0;
  for (size_t i = 0; i + 1 < g.s.size(); ++i) {
    if (g.s[i] < s0 || g.s[i + 1] > s1) continue;
    d += 0.5 * (g.s[i + 1] - g.s[i]) * (std::fabs(la[i] - lb[i]) + std::fabs(la[i + 1] - lb[i + 1]));
  }
  return d;
}

double envelopeLogE(double wj, double c, double s) {
  double r = c - wj;
  if (r <= 0) return s * std::log(wj);
  double x = s * std::log(wj), y = s * std::log(r), m = std::max(x, y);
  return m + std::log(std::exp(x - m) + std::exp(y - m));
}

double rigidityProfile(const Pattern &a, double c, double s) {
  return K(a, s) - envelopeLogE(a.largest(), c, s);
}

double rigidity(const Pattern &a, double c, const Weight &om) {
  // trapezoid on the grid points inside [lo, hi], normalized to a density
  double r = 0;
  const auto &g = om.grid.s;
  for (size_t i = 0; i + 1 < g.size(); ++i) {
    if (g[i] < om.lo || g[i + 1] > om.hi) continue;
    r += 0.5 * (g[i + 1] - g[i]) * (rigidityProfile(a, c, g[i]) + rigidityProfile(a, c, g[i + 1]));
  }
  return r / (om.hi - om.lo);
}

double dualBound(const Instance &in, double s, double Ms) {
  long double num = 0;
  for (size_t i = 0; i < in.n(); ++i) num += (long double) in.d[i] * std::pow((long double) in.w[i], (long double) s);
  return (double) (num / Ms);
}

}  // namespace lbp::lehmer
