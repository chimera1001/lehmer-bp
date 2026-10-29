// Lehmer.h — Lehmer objects of a pattern.
// All quantities are computed in log-space: K(s) = LSE_i(log a_i + s log w_i).
// The Lehmer–Lambert law of a pattern is out of scope (decision 2026-10-06).
#pragma once

#include <vector>

#include "lbp/Instance.h"

namespace lbp::lehmer {

// A pattern = weights w_i > 0 with multiplicities a_i > 0 (entries with a_i = 0
// are ignored).
struct Pattern {
  std::vector<double> w, a;
  void add(double weight, double count) { w.push_back(weight); a.push_back(count); }
  double largest() const;                                  // w_{j(a)}
};

// The fixed suddency grid S = {0, .5, 1, 1.5, 2, 3, 4, 6}.
struct Grid {
  std::vector<double> s{0, 0.5, 1, 1.5, 2, 3, 4, 6};
};

// Weight density on [lo, hi] for the rigidity R_omega; default uniform
// on [1, 2]. The integral is the trapezoid rule on the grid points in [lo, hi].
struct Weight {
  double lo = 1, hi = 2;
  Grid grid;
};

double K(const Pattern &, double s);            // log Z_a(s)
double Z(const Pattern &, double s);            // exp(K)
double L(const Pattern &, double s);            // exp(K(s) - K(s-1))
double Lambda(const Pattern &, double s);       // K(s) - K(s-1); log w exactly for one distinct weight
double Kprime(const Pattern &, double u);       // escort mean of log w
double Kpp(const Pattern &, double u);          // escort variance of log w (Fisher information)
double jeffreysSlope(const Pattern &, double s);// Lambda'(s) = K'(s) - K'(s-1) = int_{s-1}^s K''
std::vector<double> curve(const Pattern &, const Grid &);       // Lambda on the grid
// (diagnostic only): trapezoid integral of |Lambda_a - Lambda_b| over the
// grid points in [s0, s1] (default [0, 2]); la, lb are curve() values.
double curveDistance(const std::vector<double> &la, const std::vector<double> &lb, const Grid &,
                     double s0 = 0, double s1 = 2);
double envelopeLogE(double wj, double c, double s);              // log(wj^s + (c - wj)^s),
double rigidityProfile(const Pattern &, double c, double s);     // rho_a(s) = K_a(s) - log E_s(a)
double rigidity(const Pattern &, double c, const Weight &omega = Weight());  // R_omega(a)
// sum_i d_i w_i^s / Ms (Ms = max_a Z_a(s), same units); LB(s) = ceil of it.
double dualBound(const Instance &, double s, double Ms);

}  // namespace lbp::lehmer
