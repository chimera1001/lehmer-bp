// Entropic.h — entropic column generation primitives:
// the pattern ensemble of an instance, the bounds of.2/7.8.3, the
// accelerated ascent on the smoothed dual θ_s (6), and the freezing order
// The CG integration (stab = entropic, selection = gibbs) is in ColGen.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "lbp/Gibbs.h"
#include "lbp/Instance.h"

namespace lbp::cg {

// The ensemble A of nonzero patterns of an instance (a_i <= d_i, w·a <= c).
class Ensemble {
 public:
  explicit Ensemble(const Instance &);
  const Instance &instance() const { return in_; }
  // one forward pass at duals pi and order s; false on a kernel error
  bool forward(const std::vector<double> &pi, double s, kern::GibbsStats &st);
  // marginals of the last forward pass: E_{P_s}[a_i] and E_{P~_s}[a_i] (either may be null)
  void marginals(std::vector<double> *Ea, std::vector<double> *EaCost);
  // nsamp samples from P_s of the last forward pass (count vectors)
  std::vector<std::vector<int32_t>> sample(int nsamp, uint64_t seed);
  double logCount();                         // log|A| (one pass at s = 0, cached)
  long long passes() const { return passes_; }
  // the duration of the last forward pass plus that of the last marginals pass (the cost of one evaluation; the
  // deadline prediction of AscentOptions::deadline)
  double lastPassSec() const { return tPass_ + tMarg_; }
  // absolute floating-point error bound K u (1 + |F|) of a computed log-sum (remark)
  static double margin(const kern::GibbsStats &st, double F);
  kern::GibbsImplBase &impl() { return *impl_; }

 private:
  const Instance &in_;
  std::unique_ptr<kern::GibbsImplBase> impl_;
  long long passes_ = 0;
  double tPass_ = 0, tMarg_ = 0;
  double logN_ = -1;
};

// Bounds at duals pi and order s > 0 (2, 7.8.3); U >= z_LP (e.g. an incumbent).
struct EntropicBounds {
  double s = 0;
  double nuBar = 0;        // F(s)/s - 1, rounded up by the floating margin: nu(pi) <= nuBar
  double farley = 0;       // d·pi / (1 + nuBar) when nuBar > -1 (3a), else -inf
  double lagrangian = 0;   // d·pi - U [nuBar]_+ (3b)
  double thetaS = 0;       // theta_s(pi) = d·pi - U g_s(pi), g_s rounded up (6 iii)
  double best = 0;         // max of farley, lagrangian, thetaS: a valid lower bound on z_LP
  double meanLower = 0;    // E_{P_s}[v] - 1 <= nu(pi)
  double lehmerLower = 0;  // log L_x(s) - 1 = F(s) - F(s-1) - 1 <= nu(pi) (s > 1; else -inf)
  double entropy = 0, var = 0, logPhi = 0, logPhiCost = 0, PtildeA = 0;
};
EntropicBounds entropicBound(Ensemble &, const std::vector<double> &pi, double s, double U, bool lehmer = false);

struct AscentOptions {
  double s0 = 0;             // initial order; 0 = freezing order s_c
  int iters = 200;           // FISTA iterations (each 1+ forward-backward passes)
  double time_limit = 0;     // seconds, 0 = none
  bool box = true;           // project on [0,1]^n (6); false = the orthant (7)
  bool continuation = true;  // s <- 2s when U log(1+|A|)/s exceeds the current gap (or on stall)
  double max_s = 1e8;
  int stall = 25;            // iterations without a better bound before doubling s
  double eval_s = 0;         // > 0: also bound every iterate at this (large) order (one more pass)
  double deadline = 0;       // > 0, an absolute steady-clock time (s): no DP pass is started that is expected (from the
                             // last pass's duration) to end after it (the ascent returns its best iterate so far, or the start point
                             // with bound -inf; the freezing-order search its current bracket)
};
struct AscentTrace {
  int it;
  double s, thetaS, bound, primalUB, entropy, var, regime, L;
};
struct AscentResult {
  std::vector<double> pi;      // iterate with the best valid bound
  double bound = 0;            // best valid lower bound on z_LP seen (EntropicBounds::best)
  std::vector<double> last;    // last iterate
  double thetaS = 0;           // theta_s at the last iterate
  double s = 0;                // final order
  double primalUB = 0;         // rho U P~(A) at the last iterate: a valid upper bound on z_LP (7 rem. 3)
  double residual = 0;         // max_i (d_i - U E_{P~}[a_i])_+ at the last iterate
  int iters = 0;
  long long passes = 0;
  std::vector<AscentTrace> trace;
};
AscentResult entropicAscent(Ensemble &, const std::vector<double> &pi0, double U, const AscentOptions &);

// Freezing order: s_c with H(P_{s_c}) = 1/2 log|A| (bisection), and the logged alternative
// argmax_s F''(s) on the geometric grid 2^k, k = -6..20.
struct Freezing {
  double s_c = 0, s_peak = 0, var_peak = 0, logN = 0;
  int passes = 0;
};
Freezing freezingOrder(Ensemble &, const std::vector<double> &pi, double deadline = 0);   // deadline: as AscentOptions::deadline

// regime index Z_pi(4) / Z_pi(2)^2 = sum pi_i^4 / (sum pi_i^2)^2
double regimeIndex(const std::vector<double> &pi);

}  // namespace lbp::cg
