// Gibbs.h — configuration-independent access to the gibbsknap kernel.
#pragma once

#include <cstdint>
#include <memory>

namespace lbp::kern {

struct GibbsStats {
  double logPhi = 0, logPhiCost = 0, nuBar = 0, entropy = 0, meanValue = 0, varValue = 0, logZall = 0, ops = 0;
  int checkpoint = 1;
};

// One kernel workspace bound to (n, c, w, m); duals and s vary per call.
class GibbsImplBase {
 public:
  virtual ~GibbsImplBase() = default;
  virtual void setTable(size_t max_table_bytes, int every, int force_every) = 0;
  virtual int forward(const double *pi, double s, GibbsStats &out) = 0;   // returns a kern::Status
  virtual int marginals(double *Ea, double *EaCost) = 0;
  virtual int sample(int nsamp, uint64_t seed, int32_t *x) = 0;            // nsamp x n counts
};
std::unique_ptr<GibbsImplBase> makeGibbsSmall(int n, int64_t c, const int64_t *w, const int64_t *m);
std::unique_ptr<GibbsImplBase> makeGibbsLarge(int n, int64_t c, const int64_t *w, const int64_t *m);

}  // namespace lbp::kern
