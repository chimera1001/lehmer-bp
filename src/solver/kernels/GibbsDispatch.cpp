// GibbsDispatch.cpp — compiled twice (-DKS_SMALL / -DKS_LARGE); see Gibbs.h.
#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <memory>
#include <vector>

#include "KsNamespace.h"
KS_NAMESPACE_BEGIN
#include "gibbsknap.h"
KS_NAMESPACE_END

#include "lbp/Gibbs.h"
#include "lbp/Kernels.h"

namespace lbp::kern {
using namespace KS_NAMESPACE;

struct LBP_KFN(GibbsImpl) : GibbsImplBase {
  struct WsDeleter { void operator()(gibbs_workspace *w) const { KS_SYM(gibbs_workspace_free)(w); } };
  std::unique_ptr<gibbs_workspace, WsDeleter> ws;
  std::vector<gibbs_item> items;
  std::vector<btype> xs;
  int n = 0;
  int64_t c = 0;

  LBP_KFN(GibbsImpl)(int n_, int64_t c_, const int64_t *w, const int64_t *m) : n(n_), c(c_) {
    ws.reset(KS_SYM(gibbs_workspace_alloc)(n, static_cast<itype>(c)));
    items.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      items[i].w = static_cast<itype>(w[i]);
      items[i].m = static_cast<btype>(m[i]);
      items[i].p = 0;
      items[i].id = i;
    }
  }
  void setTable(size_t bytes, int every, int force) override { KS_SYM(gibbs_set_table)(ws.get(), bytes, every, force); }
  int forward(const double *pi, double s, GibbsStats &out) override {
    for (int i = 0; i < n; ++i) items[i].p = pi[i];
    gibbs_problem P{n, static_cast<itype>(c), items.data()};
    gibbs_stats st;
    ks_status r = KS_SYM(gibbs_forward)(&P, s, ws.get(), &st);
    out.logPhi = st.logPhi; out.logPhiCost = st.logPhiCost; out.nuBar = st.nuBar; out.entropy = st.entropy;
    out.meanValue = st.meanValue; out.varValue = st.varValue; out.logZall = st.logZall; out.ops = st.ops;
    out.checkpoint = st.checkpoint;
    return r;
  }
  int marginals(double *Ea, double *EaCost) override { return KS_SYM(gibbs_marginals)(ws.get(), Ea, EaCost); }
  int sample(int nsamp, uint64_t seed, int32_t *x) override {
    xs.resize(static_cast<size_t>(nsamp) * static_cast<size_t>(n) + 1);
    ks_status r = KS_SYM(gibbs_sample)(ws.get(), nsamp, seed, xs.data());
    for (size_t q = 0; q < static_cast<size_t>(nsamp) * static_cast<size_t>(n); ++q) x[q] = static_cast<int32_t>(xs[q]);
    return r;
  }
};

std::unique_ptr<GibbsImplBase> LBP_KFN(makeGibbs)(int n, int64_t c, const int64_t *w, const int64_t *m) {
  return std::make_unique<LBP_KFN(GibbsImpl)>(n, c, w, m);
}

}  // namespace lbp::kern
