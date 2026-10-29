// SsknapDispatch.cpp — compiled twice (-DKS_SMALL / -DKS_LARGE); see Kernels.h.
#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "KsNamespace.h"
KS_NAMESPACE_BEGIN
#include "ssknap.h"
KS_NAMESPACE_END

#include "lbp/KernelCheck.h"
#include "lbp/Kernels.h"

namespace lbp::kern {
using namespace KS_NAMESPACE;
namespace {
struct WsDeleter { void operator()(ssknap_workspace *w) const { KS_SYM(ssknap_workspace_free)(w); } };
struct Cache {
  std::unique_ptr<ssknap_workspace, WsDeleter> ws;
  int32_t nmax = -1;
  std::vector<ssknap_item> items;
  std::vector<btype> x;
};
Cache &cache() { thread_local Cache c; return c; }
}  // namespace

int LBP_KFN(ssknapSolve)(int n, int64_t c, const int64_t *w, const int64_t *m, const double *p,
                            int64_t *x, double *z, int64_t *load) {
  if (n < 0 || c < 0) return kBadInput;
  if (c > static_cast<int64_t>(KS_ITYPE_MAX)) return kOverflow;
  for (int i = 0; i < n; ++i)
    if (w[i] > static_cast<int64_t>(KS_ITYPE_MAX) || (sizeof(btype) < 8 && m[i] > INT32_MAX)) return kOverflow;
  Cache &k = cache();
  if (k.nmax < n) {
    k.ws.reset(KS_SYM(ssknap_workspace_alloc)(n, static_cast<itype>(c)));
    if (!k.ws) return kNoMem;
    k.nmax = n;
  }
  k.items.resize(static_cast<size_t>(n));
  k.x.resize(static_cast<size_t>(n) + 1);
  for (int i = 0; i < n; ++i) {
    k.items[i].w = static_cast<itype>(w[i]);
    k.items[i].m = static_cast<btype>(m[i]);
    k.items[i].p = p[i];
    k.items[i].id = i;
  }
  ssknap_problem P{n, static_cast<itype>(c), k.items.data()};
  itype ld = 0;
  double zz = 0;
  ks_status st = KS_SYM(ssknap_solve)(&P, k.ws.get(), k.x.data(), &zz, &ld);
  if (st != KS_OK) return st;
  for (int i = 0; i < n; ++i) x[i] = k.x[i];
  *z = zz;
  *load = ld;
  if (check::sample()) check::patternD("ssknap", n, c, w, m, x, p, zz);
  return kOk;
}

int LBP_KFN(ssknapSubsetSumBest)(int n, int64_t c, const int64_t *w, const int64_t *m, int64_t *x,
                                    int64_t *load) {
  if (n < 0 || c < 0) return kBadInput;
  if (c > static_cast<int64_t>(KS_ITYPE_MAX)) return kOverflow;
  for (int i = 0; i < n; ++i)
    if (w[i] > static_cast<int64_t>(KS_ITYPE_MAX) || (sizeof(btype) < 8 && m[i] > INT32_MAX)) return kOverflow;
  Cache &k = cache();
  if (k.nmax < n) {
    k.ws.reset(KS_SYM(ssknap_workspace_alloc)(n, static_cast<itype>(c)));
    if (!k.ws) return kNoMem;
    k.nmax = n;
  }
  k.items.resize(static_cast<size_t>(n));
  k.x.resize(static_cast<size_t>(n) + 1);
  for (int i = 0; i < n; ++i) {
    k.items[i].w = static_cast<itype>(w[i]);
    k.items[i].m = static_cast<btype>(m[i]);
    k.items[i].p = static_cast<double>(w[i]);
    k.items[i].id = i;
  }
  ssknap_problem P{n, static_cast<itype>(c), k.items.data()};
  itype ld = 0;
  ks_status st = KS_SYM(ssknap_subsetsum_best)(&P, k.ws.get(), k.x.data(), &ld);
  if (st != KS_OK) return st;
  for (int i = 0; i < n; ++i) x[i] = k.x[i];
  *load = ld;
  // profits = weights, value = load
  if (check::sample()) check::pattern("ssknap_subsetsum", n, c, w, m, nullptr, x, w, ld);
  return kOk;
}

}  // namespace lbp::kern
