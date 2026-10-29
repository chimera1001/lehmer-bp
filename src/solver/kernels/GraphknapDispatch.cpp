// GraphknapDispatch.cpp — compiled twice (-DKS_SMALL / -DKS_LARGE); see Kernels.h.
#include <stddef.h>
#include <stdint.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "KsNamespace.h"
KS_NAMESPACE_BEGIN
#include "graphknap.h"
KS_NAMESPACE_END

#include "lbp/KernelCheck.h"
#include "lbp/Kernels.h"

namespace lbp::kern {
using namespace KS_NAMESPACE;
namespace {

struct WsDeleter {
  void operator()(graphknap_workspace *w) const { KS_SYM(graphknap_workspace_free)(w); }
};
struct Cache {
  std::unique_ptr<graphknap_workspace, WsDeleter> ws;
  std::vector<graphknap_item> items;
};
Cache &cache() {
  thread_local Cache c;
  return c;
}

}  // namespace

void LBP_KFN(graphknapSolve)(int n, int64_t c, const GraphItem *items, int mode, int64_t thr, bool reuse, bool compress, int64_t memBytes,
                                const Limits &lim, GraphOut &out) {
  out = GraphOut();
  if (n < 0 || c < 0) { out.status = kBadInput; return; }
  if (c > static_cast<int64_t>(KS_ITYPE_MAX)) { out.status = kOverflow; return; }
  for (int i = 0; i < n; ++i)
    if (items[i].w > static_cast<int64_t>(KS_ITYPE_MAX) || (sizeof(btype) < 8 && items[i].m > INT32_MAX)) { out.status = kOverflow; return; }
  Cache &k = cache();
  if (!k.ws) k.ws.reset(KS_SYM(graphknap_workspace_alloc)());
  if (!k.ws) { out.status = kNoMem; return; }
  k.items.resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i)
    k.items[static_cast<size_t>(i)] = {static_cast<itype>(items[i].w), static_cast<btype>(items[i].m), static_cast<ptype>(items[i].p)};
  graphknap_problem P{n, static_cast<itype>(c), k.items.data(), mode == kGraphLoad ? GRAPHKNAP_LOAD : GRAPHKNAP_VALUE, static_cast<stype>(thr),
                      reuse ? 1 : 0, compress ? 1 : 0, memBytes};
  ks_limits L{lim.max_nodes, lim.max_seconds};
  graphknap_result r;
  KS_SYM(graphknap_solve)(&P, k.ws.get(), &L, &r);
  out.status = r.status;
  out.arcs_full = r.arcs_full;
  out.item_arcs = r.item_arcs;
  out.skip_arcs = r.skip_arcs;
  out.vertices = r.vertices;
  out.best = static_cast<int64_t>(r.best);
  out.capped = r.capped != 0;
  out.limit = r.limit != 0;
  out.mem = r.mem;
  if (r.status != KS_OK || !compress) return;
  out.arcs.resize(static_cast<size_t>(r.carcs));
  // the compressed arcs of a sampled call are checked (topological ids, types and counts in range)
  const bool chk = check::sample();
  for (int64_t e = 0; e < r.carcs; ++e) {
    const graphknap_arc &a = r.arc[e];
    out.arcs[static_cast<size_t>(e)] = {a.tail, a.head, a.type, static_cast<int64_t>(a.k)};
    if (chk && (a.tail < 0 || a.head <= a.tail || a.head >= r.vertices || a.type < -1 || a.type >= n ||
                (a.type >= 0 && (a.k < 1 || a.k > items[a.type].m || a.k * items[a.type].w > c)) || (a.type < 0 && a.k != 0))) {
      std::fprintf(stderr, "FATAL kernel result check (graphknap): arc %lld (%d -> %d, type %d, k %lld)\n", (long long) e, a.tail, a.head, a.type,
                   (long long) a.k);
      std::abort();
    }
  }
}

bool LBP_KFN(graphknapKept)(int i, int64_t u, int64_t k) {
  Cache &c = cache();
  return c.ws && KS_SYM(graphknap_kept)(c.ws.get(), i, u, k) != 0;
}

}  // namespace lbp::kern
