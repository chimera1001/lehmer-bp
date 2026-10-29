// ComboDispatch.cpp — compiled twice (-DKS_SMALL / -DKS_LARGE); see Kernels.h.
#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "KsNamespace.h"
KS_NAMESPACE_BEGIN
#include "combo.h"
KS_NAMESPACE_END

#include "lbp/KernelCheck.h"
#include "lbp/Kernels.h"

namespace lbp::kern {
using namespace KS_NAMESPACE;
namespace {

struct WsDeleter {
  void operator()(combo_workspace *w) const { KS_SYM(combo_workspace_free)(w); }
};

struct Cache {
  std::unique_ptr<combo_workspace, WsDeleter> ws;
  int32_t nmax = -1;
  std::vector<combo_item> items;
  std::vector<btype> kbx;
  std::vector<stype> kbz;
};

Cache &cache() {
  thread_local Cache c;
  return c;
}

}  // namespace

void LBP_KFN(comboSolve)(int n, int64_t c, const int64_t *p, const int64_t *w, int64_t lb,
                            int64_t ub, bool relx, int kbest, const Limits &lim, ComboOut &out) {
  out = ComboOut();
  if (n < 0 || c < 0 || c > static_cast<int64_t>(KS_ITYPE_MAX)) {
    out.status = c > static_cast<int64_t>(KS_ITYPE_MAX) ? kOverflow : kBadInput;
    return;
  }
  for (int i = 0; i < n; ++i)
    if (w[i] > static_cast<int64_t>(KS_ITYPE_MAX)) { out.status = kOverflow; return; }
  Cache &k = cache();
  if (k.nmax < n) {
    k.ws.reset(KS_SYM(combo_workspace_alloc)(n, static_cast<itype>(c)));
    if (!k.ws) { out.status = kNoMem; return; }
    k.nmax = n;
  }
  k.items.resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    k.items[i].p = static_cast<ptype>(p[i]);
    k.items[i].w = static_cast<itype>(w[i]);
    k.items[i].x = 0;
    k.items[i].id = i;
  }
  if (kbest > 0) {
    k.kbx.assign(static_cast<size_t>(kbest) * static_cast<size_t>(n > 0 ? n : 1), 0);
    k.kbz.assign(static_cast<size_t>(kbest), 0);
  }
  KS_SYM(combo_workspace_set_membudget)(k.ws.get(), lim.kbest_mem_bytes);
  combo_problem P{n, static_cast<itype>(c), k.items.data()};
  ks_limits L{lim.max_nodes, lim.max_seconds};
  combo_result r;
  KS_SYM(combo_solve)(&P, k.ws.get(), lb, ub, relx ? 1 : 0, kbest, kbest > 0 ? k.kbx.data() : nullptr,
                      kbest > 0 ? k.kbz.data() : nullptr, &L, &r);
  out.status = r.status;
  out.z = r.z;
  out.nodes = r.nodes;
  out.xvalid = r.xvalid != 0;
  out.x.resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) out.x[i] = static_cast<int8_t>(k.items[i].x);
  out.nbest = r.nbest;
  for (int j = 0; j < r.nbest; ++j) {
    out.kbz.push_back(k.kbz[j]);
    for (int i = 0; i < n; ++i) out.kbx.push_back(static_cast<int8_t>(k.kbx[static_cast<size_t>(j) * n + i]));
  }
  out.stats.states_max = r.stats.states_max;
  out.stats.knodes = r.stats.knodes;
  out.stats.coresize = r.stats.coresize;
  out.stats.relaxations = r.stats.relaxations;
  out.stats.relfeasible = r.stats.relfeasible;
  out.stats.heuristics = r.stats.heuristics;
  out.stats.rudidiv = r.stats.rudidiv;
  out.stats.levels = r.stats.levels;
  out.stats.memstop = r.stats.memstop;
  // validate what the driver consumes
  if (check::sample()) {
    if (out.xvalid) check::pattern("combo", n, c, w, nullptr, out.x.data(), nullptr, p, out.z);
    for (int j = 0; j < out.nbest; ++j)
      check::pattern("combo kbest", n, c, w, nullptr, out.kbx.data() + static_cast<size_t>(j) * n, nullptr, p, out.kbz[j]);
  }
  out.stats.simpreduced = r.stats.simpreduced;
}

#if defined(KS_SMALL)
bool fitsSmall(int n, int64_t c, const int64_t *w) {
  if (c > static_cast<int64_t>(KS_ITYPE_MAX)) return false;
  for (int i = 0; i < n; ++i)
    if (w[i] > static_cast<int64_t>(KS_ITYPE_MAX)) return false;
  return true;
}
#endif

}  // namespace lbp::kern
