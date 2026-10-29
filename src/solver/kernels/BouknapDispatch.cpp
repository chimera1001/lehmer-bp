// BouknapDispatch.cpp — compiled twice (-DKS_SMALL / -DKS_LARGE); see Kernels.h.
#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <vector>

#include "KsNamespace.h"
KS_NAMESPACE_BEGIN
#include "bouknap.h"
KS_NAMESPACE_END

#include "lbp/KernelCheck.h"
#include "lbp/Kernels.h"

namespace lbp::kern {
using namespace KS_NAMESPACE;
namespace {

struct WsDeleter {
  void operator()(bouknap_workspace *w) const { KS_SYM(bouknap_workspace_free)(w); }
};

struct Cache {
  std::unique_ptr<bouknap_workspace, WsDeleter> ws;
  int32_t nmax = -1;
  std::vector<bouknap_item> items;
  std::vector<btype> kbx;
  std::vector<stype> kbz;
};

Cache &cache() {
  thread_local Cache c;
  return c;
}

struct HarvestCtx {
  const HarvestFn *fn;
  int n;
  std::vector<int64_t> x;
};

void harvestTrampoline(void *ctx, const btype *x, stype z) {
  auto *h = static_cast<HarvestCtx *>(ctx);
  for (int i = 0; i < h->n; ++i) h->x[static_cast<size_t>(i)] = static_cast<int64_t>(x[i]);
  (*h->fn)(h->x.data(), static_cast<int64_t>(z));
}

}  // namespace

void LBP_KFN(bouknapSolve)(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m,
                              int64_t lb, int64_t ub, bool split, int kbest, const Limits &lim,
                              BouknapOut &out, const HarvestFn *harvest) {
  out = BouknapOut();
  if (n < 0 || c < 0) { out.status = kBadInput; return; }
  if (c > static_cast<int64_t>(KS_ITYPE_MAX)) { out.status = kOverflow; return; }
  for (int i = 0; i < n; ++i)
    if (w[i] > static_cast<int64_t>(KS_ITYPE_MAX) || m[i] > static_cast<int64_t>(INT64_MAX >> 1) ||
        (sizeof(btype) < 8 && m[i] > INT32_MAX)) { out.status = kOverflow; return; }
  Cache &k = cache();
  if (k.nmax < n) {
    k.ws.reset(KS_SYM(bouknap_workspace_alloc)(n, static_cast<itype>(c)));
    if (!k.ws) { out.status = kNoMem; return; }
    k.nmax = n;
  }
  k.items.resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    k.items[i].p = static_cast<ptype>(p[i]);
    k.items[i].w = static_cast<itype>(w[i]);
    k.items[i].m = static_cast<btype>(m[i]);
    k.items[i].x = 0;
    k.items[i].id = i;
  }
  if (kbest > 0) {
    k.kbx.assign(static_cast<size_t>(kbest) * static_cast<size_t>(n > 0 ? n : 1), 0);
    k.kbz.assign(static_cast<size_t>(kbest), 0);
  }
  KS_SYM(bouknap_workspace_set_membudget)(k.ws.get(), lim.kbest_mem_bytes);
  bouknap_problem P{n, static_cast<itype>(c), k.items.data()};
  ks_limits L{lim.max_nodes, lim.max_seconds};
  bouknap_result r;
  HarvestCtx hc{harvest, n, std::vector<int64_t>(static_cast<size_t>(n > 0 ? n : 1))};
  KS_SYM(bouknap_workspace_set_incumbent_cb)(k.ws.get(), harvest && split ? harvestTrampoline : nullptr, &hc);
  if (split)
    KS_SYM(bouknap_solve_split)(&P, k.ws.get(), lb, ub, 0, kbest, kbest > 0 ? k.kbx.data() : nullptr,
                                kbest > 0 ? k.kbz.data() : nullptr, &L, &r);
  else
    KS_SYM(bouknap_solve)(&P, k.ws.get(), lb, ub, 0, kbest, kbest > 0 ? k.kbx.data() : nullptr,
                          kbest > 0 ? k.kbz.data() : nullptr, &L, &r);
  KS_SYM(bouknap_workspace_set_incumbent_cb)(k.ws.get(), nullptr, nullptr);
  out.status = r.status;
  out.z = r.z;
  out.nodes = r.nodes;
  out.xvalid = r.xvalid != 0;
  out.x.resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) out.x[i] = k.items[i].x;
  out.nbest = r.nbest;
  for (int j = 0; j < r.nbest; ++j) {
    out.kbz.push_back(k.kbz[j]);
    for (int i = 0; i < n; ++i) out.kbx.push_back(k.kbx[static_cast<size_t>(j) * n + i]);
  }
  out.states_max = r.stats.states_max;
  out.knodes = r.stats.knodes;
  out.coresize = r.stats.coresize;
  out.rounds = r.stats.rounds;
  out.memstop = r.stats.memstop;
  out.split_items = r.stats.split_items;
  out.simpreduced = r.stats.simpreduced;
  out.pitested = r.stats.pitested;
  out.pikill = r.stats.pikill;
  // validate what the driver consumes
  if (check::sample()) {
    if (out.xvalid) check::pattern(split ? "bouknap_split" : "bouknap", n, c, w, m, nullptr, out.x.data(), p, out.z);
    for (int j = 0; j < out.nbest; ++j)
      check::pattern("bouknap kbest", n, c, w, m, nullptr, out.kbx.data() + static_cast<size_t>(j) * n, p, out.kbz[j]);
  }
}

}  // namespace lbp::kern
