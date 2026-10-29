// FknapDispatch.cpp — compiled twice (-DKS_SMALL / -DKS_LARGE); see Kernels.h.
#include <stddef.h>
#include <stdint.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "KsNamespace.h"
KS_NAMESPACE_BEGIN
#include "fknap.h"
KS_NAMESPACE_END

#include "lbp/KernelCheck.h"
#include "lbp/Kernels.h"

namespace lbp::kern {
using namespace KS_NAMESPACE;
namespace {

struct WsDeleter {
  void operator()(fknap_workspace *w) const { KS_SYM(fknap_workspace_free)(w); }
};

struct Cache {
  std::unique_ptr<fknap_workspace, WsDeleter> ws;
  int32_t nmax = -1;
  std::vector<fknap_item> items;
  std::vector<btype> forbid, kbx;
  std::vector<stype> kbz;
};

Cache &cache() {
  thread_local Cache c;
  return c;
}

// plus: a returned pattern must not be forbidden
void checkNotForbidden(int n, int nforbid, const int64_t *forbid, const int64_t *x) {
  for (int r = 0; r < nforbid; ++r) {
    int i = 0;
    while (i < n && forbid[static_cast<size_t>(r) * n + i] == x[i]) ++i;
    if (i == n) {
      std::fprintf(stderr, "FATAL kernel result check (fknap): returned pattern equals forbidden row %d\n", r);
      std::abort();
    }
  }
}

}  // namespace

namespace {
void fknapRun(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, int nforbid, const int64_t *forbid, int kbest,
              const Limits &lim, FknapOut &out, bool bb);
}

void LBP_KFN(fknapSolve)(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, int nforbid,
                            const int64_t *forbid, int kbest, const Limits &lim, FknapOut &out) {
  fknapRun(n, c, p, w, m, nforbid, forbid, kbest, lim, out, false);
}

void LBP_KFN(fknapBb)(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, int nforbid,
                         const int64_t *forbid, const Limits &lim, FknapOut &out) {
  fknapRun(n, c, p, w, m, nforbid, forbid, 0, lim, out, true);
}

namespace {
void fknapRun(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, int nforbid, const int64_t *forbid, int kbest,
              const Limits &lim, FknapOut &out, bool bb) {
  out = FknapOut();
  if (n < 0 || c < 0 || nforbid < 0 || kbest < 0) { out.status = kBadInput; return; }
  if (c > static_cast<int64_t>(KS_ITYPE_MAX)) { out.status = kOverflow; return; }
  for (int i = 0; i < n; ++i)
    if (w[i] > static_cast<int64_t>(KS_ITYPE_MAX) || (sizeof(btype) < 8 && m[i] > INT32_MAX)) { out.status = kOverflow; return; }
  Cache &k = cache();
  if (k.nmax < n) {
    k.ws.reset(KS_SYM(fknap_workspace_alloc)(n, static_cast<itype>(c)));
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
  k.forbid.resize(static_cast<size_t>(nforbid) * static_cast<size_t>(n) + 1);
  for (size_t q = 0; q < static_cast<size_t>(nforbid) * static_cast<size_t>(n); ++q) {
    int64_t v = forbid[q];
    // a count outside the btype range can never be matched by a pattern (counts <= m)
    if (sizeof(btype) < 8 && (v > INT32_MAX || v < INT32_MIN)) v = -1;
    k.forbid[q] = static_cast<btype>(v);
  }
  if (kbest > 0) {
    k.kbx.assign(static_cast<size_t>(kbest) * static_cast<size_t>(n > 0 ? n : 1), 0);
    k.kbz.assign(static_cast<size_t>(kbest), 0);
  }
  KS_SYM(fknap_workspace_set_membudget)(k.ws.get(), lim.kbest_mem_bytes);
  fknap_problem P{n, static_cast<itype>(c), k.items.data(), nforbid, k.forbid.data()};
  ks_limits L{lim.max_nodes, lim.max_seconds};
  fknap_result r;
  int32_t nb = 0;
  if (bb) KS_SYM(fknap_bb)(&P, k.ws.get(), &L, &r);
  else
    KS_SYM(fknap_solve)(&P, k.ws.get(), kbest, kbest > 0 ? k.kbx.data() : nullptr, kbest > 0 ? k.kbz.data() : nullptr,
                        kbest > 0 ? &nb : nullptr, &L, &r);
  out.status = r.status;
  out.z = r.z;
  out.nodes = r.nodes;
  out.xvalid = r.xvalid != 0;
  out.x.resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) out.x[i] = k.items[i].x;
  out.nbest = nb;
  for (int j = 0; j < nb; ++j) {
    out.kbz.push_back(k.kbz[j]);
    for (int i = 0; i < n; ++i) out.kbx.push_back(k.kbx[static_cast<size_t>(j) * n + i]);
  }
  out.K = r.stats.K;
  out.bb = r.stats.bb;
  out.reran = r.stats.reran;
  out.memstop = r.stats.memstop;
  out.states_max = r.stats.states_max;
  out.forbidden_hit = r.stats.forbidden_hit;
  if (check::sample()) {
    if (out.xvalid) {
      check::pattern("fknap", n, c, w, m, nullptr, out.x.data(), p, out.z);
      checkNotForbidden(n, nforbid, forbid, out.x.data());
    }
    for (int j = 0; j < out.nbest; ++j) {
      check::pattern("fknap kbest", n, c, w, m, nullptr, out.kbx.data() + static_cast<size_t>(j) * n, p, out.kbz[j]);
      checkNotForbidden(n, nforbid, forbid, out.kbx.data() + static_cast<size_t>(j) * n);
    }
  }
}

}  // namespace

}  // namespace lbp::kern
