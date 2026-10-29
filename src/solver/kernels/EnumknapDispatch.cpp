// EnumknapDispatch.cpp — compiled twice (-DKS_SMALL / -DKS_LARGE); see Kernels.h.
#include <stddef.h>
#include <stdint.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "KsNamespace.h"
KS_NAMESPACE_BEGIN
#include "enumknap.h"
KS_NAMESPACE_END

#include "lbp/KernelCheck.h"
#include "lbp/Kernels.h"

namespace lbp::kern {
using namespace KS_NAMESPACE;
namespace {

struct WsDeleter {
  void operator()(enumknap_workspace *w) const { KS_SYM(enumknap_workspace_free)(w); }
};
struct Cache {
  std::unique_ptr<enumknap_workspace, WsDeleter> ws;
  std::vector<enumknap_item> items;
  std::vector<enumknap_term> terms;
};
Cache &cache() {
  thread_local Cache c;
  return c;
}

struct Ctx {
  int n;
  int64_t c;
  const int64_t *p, *w, *m;
  const std::vector<EnumTerm> *terms;
  const EnumEmit *emit;
  bool check;
  std::vector<int64_t> dense, cnt64;
};

// every emitted pattern of a sampled call is validated (bounds, capacity,
// value p·x + term values, hard rules)
void validate(const Ctx &C, int32_t nnz, const int32_t *idx, const int64_t *cnt, int64_t value) {
  std::vector<int64_t> x(static_cast<size_t>(C.n), 0);
  for (int32_t q = 0; q < nnz; ++q) x[static_cast<size_t>(idx[q])] = cnt[q];
  check::pattern("enumknap", C.n, C.c, C.w, C.m, nullptr, x.data(), nullptr, 0);
  __extension__ __int128 v = 0;
  for (int i = 0; i < C.n; ++i) v += (__int128) x[static_cast<size_t>(i)] * C.p[i];
  for (const EnumTerm &T : *C.terms) {
    const bool hi = x[static_cast<size_t>(T.i)] >= (T.kind == kEnumCount ? T.k : 1);
    const bool hj = T.kind == kEnumCount || x[static_cast<size_t>(T.j)] >= 1;
    bool bad = false;
    if (T.kind == kEnumPair || T.kind == kEnumCount) { if (hi && hj) v += T.v; }
    else if (T.kind == kEnumApart) bad = hi && hj;
    else bad = hi != (x[static_cast<size_t>(T.j)] >= 1);
    if (bad) {
      std::fprintf(stderr, "FATAL kernel result check (enumknap): pattern breaks a rule (%d, %d)\n", T.i, T.j);
      std::abort();
    }
  }
  if (v != value) {
    std::fprintf(stderr, "FATAL kernel result check (enumknap): value %lld reported %lld\n", (long long) v, (long long) value);
    std::abort();
  }
}

int emitC(void *ctx, int32_t nnz, const int32_t *idx, const btype *cnt, stype value) {
  Ctx &C = *static_cast<Ctx *>(ctx);
  C.cnt64.resize(static_cast<size_t>(nnz));
  for (int32_t q = 0; q < nnz; ++q) C.cnt64[static_cast<size_t>(q)] = cnt[q];
  if (C.check) validate(C, nnz, idx, C.cnt64.data(), static_cast<int64_t>(value));
  return (*C.emit)(nnz, idx, C.cnt64.data(), static_cast<int64_t>(value)) ? 0 : 1;
}

}  // namespace

void LBP_KFN(enumknapSolve)(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, const std::vector<EnumTerm> &terms,
                               int64_t thr, int64_t maxPatterns, const Limits &lim, const EnumEmit &emit, EnumOut &out) {
  out = EnumOut();
  if (n < 0 || c < 0) { out.status = kBadInput; return; }
  if (c > static_cast<int64_t>(KS_ITYPE_MAX)) { out.status = kOverflow; return; }
  for (int i = 0; i < n; ++i)
    if (w[i] > static_cast<int64_t>(KS_ITYPE_MAX) || (sizeof(btype) < 8 && m[i] > INT32_MAX)) { out.status = kOverflow; return; }
  Cache &k = cache();
  if (!k.ws) k.ws.reset(KS_SYM(enumknap_workspace_alloc)(n, static_cast<int32_t>(terms.size())));
  if (!k.ws) { out.status = kNoMem; return; }
  k.items.resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) k.items[static_cast<size_t>(i)] = {static_cast<ptype>(p[i]), static_cast<itype>(w[i]), static_cast<btype>(m[i])};
  k.terms.resize(terms.size());
  for (size_t q = 0; q < terms.size(); ++q) {
    const EnumTerm &T = terms[q];
    if (sizeof(btype) < 8 && T.k > INT32_MAX) { out.status = kOverflow; return; }
    k.terms[q] = {T.kind, T.i, T.kind == kEnumCount ? T.i : T.j, static_cast<btype>(T.k), static_cast<ptype>(T.v)};
  }
  Ctx C{n, c, p, w, m, &terms, &emit, check::sample(), {}, {}};
  enumknap_problem P{n, static_cast<itype>(c), k.items.data(), static_cast<int32_t>(k.terms.size()), k.terms.data(), static_cast<stype>(thr),
                     maxPatterns, emitC, &C};
  ks_limits L{lim.max_nodes, lim.max_seconds};
  enumknap_result r;
  KS_SYM(enumknap_solve)(&P, k.ws.get(), &L, &r);
  out.status = r.status;
  out.count = r.count;
  out.nodes = r.nodes;
  out.capped = r.capped != 0;
  out.stopped = r.stopped != 0;
  out.limit = r.limit != 0;
  out.dp = r.dp != 0;
}

}  // namespace lbp::kern
