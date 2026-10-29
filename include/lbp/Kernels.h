// Kernels.h — configuration-independent access to the knapsack kernels.
//
// kstypes.h allows one configuration per translation unit, so each wrapper
// (kernels/*Dispatch.cpp) is compiled twice, once with -DKS_SMALL and once
// with -DKS_LARGE, defining the ...Small / ...Large functions declared here.
// Inputs are int64; a wrapper returns KS_OVERFLOW (3) when they do not fit
// its configuration. Workspaces are cached per thread (thread_local).
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

namespace lbp::kern {

enum Status { kOk = 0, kInfeasible = 1, kLimit = 2, kOverflow = 3, kBadInput = 4, kNoMem = 5 };

struct ComboStats {
  uint64_t states_max = 0, knodes = 0;
  int32_t coresize = 0, relaxations = 0, relfeasible = 0, heuristics = 0, rudidiv = 0, levels = 0, memstop = 0;
  int64_t simpreduced = 0;
};

struct ComboOut {
  int status = kBadInput;
  int64_t z = 0;
  uint64_t nodes = 0;
  bool xvalid = false;
  std::vector<int8_t> x;          // n
  int nbest = 0;
  std::vector<int64_t> kbz;       // nbest
  std::vector<int8_t> kbx;        // nbest * n
  ComboStats stats;
};

struct Limits {
  uint64_t max_nodes = 0;
  double max_seconds = 0;
  // state memory budget of combo/bouknap, K-best and plain mode
  // (0 = kernel default, 2 GiB); a plain run over budget returns kLimit, no x
  size_t kbest_mem_bytes = 0;
};

// 0/1 knapsack by combo (see kernels/combo/combo.h for lb/ub/relx/kbest).
void comboSolveSmall(int n, int64_t c, const int64_t *p, const int64_t *w, int64_t lb, int64_t ub,
                     bool relx, int kbest, const Limits &lim, ComboOut &out);
void comboSolveLarge(int n, int64_t c, const int64_t *p, const int64_t *w, int64_t lb, int64_t ub,
                     bool relx, int kbest, const Limits &lim, ComboOut &out);

struct BouknapOut {
  int status = kBadInput;
  int64_t z = 0;
  uint64_t nodes = 0;
  bool xvalid = false;
  std::vector<int64_t> x;         // n
  int nbest = 0;
  std::vector<int64_t> kbz;
  std::vector<int64_t> kbx;       // nbest * n
  uint64_t states_max = 0, knodes = 0;
  int32_t coresize = 0, rounds = 0, memstop = 0, split_items = 0;
  int64_t simpreduced = 0, pitested = 0, pikill = 0;
};

// Bounded knapsack by bouknap (split = binary splitting + combo, kbest <= 1).
// harvest: called with (x over the n types, p·x) for every
// improving incumbent of combo on the split instance.
using HarvestFn = std::function<void(const int64_t *x, int64_t z)>;
void bouknapSolveSmall(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m,
                       int64_t lb, int64_t ub, bool split, int kbest, const Limits &lim, BouknapOut &out,
                       const HarvestFn *harvest = nullptr);
void bouknapSolveLarge(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m,
                       int64_t lb, int64_t ub, bool split, int kbest, const Limits &lim, BouknapOut &out,
                       const HarvestFn *harvest = nullptr);

struct FknapOut {
  int status = kBadInput;
  int64_t z = 0;
  uint64_t nodes = 0;
  bool xvalid = false;
  std::vector<int64_t> x;         // n
  int nbest = 0;
  std::vector<int64_t> kbz;
  std::vector<int64_t> kbx;       // nbest * n
  int32_t K = 0, bb = 0, reran = 0, memstop = 0, forbidden_hit = 0;
  uint64_t states_max = 0;
};

// Forbidden-aware bounded knapsack: best pattern(s) not equal to any of the
// nforbid rows of `forbid` (nforbid x n). kbest = 0: best only; >= 1: K-best list.
// lim.kbest_mem_bytes is the state budget (0 = 2 GiB).
void fknapSolveSmall(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, int nforbid,
                     const int64_t *forbid, int kbest, const Limits &lim, FknapOut &out);
void fknapSolveLarge(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, int nforbid,
                     const int64_t *forbid, int kbest, const Limits &lim, FknapOut &out);
// fknap's branch-and-bound that rejects forbidden leaves (for |F| > 64; A6 arm "bb")
void fknapBbSmall(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, int nforbid,
                  const int64_t *forbid, const Limits &lim, FknapOut &out);
void fknapBbLarge(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, int nforbid,
                  const int64_t *forbid, const Limits &lim, FknapOut &out);

// Suddency knapsack (double profits, heuristics/bounds only): best pattern at
// capacity c under (profit, load, lex) order. Returns a Status.
int ssknapSolveSmall(int n, int64_t c, const int64_t *w, const int64_t *m, const double *p,
                     int64_t *x, double *z, int64_t *load);
int ssknapSolveLarge(int n, int64_t c, const int64_t *w, const int64_t *m, const double *p,
                     int64_t *x, double *z, int64_t *load);

// SS-1 by bitsets: max-load pattern, ties by the lex-larger weight sequence.
int ssknapSubsetSumBestSmall(int n, int64_t c, const int64_t *w, const int64_t *m, int64_t *x, int64_t *load);
int ssknapSubsetSumBestLarge(int n, int64_t c, const int64_t *w, const int64_t *m, int64_t *x, int64_t *load);

// Enumeration of every bounded-knapsack pattern with value >= thr (the
// enumeration finish; kernels/enumknap). value(x) = p·x + Σ term values; terms: kEnumPair (+v if
// x_i, x_j >= 1), kEnumCount (+v if x_i >= k), kEnumApart / kEnumTogether (Ryan-Foster rules).
// emit(nnz, idx (ascending), counts, value) returns false to stop. maxPatterns > 0: stop with
// kLimit and capped at pattern maxPatterns + 1. Every emitted pattern of a sampled call is
// validated.
enum EnumKind { kEnumPair = 0, kEnumCount = 1, kEnumApart = 2, kEnumTogether = 3 };
struct EnumTerm {
  int kind = kEnumPair;
  int i = 0, j = 0;
  int64_t k = 1;
  int64_t v = 0;
};
struct EnumOut {
  int status = kBadInput;
  int64_t count = 0;
  uint64_t nodes = 0;
  bool capped = false, stopped = false, limit = false, dp = false;
};
using EnumEmit = std::function<bool(int nnz, const int32_t *idx, const int64_t *cnt, int64_t value)>;
void enumknapSolveSmall(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, const std::vector<EnumTerm> &terms,
                        int64_t thr, int64_t maxPatterns, const Limits &lim, const EnumEmit &emit, EnumOut &out);
void enumknapSolveLarge(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, const std::vector<EnumTerm> &terms,
                        int64_t thr, int64_t maxPatterns, const Limits &lim, const EnumEmit &emit, EnumOut &out);

// Reduced-cost arc fixing on the layered knapsack graph (kernels/graphknap): arcs
// (i, u) -> (i + 1, u + k w_i), k = 0..m_i. kGraphValue keeps an arc iff the best path through it has value >= thr
// (integer profits p); kGraphLoad iff some path through it has load >= thr (σ-mode). reuse filters the graph kept by the
// previous call of this thread (same configuration, same n, c, w, m: the intersection over Π). compress fills `arcs`
// (compressed graph, vertex ids topological, source 0, terminal vertices - 1; type -1 = merged skip / terminal arc).
// status kLimit: capped (memory > memBytes, 0 = 8 GiB) or limit (time). Sampled calls validate the arcs.
enum GraphMode { kGraphValue = 0, kGraphLoad = 1 };
struct GraphItem { int64_t w = 0, m = 0, p = 0; };
struct GraphArc { int32_t tail = 0, head = 0, type = -1; int64_t k = 0; };
struct GraphOut {
  int status = kBadInput;
  int64_t arcs_full = 0, item_arcs = 0, skip_arcs = 0, vertices = 0, best = -1;
  bool capped = false, limit = false;
  size_t mem = 0;
  std::vector<GraphArc> arcs;
};
void graphknapSolveSmall(int n, int64_t c, const GraphItem *items, int mode, int64_t thr, bool reuse, bool compress, int64_t memBytes,
                         const Limits &lim, GraphOut &out);
void graphknapSolveLarge(int n, int64_t c, const GraphItem *items, int mode, int64_t thr, bool reuse, bool compress, int64_t memBytes,
                         const Limits &lim, GraphOut &out);
// the thread's current graph keeps arc (i, u, k) (tests)
bool graphknapKeptSmall(int i, int64_t u, int64_t k);
bool graphknapKeptLarge(int i, int64_t u, int64_t k);

// Whether the inputs fit the KS_SMALL types (weights and capacity int32).
bool fitsSmall(int n, int64_t c, const int64_t *w);

}  // namespace lbp::kern
