/* graphknap.h — reduced-cost arc fixing on the layered knapsack graph
 * * New code (not derived from an inherited source).
 *
 * Graph. Vertices (i, u), i = 0..n (layers; layer i is entered before type i is decided),
 * u = 0..c (load). For type i with cap m_i, the arcs of layer i are
 * (i, u) -> (i + 1, u + k w_i), k = 0..m_i, u + k w_i <= c
 * (k = 0: the skip arc; k >= 1: k copies of type i, profit k p_i). Source (0, 0); every
 * (n, u) joins the terminal. Every pattern x (0 <= x_i <= m_i, w·x <= c) is exactly one
 * source-terminal path, arcs (i, Σ_{j<i} x_j w_j, x_i).
 *
 * Keep test (one call = one member π of the set Π of):
 * GRAPHKNAP_VALUE keep e = (v, v') iff F(v) + p_e + B(v') >= thr, F / B the largest path
 * values source -> v / v' -> terminal over the current graph (* the driver passes p_i = floor(2^30 π_i) and thr = 2^30 (1 - β) - N_max);
 * GRAPHKNAP_LOAD keep e iff some source-terminal path through e has load >= thr
 * (σ-mode: π = w / M1, thr = M1 - σ); two bitset passes,
 * profits are ignored.
 * The kept set is exactly the union of the paths of the current graph that pass the test.
 * reuse = 1 filters the graph kept by the previous call on the same workspace (the
 * intersection over Π, members in order); reuse = 0 starts from the full graph.
 *
 * Compression (compress = 1): vertices without a kept item arc are dropped and chains of
 * kept skip arcs merged: the compressed vertices are the source, the endpoints of the
 * kept item arcs and the terminal (ids in topological order, source 0, terminal last);
 * arcs are the kept item arcs (type i, k copies) and merged skip arcs (type -1, k = 0)
 * between consecutive compressed vertices of one load whose skip chain is kept, and from
 * the last one of a load to the terminal. Its source-terminal paths are exactly the
 * source-terminal paths of the layered graph that use kept arcs only (a superset of the
 * paths that pass the test: two kept arcs may be kept by different paths;
 * needs only that every passing path is there). Every compressed arc lies on such a path.
 *
 * Memory: the arc mask (Σ_i (m_i + 1)(c + 1) bits), F ((n + 1)(c + 1) stype, value mode)
 * or the reachability bitsets ((n + 1)(c + 1) bits, load mode), O(c) rows and the
 * compressed arcs. An estimate above mem_bytes (0 = 8 GiB) returns KS_LIMIT with
 * capped = 1 before anything is allocated (the compressed arcs are counted as they
 * grow). Integer profits only; no global state (one workspace per thread).
 */
#ifndef KS_GRAPHKNAP_H
#define KS_GRAPHKNAP_H

#include "kstypes.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { GRAPHKNAP_VALUE = 0, GRAPHKNAP_LOAD = 1 };

typedef struct { itype w; btype m; ptype p; } graphknap_item;     /* index = layer */

typedef struct {
  int32_t n; itype c; const graphknap_item *items;
  int32_t mode;              /* GRAPHKNAP_VALUE | GRAPHKNAP_LOAD                              */
  stype thr;
  int32_t reuse;             /* 1: filter the workspace's current graph (same n, c, w, m)      */
  int32_t compress;          /* 1: fill the compressed graph of the result                     */
  int64_t mem_bytes;         /* 0 = 8 GiB                                                      */
} graphknap_problem;

typedef struct { int32_t tail, head, type; btype k; } graphknap_arc;   /* type -1: skip / terminal arc */

typedef struct {
  ks_status status;          /* KS_OK; KS_LIMIT: capped (memory) or limit (time); the graph is then invalid */
  int64_t arcs_full;         /* arcs of the full graph (item + skip)                          */
  int64_t item_arcs;         /* kept item arcs (k >= 1)                                       */
  int64_t skip_arcs;         /* kept skip arcs                                                */
  int64_t vertices;          /* compressed vertices (source and terminal included)            */
  int64_t carcs;             /* compressed arcs                                               */
  const graphknap_arc *arc;  /* the compressed arcs (carcs), valid until the next call         */
  stype best;                /* value mode: largest path value; load mode: largest load (-1: no path) */
  int32_t capped, limit;
  size_t mem;                /* bytes held by the workspace                                   */
} graphknap_result;

typedef struct graphknap_workspace graphknap_workspace;           /* opaque */

graphknap_workspace *KS_SYM(graphknap_workspace_alloc)(void);
void                 KS_SYM(graphknap_workspace_free)(graphknap_workspace *);

/* KS_BADINPUT: n < 0, c < 0, w_i <= 0, m_i < 0, p_i < 0 (value mode), reuse without a
   matching graph; KS_OVERFLOW: m_i p_i or a path value does not fit stype. */
ks_status KS_SYM(graphknap_solve)(const graphknap_problem *, graphknap_workspace *, const ks_limits *, graphknap_result *);

/* the current graph keeps arc (i, u, k) (tests; 0 when out of range) */
int KS_SYM(graphknap_kept)(const graphknap_workspace *, int32_t i, int64_t u, int64_t k);

#ifdef __cplusplus
}
#endif
#endif /* KS_GRAPHKNAP_H */
