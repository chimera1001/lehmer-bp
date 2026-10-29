/* enumknap.h — enumeration of every bounded-knapsack pattern above a value threshold
 * * New code (not derived from an inherited source).
 *
 * E = { x: 0 <= x_i <= m_i integer, w·x <= c, x != 0, hard rules hold, value(x) >= thr }
 * value(x) = p·x + Σ_{terms t hit by x} v_t
 *
 * Terms (node branching rows):
 * ENUMKNAP_PAIR +v when x_i >= 1 and x_j >= 1 (pair-row dual)
 * ENUMKNAP_COUNT +v when x_i >= k (count-row dual, k >= 1)
 * ENUMKNAP_APART x_i >= 1 and x_j >= 1 is not allowed (Ryan-Foster apart)
 * ENUMKNAP_TOGETHER (x_i >= 1) != (x_j >= 1) is not allowed (Ryan-Foster together)
 *
 * Depth-first search over the types in non-increasing p/w order (types with p <= 0
 * last), counts from the largest down; a subtree is cut when its bound
 * "value so far + Σ_{unresolved terms} max(v, 0) + bound of the remaining types at the
 * remaining capacity" is below thr. The bound of the remaining types is the exact
 * bounded-knapsack value F_t(r) (capacity-indexed DP over the positions, built once per
 * call, when (n + 1)(c + 1) <= dp_cells) or else their Dantzig bound (*). With near-equal ratios p/w (pricing at an optimal dual) the Dantzig bound
 * is close to 1 for almost every partial pattern and the search explores far more than
 * |E| nodes; the DP bound is attained by some completion, so every explored subtree
 * without terms holds a pattern of E. The bound dominates every
 * completion, so every pattern of E is reached. Each pattern is passed
 * to the caller's emit callback (sparse: types with x_i > 0, ascending type index)
 * with its value; the order is deterministic.
 *
 * Integer profits and weights only; the Dantzig products are
 * exact in __int128; no global state (reentrant, one workspace per thread).
 */
#ifndef KS_ENUMKNAP_H
#define KS_ENUMKNAP_H

#include "kstypes.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { ENUMKNAP_PAIR = 0, ENUMKNAP_COUNT = 1, ENUMKNAP_APART = 2, ENUMKNAP_TOGETHER = 3 };

typedef struct { ptype p; itype w; btype m; } enumknap_item;          /* index = type id */
typedef struct { int32_t kind; int32_t i, j; btype k; ptype v; } enumknap_term;

/* returns nonzero to stop the enumeration (status KS_LIMIT, stopped = 1) */
typedef int (*enumknap_emit)(void *ctx, int32_t nnz, const int32_t *idx, const btype *cnt, stype value);

typedef struct {
  int32_t n; itype c; const enumknap_item *items;
  int32_t nterms; const enumknap_term *terms;
  stype thr;                 /* collect every pattern with value >= thr                 */
  int64_t max_patterns;      /* > 0: stop with KS_LIMIT (capped = 1) at pattern max + 1  */
  enumknap_emit emit; void *ctx;
  int64_t dp_cells;          /* DP bound when (n + 1)(c + 1) <= dp_cells; 0 = default 2^23; < 0: Dantzig only */
} enumknap_problem;

typedef struct {
  ks_status status;          /* KS_OK: E complete; KS_LIMIT: cap, limit or emit stop    */
  int64_t count;             /* patterns emitted                                        */
  uint64_t nodes;            /* search nodes (count choices tried)                      */
  int32_t capped;            /* max_patterns exceeded                                   */
  int32_t stopped;           /* the callback asked to stop                              */
  int32_t limit;             /* max_nodes / max_seconds reached                         */
  int32_t dp;                /* 1: the DP bound was used, 0: Dantzig                    */
} enumknap_result;

typedef struct enumknap_workspace enumknap_workspace;   /* opaque */

enumknap_workspace *KS_SYM(enumknap_workspace_alloc)(int32_t n_max, int32_t nterms_max);
void                KS_SYM(enumknap_workspace_free)(enumknap_workspace *);

/* KS_BADINPUT: n < 0, c < 0, w_i <= 0, m_i < 0, a term with a bad index / k < 1;
   KS_OVERFLOW: Σ |p_i| m_i + Σ |v_t| does not fit stype; KS_NOMEM. */
ks_status KS_SYM(enumknap_solve)(const enumknap_problem *, enumknap_workspace *, const ks_limits *, enumknap_result *);

#ifdef __cplusplus
}
#endif
#endif /* KS_ENUMKNAP_H */
