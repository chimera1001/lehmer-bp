/* fknap.h — forbidden-aware bounded knapsack. New code (not derived from an inherited source).
 *
 * max p·x s.t. w·x <= c, 0 <= x_i <= m_i integer, x not in F
 *
 * where F is a list of forbidden count vectors (equality as count vectors over
 * the caller's n items). The DP processes item types in non-increasing p/w,
 * each type as binary chunks, keeps per weight up to K best DISTINCT partial
 * patterns, and discards a state only when K kept states of weight <= and
 * profit >= exist (K-dominance), or when its upper bound is below the K-th best
 * profit of the kept states. K = nforbid + max(kbest, 1). See docs/kernels/fknap.md for the
 * correctness argument.
 *
 * Integer profits and weights only; no global state.
 */
#ifndef KS_FKNAP_H
#define KS_FKNAP_H

#include "kstypes.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { ptype p; itype w; btype m; btype x; int32_t id; } fknap_item;
typedef struct {
  int32_t n; itype c; fknap_item *items;
  int32_t nforbid; const btype *forbid;   /* nforbid patterns, each n entries (row-major) */
} fknap_problem;
typedef struct fknap_workspace fknap_workspace;   /* opaque */

typedef struct {
  int32_t  K;            /* states kept per weight                              */
  int32_t  chunks;       /* binary chunks processed (last run)                   */
  int32_t  bb;           /* 1 if the branch-and-bound fallback was used          */
  int32_t  reran;        /* 1 if the run with p <= 0 items included was needed   */
  int32_t  memstop;      /* 1 if the memory budget stopped the search            */
  int32_t  forbidden_hit;/* forbidden patterns met in the final scan            */
  uint64_t states_max;   /* largest state list                                   */
  uint64_t gc;           /* history garbage collections                          */
  uint64_t collisions;   /* equal (weight, profit, hash) pairs compared in full  */
  uint64_t bound_pruned; /* states removed by the upper bound                    */
  uint64_t dom_pruned;   /* candidates removed by K-dominance                    */
} fknap_stats;

typedef struct {
  stype z;               /* value of the best non-forbidden pattern (xvalid)     */
  ks_status status;
  uint64_t nodes;        /* DP states generated (B&B: nodes)                     */
  boolean xvalid;        /* items[].x holds that pattern                          */
  fknap_stats stats;
} fknap_result;

#define FKNAP_DEFAULT_MEMBUDGET ((size_t) 2 << 30)
#define FKNAP_BB_THRESHOLD 64    /* nforbid > this and kbest <= 1: fknap_bb */

fknap_workspace *KS_SYM(fknap_workspace_alloc)(int32_t n_max, itype c_max);
void             KS_SYM(fknap_workspace_free)(fknap_workspace *);
/* memory budget (bytes, 0 = default 2 GiB) for states + histories; over budget
   the call returns KS_LIMIT with xvalid = FALSE, nbest = 0, stats.memstop = 1 */
void             KS_SYM(fknap_workspace_set_membudget)(fknap_workspace *, size_t bytes);

/* Best pattern(s) not equal to any forbidden pattern.
 *   kbest = 0 : the best non-forbidden pattern in items[].x, value in res->z.
 *   kbest >= 1: additionally the kbest best distinct non-forbidden count vectors
 *               (non-increasing value) in kb_x (kbest x n) / kb_z, *nbest = count.
 * Items with p_i <= 0 are left out (x_i = 0); the run is repeated with them
 * included when that can change the optimum (some feasible forbidden pattern
 * without such items has a value above the restricted answer, or the restricted
 * run found fewer than max(kbest,1) patterns); this rule is exact for kbest <= 1.
 * With nforbid = 0 there is no rerun: K-best vectors range over the items with
 * p_i > 0 (as in combo / bouknap), but zero-weight items are ordinary types (all
 * counts 0..m_i are distinct vectors; combo / bouknap fix them at m_i). Items with
 * w_i > c or m_i <= 0 get x_i = 0; m_i is capped at floor(c / w_i).
 * nforbid > FKNAP_BB_THRESHOLD and kbest <= 1: branch-and-bound (fknap_bb).
 * limits: max_nodes counts DP states (B&B nodes), max_seconds wall clock; on a
 * limit: KS_LIMIT, xvalid = FALSE, *nbest = 0 (no partial answer).
 * Returns res->status. */
ks_status KS_SYM(fknap_solve)(const fknap_problem *, fknap_workspace *,
                              int32_t kbest, btype *kb_x, stype *kb_z, int32_t *nbest,
                              const ks_limits *, fknap_result *);

/* The branch-and-bound fallback (depth-first over the types in non-increasing
   p/w order, counts from the largest down, Dantzig bound; a leaf is accepted as
   incumbent only if it is not forbidden). Exact for any nforbid; all items with
   w <= c and m > 0 take part (no p <= 0 rule needed). kbest is not supported. */
ks_status KS_SYM(fknap_bb)(const fknap_problem *, fknap_workspace *, const ks_limits *, fknap_result *);

#ifdef __cplusplus
}
#endif
#endif /* KS_FKNAP_H */
