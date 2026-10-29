
/* ======================================================================
      	     combo.h,    S.Martello, D.Pisinger, P.Toth     feb 1997
   ====================================================================== */

/* This is the header file of the COMBO algorithm described in 
 * S.Martello, D.Pisinger, P.Toth: "Dynamic Programming and Strong
 * Bounds for the 0-1 Knapsack Problem".
 */

/* ======================================================================
   Changelog of this copy (lehmer-bp, 2026) — see combo.c for the full list.
   - New reentrant API: problem / workspace / result structs, KS_SYM prefix,
     types from kstypes.h. The original entry point combo(f,l,c,lb,ub,def,relx)
     and the global debug counters are gone (counters are in combo_stats).
   - K-best facility (exact top-k distinct solutions, see the K-best section of combo.c).
   - K-best memory budget (combo_workspace_set_membudget), also bounding the
     state arrays in the plain mode.
   - Incumbent callback (combo_workspace_set_incumbent_cb).
   ====================================================================== */

#ifndef KS_COMBO_H
#define KS_COMBO_H

#include "kstypes.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { ptype p; itype w; btype x; int32_t id; } combo_item;
typedef struct { int32_t n; itype c; combo_item *items; } combo_problem;
typedef struct combo_workspace combo_workspace;      /* opaque */

/* Counters of the original's debug variables, per call (all recursion levels). */
typedef struct {
  uint64_t states_max;   /* largest state set (top level)                 */
  int32_t  coresize;     /* items enumerated in the top-level core        */
  int32_t  relaxations;  /* surrogate relaxations solved                  */
  int32_t  relfeasible;  /* surrogate solutions with feasible cardinality */
  int32_t  heuristics;   /* dynamic-programming heuristic calls           */
  int32_t  rudidiv;      /* 1 if divisibility reduced the capacity        */
  int32_t  levels;       /* deepest recursion level used (0 = none)       */
  int64_t  simpreduced;  /* items removed by simpreduce (top level)       */
  uint64_t knodes;       /* K-best history nodes allocated (after GC)     */
  int32_t  memstop;      /* 1 if the memory budget stopped the search */
  int32_t  harvested;    /* incumbents reported to the callback */
  int32_t  harvest_skipped; /* improving incumbents not reconstructible without recursion */
} combo_stats;

typedef struct {
  stype z;               /* optimal value (>= lb); see xvalid             */
  ks_status status;
  uint64_t nodes;        /* DP states generated (sum over all multiplications) */
  int32_t nbest;         /* number of K-best solutions returned           */
  /* --- LBP additions --- */
  boolean xvalid;        /* items[].x is a solution of value z (FALSE iff no
                            solution better than lb exists, or lb == ub)   */
  combo_stats stats;
} combo_result;

/* n_max: largest n solved with this workspace; c_max: hint for the initial
   state-array size (0 = default). Buffers grow on demand and are kept. */
combo_workspace *KS_SYM(combo_workspace_alloc)(int32_t n_max, itype c_max);
void             KS_SYM(combo_workspace_free)(combo_workspace *);
/* State memory budget in bytes (0 = default, COMBO_DEFAULT_MEMBUDGET = 2 GiB).
   K-best mode: when the next K-best multiplication would exceed it, combo_solve
   returns KS_LIMIT with nbest = 0 and the best solution found so far in x / z.
   Plain mode: when growing the state arrays would exceed
   it, combo_solve returns KS_LIMIT with xvalid = FALSE, z = 0 and
   stats.memstop = 1 (no solution; the caller falls back to an O(n c) DP). */
#define COMBO_DEFAULT_MEMBUDGET ((size_t) 2 << 30)
void             KS_SYM(combo_workspace_set_membudget)(combo_workspace *, size_t bytes);

/* Incumbent harvesting. With cb != NULL, a plain-mode
   combo_solve (kbest <= 1) calls cb(ctx, ids, nids, z) for improving incumbents
   of the top-level search: ids[0..nids) are the chosen item indices of the
   caller's problem, z their profit sum (> lb is not guaranteed for the first
   ones). Partial-vector incumbents that need a recursive reconstruction are
   skipped (stats.harvest_skipped). The pointers are valid during the call only.
   cb = NULL switches it off. */
typedef void (*combo_incumbent_cb)(void *ctx, const int32_t *ids, int32_t nids, stype z);
void             KS_SYM(combo_workspace_set_incumbent_cb)(combo_workspace *, combo_incumbent_cb cb, void *ctx);

/* Solves max sum p_i x_i s.t. sum w_i x_i <= c, x in {0,1}^n.
 *
 * lb : known lower bound (0 = none). Only solutions of value > lb are
 *      reported; if none exists, z = lb and xvalid = FALSE.
 * ub : known upper bound (0 = none). The search stops as soon as a solution
 *      of value >= ub is found (original semantics), so an ub below the
 *      optimum yields "the first solution >= ub".
 * relx: TRUE skips the surrogate (cardinality) relaxation, as in the original
 *      (used by the recursive calls; normally FALSE).
 * kbest: 0 = optimum only. 1 = optimum, also copied into kb_x[0], kb_z[0].
 *      >= 2: the kbest best DISTINCT solution vectors (by value, ties in any
 *      order), rows of kb_x (kbest x n, original item order), values in kb_z
 *      (non-increasing); result->nbest = number returned. Vectors range over
 *      the reduced item set: x_i = 0 for p_i <= 0 or w_i > c, x_i = 1 for
 *      w_i = 0 < p_i (see docs/kernels/combo.md). In this mode lb <= 0 means "none" and
 *      ub only stops the search once kbest solutions of value >= ub exist.
 * limits: max_nodes counts DP states generated; max_seconds is wall clock.
 *      On a limit: status KS_LIMIT, z/x = best solution found (a valid lower
 *      bound), K-best list = best found so far (nbest = 0 if the K-best
 *      memory budget was the limit).
 * Returns result->status. Items keep their order; x is written to items[].x.
 */
ks_status KS_SYM(combo_solve)(const combo_problem *, combo_workspace *,
                              stype lb, stype ub, boolean relx,
                              int32_t kbest, btype *kb_x, stype *kb_z,
                              const ks_limits *, combo_result *);

#ifdef __cplusplus
}
#endif
#endif /* KS_COMBO_H */
