/* ======================================================================
          BOUKNAP.h, David Pisinger  1993, 1994, revised 1999
   ====================================================================== */

/* Header of the bounded knapsack algorithm described in
 *
 *   D. Pisinger
 *   A minimal algorithm for the bounded knapsack problem
 *   In: E. Balas, J. Clausen (eds.): Integer Programming and
 *   Combinatorial Optimization, Fourth IPCO conference.
 *   Lecture Notes in Computer Science, Springer, Berlin, 920, 95-109 (1995).
 *
 * The algorithm may be used for academic, non-commercial purposes only.
 */

/* ======================================================================
   LBP: new header (the original had none; its
   entry point was stype bouknap(int n, int *p, int *w, int *m, int *x, int c)).
   Reentrant API mirroring combo.h; types from kstypes.h; see bouknap.c for
   the changelog.
   ====================================================================== */

#ifndef KS_BOUKNAP_H
#define KS_BOUKNAP_H

#include "kstypes.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { ptype p; itype w; btype m; btype x; int32_t id; } bouknap_item;
typedef struct { int32_t n; itype c; bouknap_item *items; } bouknap_problem;
typedef struct bouknap_workspace bouknap_workspace;   /* opaque */

typedef struct {
  uint64_t states_max;   /* largest state set                           */
  int32_t  coresize;     /* item types enumerated (all rounds)           */
  int32_t  rounds;       /* solution-reconstruction rounds (original's "iterates") */
  int64_t  simpreduced;  /* item types fixed by the weak bound (17)      */
  int64_t  pitested;     /* copies tested by tighten                     */
  int64_t  pikill;       /* copies removed by tighten                    */
  int64_t  pireduced;    /* item types tightened to 0 copies             */
  uint64_t knodes;       /* K-best history nodes (after GC)              */
  int32_t  memstop;      /* 1 if the memory budget stopped the search */
  int32_t  split_items;  /* 0/1 items created by bouknap_solve_split     */
} bouknap_stats;

typedef struct {
  stype z;               /* optimal value (>= lb); see xvalid           */
  ks_status status;
  uint64_t nodes;        /* DP states generated (sum over all merges)    */
  int32_t nbest;         /* number of K-best solutions returned          */
  boolean xvalid;        /* items[].x is a solution of value z           */
  bouknap_stats stats;
} bouknap_result;

#define BOUKNAP_DEFAULT_MEMBUDGET ((size_t) 2 << 30)

bouknap_workspace *KS_SYM(bouknap_workspace_alloc)(int32_t n_max, itype c_max);
void               KS_SYM(bouknap_workspace_free)(bouknap_workspace *);
/* State memory budget in bytes (0 = default 2 GiB), as in combo: K-best mode
   stops with nbest = 0; plain mode returns KS_LIMIT with
   xvalid = FALSE, z = 0, stats.memstop = 1 (caller falls back to an O(n c) DP). */
void               KS_SYM(bouknap_workspace_set_membudget)(bouknap_workspace *, size_t bytes);
/* Incumbent harvesting: with cb != NULL, bouknap_solve_split calls
   cb(ctx, x, z) for every improving incumbent combo reports on the split 0/1
   instance (see combo_workspace_set_incumbent_cb): x[0..n) are counts over the
   problem's item types (valid during the call only), z = p·x. bouknap_solve
   ignores it. cb = NULL switches it off. */
typedef void (*bouknap_incumbent_cb)(void *ctx, const btype *x, stype z);
void               KS_SYM(bouknap_workspace_set_incumbent_cb)(bouknap_workspace *, bouknap_incumbent_cb cb, void *ctx);

/* Solves max sum p_i x_i s.t. sum w_i x_i <= c, x_i in {0..m_i}.
 * lb, ub, kbest, limits: as in combo_solve (combo.h). relx is accepted for
 * API symmetry and ignored (bouknap has no surrogate relaxation).
 * Pre-processing: m_i is capped at floor(c / w_i); x_i = 0 for p_i <= 0,
 * m_i <= 0 or w_i > c; x_i = m_i for w_i = 0 < p_i.
 * kbest >= 2: the kbest best distinct count vectors (over the reduced item
 * set), rows of kb_x (kbest x n), values in kb_z (non-increasing). */
ks_status KS_SYM(bouknap_solve)(const bouknap_problem *, bouknap_workspace *,
                                stype lb, stype ub, boolean relx,
                                int32_t kbest, btype *kb_x, stype *kb_z,
                                const ks_limits *, bouknap_result *);

/* Same problem by binary splitting of the bounds into floor(log2 m_i)+1 0/1
 * items solved with combo_solve. kbest <= 1 only
 * (KS_BADINPUT otherwise: the split items' distinct 0/1 vectors are not
 * distinct count vectors). relx is passed to combo. */
ks_status KS_SYM(bouknap_solve_split)(const bouknap_problem *, bouknap_workspace *,
                                      stype lb, stype ub, boolean relx,
                                      int32_t kbest, btype *kb_x, stype *kb_z,
                                      const ks_limits *, bouknap_result *);

#ifdef __cplusplus
}
#endif
#endif /* KS_BOUKNAP_H */
