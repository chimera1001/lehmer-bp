/* gibbsknap.h — sum-product bounded knapsack in log-space: the pattern ensemble
 * of. New code.
 *
 * For duals p (real) and order s the ensemble is P_s(a) ∝ exp(s p·a) over the
 * nonzero patterns a (0 <= a_i <= m_i, w·a <= c). The forward table
 * A[k][C] = log sum over patterns on types 1..k with load exactly C of exp(s p·a)
 * is computed with an explicit loop over the count of each type, so each count
 * vector is enumerated exactly once. Binary splitting (chunks 1, 2, 4,..., rest)
 * is NOT admissible here: a count can have several chunk representations (m = 4:
 * chunks 1, 2, 1 give count 1 twice and count 3 twice), which is harmless for
 * (max,+) but counts those vectors twice in (+,x). See docs/kernels/gibbsknap.md and the test.
 *
 * Like ssknap this is a double kernel: bounds, gradients and
 * samples, never an optimality certificate. Weights are integers.
 * Memory: (n+1)(c+1) doubles, or a checkpointed table (every k-th layer, the
 * layers between recomputed on demand) when that exceeds max_table_bytes.
 */
#ifndef KS_GIBBSKNAP_H
#define KS_GIBBSKNAP_H

#include "kstypes.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { itype w; btype m; double p; int32_t id; } gibbs_item;   /* p = real dual pi_i */
typedef struct { int32_t n; itype c; gibbs_item *items; } gibbs_problem;
typedef struct gibbs_workspace gibbs_workspace;                          /* opaque */

typedef struct {
  double logPhi;      /* log sum_{a != 0} exp(s p·a)                               */
  double logPhiCost;  /* log(1 + sum_{a != 0} exp(s (p·a - 1))) */
  double nuBar;       /* logPhi / s - 1 (upper bound on nu(pi),.2; s > 0) */
  double entropy;     /* H(P_s) = logPhi - s E[v]                                  */
  double meanValue;   /* E_{P_s}[p·a]                                              */
  double varValue;    /* Var_{P_s}[p·a]  (F''(s))                                  */
  double logZall;     /* log sum over all patterns incl. 0 (= log(1 + Phi))        */
  double ops;         /* log-sum-exp terms evaluated (K of the remark) */
  int32_t checkpoint; /* layer spacing of the stored table (1 = full table)        */
} gibbs_stats;

gibbs_workspace *KS_SYM(gibbs_workspace_alloc)(int32_t n_max, itype c_max);
void             KS_SYM(gibbs_workspace_free)(gibbs_workspace *);
/* table budget (bytes, 0 = default 1 GiB): above it every `every`-th layer is
   stored (every = 0: default 8). force_every > 0 forces that spacing (tests). */
void             KS_SYM(gibbs_set_table)(gibbs_workspace *, size_t max_table_bytes, int32_t every, int32_t force_every);

/* Forward pass at order s (any real s; s = 0 counts patterns: logPhi = log|A|).
   Items with m <= 0 or w > c are ignored; m is capped at floor(c/w) for w > 0;
   w = 0 items are allowed only with m <= 64 (KS_BADINPUT otherwise). p must be
   finite. Keeps the table for marginals / sampling. */
ks_status KS_SYM(gibbs_forward)(const gibbs_problem *, double s, gibbs_workspace *, gibbs_stats *);

/* Ea[i] = E_{P_s}[a_i] (nonzero patterns) and EaCost[i] = E_{P~_s}[a_i] for the
   cost-shifted ensemble on A ∪ {0} (P~(a) ∝ exp(s(p·a-1)), P~(0) ∝ 1); either may
   be NULL. Forward–backward over the table of the last gibbs_forward. */
ks_status KS_SYM(gibbs_marginals)(const gibbs_workspace *, double *Ea, double *EaCost);

/* nsamp exact samples from P_s (nonzero patterns, rejection of the empty one)
   by backward sampling through the table; x has nsamp rows of n counts (caller
   order). Deterministic given seed (xoshiro256**). KS_LIMIT if the empty pattern
   is rejected more than 10^6 times in a row (P_s concentrated on it: Phi < 1e-6). */
ks_status KS_SYM(gibbs_sample)(const gibbs_workspace *, int32_t nsamp, uint64_t seed, btype *x);

#ifdef __cplusplus
}
#endif
#endif /* KS_GIBBSKNAP_H */
