/* ssknap.h — suddency knapsack: bounded knapsack DP over ALL capacities with
 * double profits. New code (not derived
 * from an inherited source).
 *
 * This is the one integer-weight kernel allowed to use double profits
 * rule 2): its profits w^s are not integers and its results feed heuristics,
 * bounds and filters only, never a pricing certificate.
 *
 * Pattern order (ties): larger profit, then larger load, then the
 * lexicographically larger non-increasing weight sequence (* needed for SS-inf = FFD, Theorem 2). Profits must be finite and >= 0; items
 * with p = 0 are kept (they can only win on load / lex ties).
 */
#ifndef KS_SSKNAP_H
#define KS_SSKNAP_H

#include "kstypes.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { itype w; btype m; double p; int32_t id; } ssknap_item;
typedef struct { int32_t n; itype c; ssknap_item *items; } ssknap_problem;
typedef struct ssknap_workspace ssknap_workspace;   /* opaque */

/* DP variants (both exact under the pattern order above):
   SSKNAP_SPLIT : binary splitting of the bounds, O(c * sum_i (floor(log2 m_i)+1)),
                  backtracking table of (c+1) * sum_i (floor(log2 m_i)+1) bits;
   SSKNAP_QUEUE : monotone-queue bounded DP, O(n c), backtracking table of
                  (c+1) * n counts (int32). */
typedef enum { SSKNAP_SPLIT = 0, SSKNAP_QUEUE = 1 } ssknap_variant;

/* n_max item types, c_max capacity (tables grow on demand). */
ssknap_workspace *KS_SYM(ssknap_workspace_alloc)(int32_t n_max, itype c_max);
void              KS_SYM(ssknap_workspace_free)(ssknap_workspace *);
void              KS_SYM(ssknap_set_variant)(ssknap_workspace *, ssknap_variant);

/* f[C] = max sum p over patterns of load <= C, for all 0 <= C <= c (array of
   c+1 doubles, may be NULL). Keeps the tables for ssknap_backtrack. */
ks_status KS_SYM(ssknap_table)(const ssknap_problem *, ssknap_workspace *, double *f);
/* the optimal pattern (under the pattern order) at capacity C <= c of the last
   ssknap_table call; x has n entries (caller's item order). */
ks_status KS_SYM(ssknap_backtrack)(const ssknap_workspace *, itype C, btype *x);
/* convenience: best pattern at capacity c; *z = its profit, *load = its weight */
ks_status KS_SYM(ssknap_solve)(const ssknap_problem *, ssknap_workspace *, btype *x, double *z, itype *load);
/* subset sums: bit C of reach_bits (word C/64, bit C%64) is 1 iff some pattern
   has load exactly C (profits ignored); reach_bits has c/64 + 1 words. */
ks_status KS_SYM(ssknap_subsetsum)(const ssknap_problem *, ssknap_workspace *, uint64_t *reach_bits);

/* SS-1 by bitsets: a pattern of maximum load <= c, ties broken by
   the lexicographically larger non-increasing weight sequence (profits are
   ignored; same tie order as ssknap_solve with p_i = w_i). O(c/64 * sum_i
   (floor(log2 m_i)+1)) time, n_types * (c/64 + 1) words of memory. */
ks_status KS_SYM(ssknap_subsetsum_best)(const ssknap_problem *, ssknap_workspace *, btype *x, itype *load);

#ifdef __cplusplus
}
#endif
#endif /* KS_SSKNAP_H */
