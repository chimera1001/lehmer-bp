/* ref_knap.h — reference solvers and instance generators for the kernel tests.
 * Plain int64 arithmetic, independent of kstypes.h (compiled once). */
#ifndef REF_KNAP_H
#define REF_KNAP_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* deterministic RNG (splitmix64) */
typedef struct { uint64_t s; } ref_rng;
uint64_t ref_next(ref_rng *r);
int64_t  ref_uniform(ref_rng *r, int64_t lo, int64_t hi);   /* inclusive */

/* 0/1 knapsack optimum. Chooses exhaustive enumeration (n <= 20), dense DP
 * (c <= 1e6) or a sparse Pareto (Nemhauser-Ullmann) DP. Items with w > c or
 * p <= 0 are never taken; w = 0 < p always taken. x (may be NULL) receives an
 * optimal solution. method (may be NULL) receives 'E', 'D' or 'S'. */
int64_t ref_knap01(int n, int64_t c, const int64_t *p, const int64_t *w, int8_t *x, char *method);
int64_t ref_knap01_exhaustive(int n, int64_t c, const int64_t *p, const int64_t *w, int8_t *x);
int64_t ref_knap01_dense(int n, int64_t c, const int64_t *p, const int64_t *w, int8_t *x);
int64_t ref_knap01_sparse(int n, int64_t c, const int64_t *p, const int64_t *w);

/* top-K values over distinct vectors of the reduced item set (x_i = 0 for
 * p_i <= 0 or w_i > c, x_i = 1 for w_i = 0 < p_i), n <= 20, values > lb
 * (lb < 0 = all). Writes up to K values (non-increasing) into z; returns count. */
int ref_kbest01(int n, int64_t c, const int64_t *p, const int64_t *w, int K, int64_t lb, int64_t *z);

/* bounded knapsack optimum by binary splitting + dense DP (c <= 2e6) or the
 * sparse Pareto DP. Items with p <= 0, m <= 0 or w > c are never
 * taken, w = 0 < p items always with all m copies; m is capped at c / w.
 * x (may be NULL) receives an optimal count vector (dense path only). */
int64_t ref_bknap(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, int64_t *x);
/* exhaustive enumeration of count vectors (prod (m_i+1) <= ~1e7). */
int64_t ref_bknap_exhaustive(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m);
/* top-K values over distinct count vectors of the reduced item set (same
 * conventions as ref_bknap), values > lb (lb < 0 = all); returns count. */
int ref_bkbest(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, int K, int64_t lb, int64_t *z);

/* Generators (Pisinger 2005 / Martello-Pisinger-Toth 1999 definitions).
 *  1 uncorrelated, 2 weakly corr., 3 strongly corr., 4 inverse strongly corr.,
 *  5 almost strongly corr., 6 subset sum, 7 even-odd subset sum,
 *  8 even-odd strongly corr., 9 uncorrelated similar weights,
 *  11/12/13 spanner span(2,10) of types 1/2/3.
 * Capacity: c = h/(H+1) * sum w with h uniform in [1,H], H = 100 (odd for
 * types 7/8). Returns c. */
int64_t ref_gen01(ref_rng *r, int type, int n, int64_t R, int64_t *p, int64_t *w);
extern const int ref_gen_types[];
extern const int ref_gen_ntypes;

#ifdef __cplusplus
}
#endif
#endif
