/* kstypes.h — shared integer types for all LBP knapsack kernels.
 *
 * Two configurations, selected at compile time; both libraries are always built.
 *   -DKS_SMALL : itype = int32_t   (weights, capacities; requires c*N_max < 2^31)
 *                ptype = int64_t   (profits; duals scaled by 2^30, sums < 2^62)
 *                stype = int64_t   (weight sums, objective values)
 *   -DKS_LARGE : itype = int64_t, ptype = int64_t, stype = int64_t
 *                (stype may be widened to __int128 by a kernel that proves overflow
 *                 is possible; document it in the kernel header).
 * Symbol prefixing: every exported function is declared through KS_SYM(name) so the
 * two libraries can be linked together (ks_small_combo_solve, ks_large_combo_solve).
 *
 * Rules: no double profits in kernels; no global mutable state;
 * every kernel compiles with -Wall -Wextra -Werror under both configurations.
 */
#ifndef KSTYPES_H
#define KSTYPES_H

#include <stdint.h>
#include <stddef.h>

#if defined(KS_SMALL) && defined(KS_LARGE)
#  error "define exactly one of KS_SMALL / KS_LARGE"
#endif
#if !defined(KS_SMALL) && !defined(KS_LARGE)
#  error "define exactly one of KS_SMALL / KS_LARGE (no default)"
#endif

#ifdef KS_SMALL
typedef int32_t itype;          /* weights, capacity                        */
typedef int64_t ptype;          /* profits                                   */
typedef int64_t stype;          /* sums of weights / objective               */
typedef int32_t btype;          /* bounds (demands, multiplicities), counts  */
#  define KS_ITYPE_MAX  INT32_MAX
#  define KS_PTYPE_MAX  INT64_MAX
#  define KS_STYPE_MAX  INT64_MAX
#  define KS_CFG_NAME   "small"
#  define KS_SYM(name)  ks_small_##name
#else
typedef int64_t itype;
typedef int64_t ptype;
typedef int64_t stype;
typedef int64_t btype;
#  define KS_ITYPE_MAX  INT64_MAX
#  define KS_PTYPE_MAX  INT64_MAX
#  define KS_STYPE_MAX  INT64_MAX
#  define KS_CFG_NAME   "large"
#  define KS_SYM(name)  ks_large_##name
#endif

typedef int boolean;
#ifndef TRUE
#  define TRUE  1
#  define FALSE 0
#endif

/* Common status codes returned by every kernel */
typedef enum {
    KS_OK = 0,
    KS_INFEASIBLE = 1,        /* no feasible solution (e.g. forced items exceed c) */
    KS_LIMIT = 2,             /* node/time limit hit; result is a valid lower bound */
    KS_OVERFLOW = 3,          /* input exceeds type ranges for this configuration  */
    KS_BADINPUT = 4,
    KS_NOMEM = 5
} ks_status;

/* Limits a caller may impose; 0 = unlimited */
typedef struct {
    uint64_t max_nodes;
    double   max_seconds;
} ks_limits;

/* Overflow guard helpers (kernels call these at entry and return KS_OVERFLOW) */
static inline boolean ks_fits_itype(int64_t v) { return v >= 0 && v <= (int64_t)KS_ITYPE_MAX; }

#endif /* KSTYPES_H */
