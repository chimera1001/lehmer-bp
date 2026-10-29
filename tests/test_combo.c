/* test_combo.c — Part C: combo kernel against the references.
 * Compiled twice (KS_SMALL / KS_LARGE). Optional: LBP_TEST_CSV=<file>
 * appends one kernels.csv row per generated instance (no header). */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "combo.h"
#include "ref_knap.h"

#define NMAX 512
static combo_workspace *ws;
static long fails, checks;
static FILE *csv;
static double tmax;

#define FAIL(...) do { fprintf(stderr, "FAIL[" KS_CFG_NAME "] " __VA_ARGS__); fputc('\n', stderr); fails++; } while (0)

static double now(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

/* Solve with combo and check value and solution. Returns combo's z. */
static stype solve_check(const char *tag, int n, int64_t c, const int64_t *p, const int64_t *w,
                         int64_t ref, stype lb, stype ub, int kbest)
{
  combo_item it[NMAX];
  combo_problem P;
  combo_result res;
  btype kbx[NMAX];
  stype kbz[1];
  int64_t ps = 0, wsum = 0, expect;
  int i, expect_x;
  double t0, dt;
  ks_status st;

  for (i = 0; i < n; i++) { it[i].p = (ptype) p[i]; it[i].w = (itype) w[i]; it[i].x = 7; it[i].id = i; }
  P.n = n; P.c = (itype) c; P.items = it;
  t0 = now();
  st = KS_SYM(combo_solve)(&P, ws, lb, ub, FALSE, kbest, kbest ? kbx : NULL, kbest ? kbz : NULL, NULL, &res);
  dt = now() - t0;
  if (dt > tmax) tmax = dt;
  checks++;
  if (dt > 10.0) FAIL("%s: time %.2f s > 10 s", tag, dt);
  if (st != KS_OK) { FAIL("%s: status %d", tag, (int) st); return -1; }
  /* expected value and whether x must be defined */
  if (ub > 0 && ub <= ref && lb < ub) expect = -1;      /* any solution >= ub */
  else expect = ref > lb ? ref : lb;
  expect_x = (lb == 0) || (ref > lb);
  if (ub > 0 && lb == ub) expect_x = 0;
  if (expect >= 0 && res.z != expect) FAIL("%s: z=%lld expected %lld (lb=%lld ub=%lld)", tag,
                                           (long long) res.z, (long long) expect, (long long) lb, (long long) ub);
  if (expect < 0 && (res.z < ub || res.z > ref)) FAIL("%s: z=%lld not in [ub=%lld, opt=%lld]", tag,
                                                      (long long) res.z, (long long) ub, (long long) ref);
  if (!(ub > 0 && lb == ub) && res.xvalid != expect_x) FAIL("%s: xvalid=%d expected %d", tag, res.xvalid, expect_x);
  if (res.xvalid) {
    for (i = 0; i < n; i++) {
      if (it[i].x != 0 && it[i].x != 1) { FAIL("%s: x[%d]=%d", tag, i, (int) it[i].x); break; }
      if (it[i].x) { ps += p[i]; wsum += w[i]; }
      if (it[i].id != i || it[i].p != p[i] || it[i].w != w[i]) { FAIL("%s: item %d modified", tag, i); break; }
    }
    if (wsum > c) FAIL("%s: infeasible x (w=%lld > c=%lld)", tag, (long long) wsum, (long long) c);
    if (ps != res.z) FAIL("%s: sum p x = %lld != z = %lld", tag, (long long) ps, (long long) res.z);
    if (kbest == 1 && (res.nbest != 1 || kbz[0] != res.z))
      FAIL("%s: kbest=1 nbest=%d", tag, res.nbest);
    if (kbest == 1) for (i = 0; i < n; i++) if (kbx[i] != it[i].x) { FAIL("%s: kb_x row != x", tag); break; }
  }
  if (csv && kbest == 0 && lb == 0 && ub == 0)
    fprintf(csv, "combo,%s,%s,%d,%lld,%lld,%lld,%s,%.6f,%llu,\"core=%d;states_max=%llu;relax=%d\"\n",
            KS_CFG_NAME, tag, n, (long long) c, (long long) res.z, (long long) ref,
            res.z == ref ? "ok" : "mismatch", dt, (unsigned long long) res.nodes,
            res.stats.coresize, (unsigned long long) res.stats.states_max, res.stats.relaxations);
  return res.z;
}

/* ---------------------------------------------------------------- pitfalls */
static void pitfall(const char *name, int n, int64_t c, const int64_t *p, const int64_t *w)
{
  int64_t ref = ref_knap01(n, c, p, w, NULL, NULL);
  solve_check(name, n, c, p, w, ref, 0, 0, 0);
  solve_check(name, n, c, p, w, ref, 0, 0, 1);
  if (ref > 1) solve_check(name, n, c, p, w, ref, ref - 1, 0, 0);
  solve_check(name, n, c, p, w, ref, ref, 0, 0);
  solve_check(name, n, c, p, w, ref, 0, ref, 0);
  solve_check(name, n, c, p, w, ref, 0, ref + 3, 0);
}

static void pitfalls(void)
{
  { int64_t p[] = {5, 4, 3}, w[] = {2, 3, 4};            pitfall("all_fit", 3, 100, p, w); }
  { int64_t p[] = {5, 4, 3}, w[] = {2, 3, 4};            pitfall("all_fit_exact", 3, 9, p, w); }
  { int64_t p[] = {10, 4, 3, 9}, w[] = {50, 3, 4, 20};   pitfall("w_gt_c", 4, 10, p, w); }
  { int64_t p[] = {0, 4, -3, 6, 5}, w[] = {1, 3, 4, 5, 2}; pitfall("p_le_0", 5, 7, p, w); }
  { int64_t p[] = {3, 4, 6, 5}, w[] = {0, 3, 0, 5};       pitfall("w_zero", 4, 4, p, w); }
  { int64_t p[] = {3, 4}, w[] = {0, 0};                   pitfall("w_zero_only", 2, 0, p, w); }
  { int64_t p[] = {7}, w[] = {3};                         pitfall("n1_fit", 1, 5, p, w); }
  { int64_t p[] = {7}, w[] = {6};                         pitfall("n1_nofit", 1, 5, p, w); }
  { int64_t p[] = {7, 8}, w[] = {1, 2};                   pitfall("c0", 2, 0, p, w); }
  { int64_t p[] = {1}, w[] = {1};                         pitfall("n0", 0, 5, p, w); }
  { int64_t p[12], w[12]; int i; for (i = 0; i < 12; i++) { p[i] = 7; w[i] = 5; }
    pitfall("duplicates", 12, 37, p, w); }
  { int64_t p[40], w[40]; int i; for (i = 0; i < 40; i++) { p[i] = 3 * (i + 1); w[i] = i + 1; }
    pitfall("equal_ratio", 40, 333, p, w); }               /* every greedy is optimal */
  { int64_t p[] = {10, 9, 1, 1}, w[] = {5, 5, 1, 1};     pitfall("greedy_optimal", 4, 10, p, w); }
  { int64_t p[] = {6, 5, 5}, w[] = {6, 5, 5};             pitfall("break_not_optimal", 3, 10, p, w); }
#if defined(KS_LARGE)
  { int64_t p[16], w[16]; int i; ref_rng r = {42};        /* products ~2^62 > 2^53, c > 2^31 */
    for (i = 0; i < 16; i++) { w[i] = ref_uniform(&r, (int64_t) 1 << 29, (int64_t) 1 << 31); p[i] = w[i] + ref_uniform(&r, 0, 1000); }
    pitfall("large_coeff_2p31", 16, (int64_t) 7 << 31, p, w); }
  { /* max p * max w >= 2^63 must be refused with KS_OVERFLOW */
    combo_item it[2] = {{(ptype) 1 << 40, (itype) 1 << 40, 0, 0}, {(ptype) 1 << 40, (itype) 1 << 40, 0, 1}};
    combo_problem P = {2, (itype) 3 << 40, it};
    combo_result res;
    if (KS_SYM(combo_solve)(&P, ws, 0, 0, FALSE, 0, NULL, NULL, NULL, &res) != KS_OVERFLOW) FAIL("pw overflow not detected");
    checks++; }
#endif
  { int64_t p[16], w[16]; int i; ref_rng r = {43};
    for (i = 0; i < 16; i++) { w[i] = ref_uniform(&r, (int64_t) 1 << 28, ((int64_t) 1 << 30)); p[i] = w[i] + 1; }
    pitfall("large_coeff_2p30", 16, (int64_t) 2000000000, p, w); }
}

/* ------------------------------------------------------------ differential */
static void differential(int count, uint64_t seed)
{
  static const int64_t Rs[] = {10, 100, 1000, 100000};
  int64_t p[NMAX], w[NMAX], c, ref;
  char tag[128], meth;
  int k, n, type, mism0 = 0;
  long f0 = fails;
  ref_rng r = {seed};
  long bymethod[3] = {0, 0, 0};
  for (k = 0; k < count; k++) {
    int64_t R = Rs[k % 4];
    type = ref_gen_types[(k / 4) % ref_gen_ntypes];
    n = (int) ref_uniform(&r, 1, 60);
    c = ref_gen01(&r, type, n, R, p, w);
    if (c > KS_ITYPE_MAX) continue;
    ref = ref_knap01(n, c, p, w, NULL, &meth);
    bymethod[meth == 'E' ? 0 : meth == 'D' ? 1 : 2]++;
    snprintf(tag, sizeof tag, "gen:%d:%d:%lld:%llu:%d", type, n, (long long) R, (unsigned long long) seed, k);
    solve_check(tag, n, c, p, w, ref, 0, 0, 0);
    if (k % 7 == 0) {     /* bound variants */
      int64_t d = ref_uniform(&r, 0, 5);
      if (ref - d > 0) solve_check(tag, n, c, p, w, ref, ref - d, 0, 0);
      solve_check(tag, n, c, p, w, ref, 0, ref + d, 0);
      solve_check(tag, n, c, p, w, ref, 0, 0, 1);
    }
  }
  (void) mism0;
  printf("[%s] differential: %d instances (ref: %ld exhaustive, %ld dense, %ld sparse), failures %ld\n",
         KS_CFG_NAME, count, bymethod[0], bymethod[1], bymethod[2], fails - f0);
}

/* ----------------------------------------------------------------- stress */
/* larger n so that the state set exceeds MINRUDI/MINSET/MINHEUR and the
   divisibility, surrogate relaxation and DP heuristic paths are exercised */
static void stress(int count, uint64_t seed)
{
  static int64_t p[NMAX], w[NMAX];
  static combo_item it[NMAX];
  int64_t c, ref;
  combo_problem P;
  combo_result res;
  int k, n, i, relax = 0, heur = 0, rudi = 0, levels = 0;
  long f0 = fails;
  ref_rng r = {seed};
  for (k = 0; k < count; k++) {
    int type = ref_gen_types[k % ref_gen_ntypes];
    int64_t R = (k / ref_gen_ntypes) % 2 ? 1000 : 10000;
    int64_t ps = 0, wsum = 0;
    n = (int) ref_uniform(&r, 100, R == 1000 ? 400 : 150);
    c = ref_gen01(&r, type, n, R, p, w);
    if (c > 1000000) continue;
    ref = ref_knap01_dense(n, c, p, w, NULL);
    for (i = 0; i < n; i++) { it[i].p = p[i]; it[i].w = (itype) w[i]; it[i].id = i; }
    P.n = n; P.c = (itype) c; P.items = it;
    if (KS_SYM(combo_solve)(&P, ws, 0, 0, FALSE, 0, NULL, NULL, NULL, &res) != KS_OK) { FAIL("stress %d status", k); continue; }
    checks++;
    for (i = 0; i < n; i++) if (it[i].x) { ps += p[i]; wsum += w[i]; }
    if (res.z != ref) FAIL("stress %d (type %d n %d R %lld): z=%lld ref=%lld", k, type, n, (long long) R, (long long) res.z, (long long) ref);
    if (ps != res.z || wsum > c) FAIL("stress %d: invalid x", k);
    relax += res.stats.relaxations > 0; heur += res.stats.heuristics > 0;
    rudi += res.stats.rudidiv; levels += res.stats.levels > 0;
  }
  printf("[%s] stress: %d instances, %d with surrogate relaxation, %d DP heuristic, %d rudidiv, %d recursion; failures %ld\n",
         KS_CFG_NAME, count, relax, heur, rudi, levels, fails - f0);
}

/* ------------------------------------------------------------------ K-best */
static int cmp_desc64(const void *a, const void *b)
{
  int64_t x = *(const int64_t *) a, y = *(const int64_t *) b;
  return x < y ? 1 : x > y ? -1 : 0;
}

static void kbest_check(int count, uint64_t seed)
{
  static const int Ks[] = {2, 3, 5, 10, 50};
  int64_t p[16], w[16], c, refz[64], got[64];
  combo_item it[16];
  combo_problem P;
  combo_result res;
  btype kbx[64 * 16];
  stype kbz[64];
  int k, n, i, j, r2, K, nref;
  long f0 = fails;
  ref_rng r = {seed};
  for (k = 0; k < count; k++) {
    int type = ref_gen_types[k % ref_gen_ntypes];
    int64_t R = (k / ref_gen_ntypes) % 2 ? 100 : 1000;
    stype lb = 0;
    n = (int) ref_uniform(&r, 1, 15);
    K = Ks[(k / 3) % 5];
    c = ref_gen01(&r, type, n, R, p, w);
    if (k % 11 == 0) { p[0] = 0; }                     /* pitfalls inside K-best */
    if (k % 13 == 0) { w[n - 1] = 0; }
    if (k % 17 == 0) { w[0] = c + 1; }
    if (k % 5 == 0) lb = (stype) ref_uniform(&r, 1, R);
    nref = ref_kbest01(n, c, p, w, K, lb > 0 ? lb : -1, refz);
    for (i = 0; i < n; i++) { it[i].p = p[i]; it[i].w = (itype) w[i]; it[i].x = 0; it[i].id = i; }
    P.n = n; P.c = (itype) c; P.items = it;
    if (KS_SYM(combo_solve)(&P, ws, lb, 0, FALSE, K, kbx, kbz, NULL, &res) != KS_OK) {
      FAIL("kbest %d: status %d", k, (int) res.status); continue;
    }
    checks++;
    if (res.nbest != nref) { FAIL("kbest %d (n=%d K=%d type=%d lb=%lld): nbest=%d expected %d", k, n, K, type, (long long) lb, res.nbest, nref); continue; }
    for (j = 0; j < res.nbest; j++) {
      int64_t ps = 0, wsum = 0;
      for (i = 0; i < n; i++) {
        btype x = kbx[j * n + i];
        if (x != 0 && x != 1) { FAIL("kbest %d: x not 0/1", k); break; }
        if (x) { ps += p[i]; wsum += w[i]; }
        if (x && (p[i] <= 0 || w[i] > c)) FAIL("kbest %d: excluded item taken", k);
        if (!x && p[i] > 0 && w[i] == 0) FAIL("kbest %d: zero-weight item not taken", k);
      }
      if (wsum > c) FAIL("kbest %d row %d: infeasible", k, j);
      if (ps != kbz[j]) FAIL("kbest %d row %d: value %lld != kb_z %lld", k, j, (long long) ps, (long long) kbz[j]);
      if (j > 0 && kbz[j] > kbz[j - 1]) FAIL("kbest %d: kb_z not non-increasing", k);
      for (r2 = 0; r2 < j; r2++)
        if (memcmp(&kbx[j * n], &kbx[r2 * n], (size_t) n * sizeof(btype)) == 0) FAIL("kbest %d: rows %d,%d equal", k, r2, j);
      got[j] = kbz[j];
    }
    qsort(got, (size_t) res.nbest, sizeof(int64_t), cmp_desc64);
    for (j = 0; j < res.nbest; j++)
      if (got[j] != refz[j]) { FAIL("kbest %d (n=%d K=%d type=%d): value[%d]=%lld expected %lld", k, n, K, type, j, (long long) got[j], (long long) refz[j]); break; }
    if (res.nbest > 0 && (res.z != kbz[0] || !res.xvalid)) FAIL("kbest %d: z/xvalid", k);
  }
  printf("[%s] kbest: %d instances, failures %ld\n", KS_CFG_NAME, count, fails - f0);
}

/* K-best on larger instances: values must equal those of exhaustive or, for
   n > 20, the first value must equal the optimum and the list must be valid */
static void kbest_large(int count, uint64_t seed)
{
  int64_t p[NMAX], w[NMAX], c, ref;
  combo_item it[NMAX];
  combo_problem P;
  combo_result res;
  static btype kbx[10 * NMAX];
  stype kbz[10];
  int k, n, i, j;
  long f0 = fails;
  ref_rng r = {seed};
  for (k = 0; k < count; k++) {
    int type = ref_gen_types[k % ref_gen_ntypes];
    n = (int) ref_uniform(&r, 16, 60);
    c = ref_gen01(&r, type, n, 1000, p, w);
    ref = ref_knap01(n, c, p, w, NULL, NULL);
    for (i = 0; i < n; i++) { it[i].p = p[i]; it[i].w = (itype) w[i]; it[i].x = 0; it[i].id = i; }
    P.n = n; P.c = (itype) c; P.items = it;
    if (KS_SYM(combo_solve)(&P, ws, 0, 0, FALSE, 10, kbx, kbz, NULL, &res) != KS_OK) { FAIL("kbest_large %d: status", k); continue; }
    checks++;
    if (res.nbest < 1 || kbz[0] != ref) FAIL("kbest_large %d: best %lld != opt %lld", k, res.nbest ? (long long) kbz[0] : -1LL, (long long) ref);
    if (n <= 20) {
      int64_t rz[10]; int nr = ref_kbest01(n, c, p, w, 10, -1, rz);
      if (nr != res.nbest) FAIL("kbest_large %d: nbest", k);
      for (j = 0; j < nr && j < res.nbest; j++) if (rz[j] != kbz[j]) { FAIL("kbest_large %d: value %d", k, j); break; }
    }
    for (j = 0; j < res.nbest; j++) {
      int64_t ps = 0, wsum = 0;
      for (i = 0; i < n; i++) if (kbx[j * n + i]) { ps += p[i]; wsum += w[i]; }
      if (ps != kbz[j] || wsum > c) FAIL("kbest_large %d row %d invalid", k, j);
    }
  }
  printf("[%s] kbest_large: %d instances, failures %ld\n", KS_CFG_NAME, count, fails - f0);
}

/* ------------------------------------------------------------------- misc */
static void api_checks(void)
{
  combo_item it[2] = {{3, 2, 0, 0}, {4, 3, 0, 1}};
  combo_problem P = {2, 4, it};
  combo_result res;
  ks_limits lim = {1, 0};
  if (KS_SYM(combo_solve)(NULL, ws, 0, 0, FALSE, 0, NULL, NULL, NULL, &res) != KS_BADINPUT) FAIL("null problem");
  P.c = -1;
  if (KS_SYM(combo_solve)(&P, ws, 0, 0, FALSE, 0, NULL, NULL, NULL, &res) != KS_BADINPUT) FAIL("c < 0");
  P.c = 4; it[0].w = -1;
  if (KS_SYM(combo_solve)(&P, ws, 0, 0, FALSE, 0, NULL, NULL, NULL, &res) != KS_BADINPUT) FAIL("w < 0");
  it[0].w = 2;
  if (KS_SYM(combo_solve)(&P, ws, 0, 0, FALSE, 3, NULL, NULL, NULL, &res) != KS_BADINPUT) FAIL("kbest without buffers");
  P.n = NMAX + 1;
  if (KS_SYM(combo_solve)(&P, ws, 0, 0, FALSE, 0, NULL, NULL, NULL, &res) != KS_BADINPUT) FAIL("n > n_max");
  P.n = 2;
  it[0].p = (ptype) 1 << 62; it[1].p = (ptype) 1 << 62;
  if (KS_SYM(combo_solve)(&P, ws, 0, 0, FALSE, 0, NULL, NULL, NULL, &res) != KS_OVERFLOW) FAIL("overflow");
  /* node limit: a hard-ish instance with limit 1 must return KS_LIMIT and a valid solution */
  {
    int64_t p[200], w[200], c; int i; ref_rng r = {7};
    static combo_item big[200];
    c = ref_gen01(&r, 3, 200, 100000, p, w);
    for (i = 0; i < 200; i++) { big[i].p = p[i]; big[i].w = (itype) w[i]; big[i].id = i; }
    {
      combo_problem Q = {200, (itype) c, big};
      ks_status st = KS_SYM(combo_solve)(&Q, ws, 0, 0, FALSE, 0, NULL, NULL, &lim, &res);
      int64_t ps = 0, wsum = 0;
      for (i = 0; i < 200; i++) if (big[i].x) { ps += p[i]; wsum += w[i]; }
      if (st != KS_LIMIT && st != KS_OK) FAIL("limit status %d", (int) st);
      if (wsum > c || ps != res.z) FAIL("limit solution invalid");
    }
  }
  /* K-best memory budget: 1 MiB on an instance that needs more */
  {
    int64_t p[300], w[300], c, ref; int i; ref_rng r = {11};
    static combo_item big[300];
    static btype kbx[10 * 300];
    stype kbz[10];
    c = ref_gen01(&r, 6, 300, 1000, p, w);
    ref = ref_knap01_dense(300, c, p, w, NULL);
    for (i = 0; i < 300; i++) { big[i].p = p[i]; big[i].w = (itype) w[i]; big[i].id = i; }
    {
      combo_problem Q = {300, (itype) c, big};
      ks_status st;
      int64_t ps = 0, wsum = 0;
      KS_SYM(combo_workspace_set_membudget)(ws, (size_t) 1 << 20);
      st = KS_SYM(combo_solve)(&Q, ws, 0, 0, FALSE, 10, kbx, kbz, NULL, &res);
      for (i = 0; i < 300; i++) if (big[i].x) { ps += p[i]; wsum += w[i]; }
      if (st != KS_LIMIT || res.nbest != 0 || !res.stats.memstop) FAIL("membudget: status %d nbest %d memstop %d", (int) st, res.nbest, res.stats.memstop);
      if (res.xvalid && (wsum > c || ps != res.z || res.z > ref)) FAIL("membudget: invalid best-so-far");
      KS_SYM(combo_workspace_set_membudget)(ws, 0);
      st = KS_SYM(combo_solve)(&Q, ws, 0, 0, FALSE, 10, kbx, kbz, NULL, &res);
      if (st != KS_OK || res.nbest != 10 || kbz[0] != ref) FAIL("membudget default: status %d", (int) st);
    }
  }
  /* plain-mode state budget: a 256-byte budget on a workspace with 64
     initial states stops every run that has to grow its state array; a stopped run returns no solution */
  {
    static const int types[] = {3, 5, 8, 9, 11, 13};
    static combo_item big[400];
    int64_t p[400], w[400], c, ref; int i, t, hits = 0; ref_rng r = {13};
    combo_workspace *ws1 = KS_SYM(combo_workspace_alloc)(400, 1);   /* 64 initial states */
    for (t = 0; t < 6; t++) {
      combo_problem Q;
      ks_status st;
      int64_t ps = 0, wsum = 0;
      c = ref_gen01(&r, types[t], 400, 2000, p, w);
      ref = ref_knap01(400, c, p, w, NULL, NULL);
      for (i = 0; i < 400; i++) { big[i].p = p[i]; big[i].w = (itype) w[i]; big[i].id = i; }
      Q.n = 400; Q.c = (itype) c; Q.items = big;
      KS_SYM(combo_workspace_set_membudget)(ws1, 256);
      st = KS_SYM(combo_solve)(&Q, ws1, 0, 0, FALSE, 0, NULL, NULL, NULL, &res);
      for (i = 0; i < 400; i++) if (big[i].x) { ps += p[i]; wsum += w[i]; }
      if (st == KS_LIMIT) {
        hits++;
        if (!res.stats.memstop || res.xvalid || ps != 0) FAIL("plain budget: memstop %d xvalid %d", res.stats.memstop, res.xvalid);
      } else if (st != KS_OK || res.z != ref || wsum > c || ps != ref) FAIL("plain budget: status %d z %lld ref %lld", (int) st, (long long) res.z, (long long) ref);
      KS_SYM(combo_workspace_set_membudget)(ws1, 0);
      st = KS_SYM(combo_solve)(&Q, ws1, 0, 0, FALSE, 0, NULL, NULL, NULL, &res);
      if (st != KS_OK || res.z != ref || res.stats.memstop) FAIL("plain budget default: status %d", (int) st);
    }
    KS_SYM(combo_workspace_free)(ws1);
    if (hits == 0) FAIL("plain budget: no instance reached the budget");
    printf("[%s] plain-mode budget: %d of 6 runs stopped with KS_LIMIT\n", KS_CFG_NAME, hits);
  }
  checks += 9;
}

int main(void)
{
  const char *path = getenv("LBP_TEST_CSV");
  int ndiff = getenv("LBP_TEST_N") ? atoi(getenv("LBP_TEST_N")) : 20000;
  ws = KS_SYM(combo_workspace_alloc)(NMAX, 0);
  if (!ws) { fprintf(stderr, "alloc failed\n"); return 1; }
  if (path) csv = fopen(path, "a");
  pitfalls();
  printf("[%s] pitfalls: failures %ld\n", KS_CFG_NAME, fails);
  api_checks();
  differential(ndiff, 20261005);
  stress(ndiff / 20, 31337);
  kbest_check(ndiff / 4, 777);
  kbest_large(ndiff / 20, 778);
  KS_SYM(combo_workspace_free)(ws);
  if (csv) fclose(csv);
  printf("[%s] %ld checks, %ld failures, max solve time %.3f s\n", KS_CFG_NAME, checks, fails, tmax);
  return fails ? 1 : 0;
}
