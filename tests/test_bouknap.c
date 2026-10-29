/* test_bouknap.c — Part C: bouknap (native and split) against the
 * references. Compiled twice (KS_SMALL / KS_LARGE). LBP_TEST_N scales the
 * random sets (default 20000). */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bouknap.h"
#include "combo.h"
#include "ref_knap.h"

#define NMAX 12288
static bouknap_workspace *ws, *ws_regress;
static combo_workspace *cws;
static long fails, checks;
static double tmax;

#define FAIL(...) do { fprintf(stderr, "FAIL[" KS_CFG_NAME "] " __VA_ARGS__); fputc('\n', stderr); fails++; } while (0)

static double now(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

static int64_t capm(int64_t c, int64_t p, int64_t w, int64_t m)
{
  if (p <= 0 || m <= 0 || w > c) return 0;
  if (w == 0) return m;
  return m < c / w ? m : c / w;
}

/* run one entry point and check the solution; returns z or -1 */
static stype run1(const char *tag, int split, int n, int64_t c, const int64_t *p, const int64_t *w,
                  const int64_t *m, int64_t ref, stype lb, stype ub, int kbest)
{
  static bouknap_item it[NMAX];
  bouknap_problem P;
  bouknap_result res;
  static btype kbx[NMAX];
  stype kbz[1];
  int64_t ps = 0, wsum = 0, expect;
  int i, expect_x;
  ks_status st;
  double t0, dt;
  for (i = 0; i < n; i++) { it[i].p = p[i]; it[i].w = (itype) w[i]; it[i].m = (btype) m[i]; it[i].x = 7; it[i].id = i; }
  P.n = n; P.c = (itype) c; P.items = it;
  t0 = now();
  st = split ? KS_SYM(bouknap_solve_split)(&P, ws, lb, ub, FALSE, kbest, kbest ? kbx : NULL, kbest ? kbz : NULL, NULL, &res)
             : KS_SYM(bouknap_solve)(&P, ws, lb, ub, FALSE, kbest, kbest ? kbx : NULL, kbest ? kbz : NULL, NULL, &res);
  dt = now() - t0;
  if (dt > tmax) tmax = dt;
  checks++;
  if (dt > 10.0) FAIL("%s/%s: time %.2f s > 10 s", tag, split ? "split" : "native", dt);
  if (st != KS_OK) { FAIL("%s/%s: status %d", tag, split ? "split" : "native", (int) st); return -1; }
  if (ub > 0 && ub <= ref && lb < ub) expect = -1;
  else expect = ref > lb ? ref : lb;
  expect_x = (lb == 0) || (ref > lb);
  if (expect >= 0 && res.z != expect) FAIL("%s/%s: z=%lld expected %lld (lb=%lld ub=%lld)", tag, split ? "split" : "native",
                                           (long long) res.z, (long long) expect, (long long) lb, (long long) ub);
  if (expect < 0 && (res.z < ub || res.z > ref)) FAIL("%s/%s: z=%lld not in [ub, opt]", tag, split ? "split" : "native", (long long) res.z);
  if (res.xvalid != expect_x) FAIL("%s/%s: xvalid=%d expected %d", tag, split ? "split" : "native", res.xvalid, expect_x);
  if (res.xvalid) {
    for (i = 0; i < n; i++) {
      if (it[i].x < 0 || it[i].x > capm(c, p[i], w[i], m[i])) { FAIL("%s/%s: x[%d]=%lld out of [0, m]", tag, split ? "split" : "native", i, (long long) it[i].x); break; }
      ps += it[i].x * p[i]; wsum += it[i].x * w[i];
    }
    if (wsum > c) FAIL("%s/%s: infeasible x", tag, split ? "split" : "native");
    if (ps != res.z) FAIL("%s/%s: sum p x = %lld != z = %lld", tag, split ? "split" : "native", (long long) ps, (long long) res.z);
    if (kbest == 1 && (res.nbest != 1 || kbz[0] != res.z)) FAIL("%s: kbest=1", tag);
  }
  return res.z;
}

static void check_both(const char *tag, int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m,
                       int64_t ref, stype lb, stype ub, int kbest)
{
  run1(tag, 0, n, c, p, w, m, ref, lb, ub, kbest);
  run1(tag, 1, n, c, p, w, m, ref, lb, ub, kbest);
}

/* ---------------------------------------------------------------- pitfalls */
static void pitfall(const char *name, int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m)
{
  int64_t ref = ref_bknap(n, c, p, w, m, NULL);
  check_both(name, n, c, p, w, m, ref, 0, 0, 0);
  check_both(name, n, c, p, w, m, ref, 0, 0, 1);
  if (ref > 1) check_both(name, n, c, p, w, m, ref, ref - 1, 0, 0);
  check_both(name, n, c, p, w, m, ref, ref, 0, 0);
  check_both(name, n, c, p, w, m, ref, 0, ref, 0);
  check_both(name, n, c, p, w, m, ref, 0, ref + 3, 0);
}

static void pitfalls(void)
{
  { int64_t p[] = {5, 4, 3}, w[] = {2, 3, 4}, m[] = {2, 3, 1};      pitfall("all_fit", 3, 100, p, w, m); }
  { int64_t p[] = {5, 4, 3}, w[] = {2, 3, 4}, m[] = {0, 3, 2};      pitfall("m_zero", 3, 10, p, w, m); }
  { int64_t p[] = {5, 4, 3}, w[] = {2, 3, 4}, m[] = {-2, 3, 2};     pitfall("m_negative", 3, 10, p, w, m); }
  { int64_t p[] = {5, 4, 3}, w[] = {2, 3, 4}, m[] = {100, 3, 50};   pitfall("mw_gt_c", 3, 17, p, w, m); }
  { int64_t p[] = {10, 4, 3, 9}, w[] = {50, 3, 4, 20}, m[] = {3, 2, 2, 1}; pitfall("w_gt_c", 4, 10, p, w, m); }
  { int64_t p[] = {0, 4, -3, 6, 5}, w[] = {1, 3, 4, 5, 2}, m[] = {5, 2, 2, 2, 2}; pitfall("p_le_0", 5, 13, p, w, m); }
  { int64_t p[] = {3, 4, 6}, w[] = {0, 3, 5}, m[] = {4, 2, 2};       pitfall("w_zero", 3, 11, p, w, m); }
  { int64_t p[] = {7}, w[] = {3}, m[] = {5};                         pitfall("n1", 1, 10, p, w, m); }
  { int64_t p[] = {7}, w[] = {3}, m[] = {2};                         pitfall("n1_fit", 1, 10, p, w, m); }
  { int64_t p[] = {7, 8}, w[] = {1, 2}, m[] = {3, 3};                pitfall("c0", 2, 0, p, w, m); }
  { int64_t p[] = {1}, w[] = {1}, m[] = {1};                         pitfall("n0", 0, 5, p, w, m); }
  { int64_t p[] = {7, 9, 4}, w[] = {3, 5, 2}, m[] = {1000000, 1000000, 1000000}; pitfall("huge_m", 3, 1000003, p, w, m); }
  { int64_t p[] = {7, 9, 4}, w[] = {300001, 500003, 200017}, m[] = {1000000, 1000000, 1000000}; pitfall("huge_m_capped", 3, 2000003, p, w, m); }
  /* all bounds 1 must agree with combo */
  { int64_t p[40], w[40], m[40]; int i; ref_rng r = {5};
    int64_t c = ref_gen01(&r, 3, 40, 1000, p, w), ref;
    combo_item ci[40]; combo_problem cp = {40, (itype) c, ci}; combo_result cr;
    for (i = 0; i < 40; i++) { m[i] = 1; ci[i].p = p[i]; ci[i].w = (itype) w[i]; ci[i].id = i; }
    ref = ref_bknap(40, c, p, w, m, NULL);
    KS_SYM(combo_solve)(&cp, cws, 0, 0, FALSE, 0, NULL, NULL, NULL, &cr);
    if (cr.z != ref) FAIL("m=1: combo %lld != ref %lld", (long long) cr.z, (long long) ref);
    check_both("all_m1", 40, c, p, w, m, ref, 0, 0, 0); }
#if defined(KS_LARGE)
  { /* m p overflow: refused with KS_OVERFLOW */
    bouknap_item it[2] = {{(ptype) 1 << 40, 1, (btype) 1 << 30, 0, 0}, {5, 1, 1, 0, 1}};
    bouknap_problem P = {2, (itype) 1 << 40, it}; bouknap_result res;
    if (KS_SYM(bouknap_solve)(&P, ws, 0, 0, FALSE, 0, NULL, NULL, NULL, &res) != KS_OVERFLOW) FAIL("m*p overflow not detected");
    checks++; }
  { int64_t p[12], w[12], m[12]; int i; ref_rng r = {42};
    for (i = 0; i < 12; i++) { w[i] = ref_uniform(&r, (int64_t) 1 << 28, (int64_t) 1 << 30); p[i] = w[i] + ref_uniform(&r, 0, 1000); m[i] = ref_uniform(&r, 1, 4); }
    pitfall("large_coeff", 12, (int64_t) 9 << 30, p, w, m); }
#endif
}

/* ------------------------------------------------------------ differential */
static void differential(int count, uint64_t seed)
{
  int64_t p[NMAX], w[NMAX], m[NMAX], c, ref;
  char tag[160];
  int k, n, i, type;
  long f0 = fails;
  ref_rng r = {seed};
  long cases[3] = {0, 0, 0};
  for (k = 0; k < count; k++) {
    int cs = k % 3;
    int64_t R, mhi, sw = 0;
    type = ref_gen_types[(k / 3) % ref_gen_ntypes];
    if (cs == 0)      { static const int64_t Rs[] = {10, 100, 1000}; R = Rs[(k / 36) % 3]; mhi = 10; n = (int) ref_uniform(&r, 1, 60); }
    else if (cs == 1) { R = 100000; mhi = 10; n = (int) ref_uniform(&r, 1, 15); }
    else              { R = (k / 36) % 2 ? 100 : 10; mhi = 1000; n = (int) ref_uniform(&r, 1, R == 10 ? 60 : 16); }
    ref_gen01(&r, type, n, R, p, w);
    for (i = 0; i < n; i++) { m[i] = ref_uniform(&r, 1, mhi); sw += m[i] * w[i]; }
    c = ref_uniform(&r, 1, 100) * sw / 101;
    if ((type == 7 || type == 8) && c % 2 == 0) c = c > 0 ? c - 1 : 1;
    if (c > KS_ITYPE_MAX) continue;
    ref = ref_bknap(n, c, p, w, m, NULL);
    cases[cs]++;
    snprintf(tag, sizeof tag, "bgen:%d:%d:%lld:m%lld:%llu:%d", type, n, (long long) R, (long long) mhi, (unsigned long long) seed, k);
    check_both(tag, n, c, p, w, m, ref, 0, 0, 0);
    if (k % 7 == 0) {
      int64_t d = ref_uniform(&r, 0, 5);
      if (ref - d > 0) check_both(tag, n, c, p, w, m, ref, ref - d, 0, 0);
      check_both(tag, n, c, p, w, m, ref, 0, ref + d, 0);
      check_both(tag, n, c, p, w, m, ref, 0, 0, 1);
    }
  }
  printf("[%s] differential: %d instances (m<=10 R<=1e3: %ld; m<=10 R=1e5: %ld; m<=1000: %ld), failures %ld\n",
         KS_CFG_NAME, count, cases[0], cases[1], cases[2], fails - f0);
}

/* ----------------------------------------------------------------- stress */
/* larger n: many enumerated item types, so that the 64-entry partial vector
   overflows and solution reconstruction needs more than one round */
static void stress(int count, uint64_t seed)
{
  static int64_t p[NMAX], w[NMAX], m[NMAX];
  static bouknap_item it[NMAX];
  bouknap_problem P;
  bouknap_result res;
  int k, n, i, multi = 0, bigcore = 0;
  long f0 = fails;
  ref_rng r = {seed};
  for (k = 0; k < count; k++) {
    int type = ref_gen_types[k % ref_gen_ntypes];
    int64_t c, ref, sw = 0, ps = 0, wsum = 0;
    n = (int) ref_uniform(&r, 100, 400);
    ref_gen01(&r, type, n, 1000, p, w);
    for (i = 0; i < n; i++) { m[i] = ref_uniform(&r, 1, 10); sw += m[i] * w[i]; }
    c = ref_uniform(&r, 1, 100) * sw / 101;
    if (c > 2000000) continue;
    ref = ref_bknap(n, c, p, w, m, NULL);
    for (i = 0; i < n; i++) { it[i].p = p[i]; it[i].w = (itype) w[i]; it[i].m = (btype) m[i]; it[i].id = i; }
    P.n = n; P.c = (itype) c; P.items = it;
    if (KS_SYM(bouknap_solve)(&P, ws, 0, 0, FALSE, 0, NULL, NULL, NULL, &res) != KS_OK) { FAIL("stress %d status", k); continue; }
    checks++;
    for (i = 0; i < n; i++) { ps += it[i].x * p[i]; wsum += it[i].x * w[i]; }
    if (res.z != ref) FAIL("stress %d (type %d n %d): z=%lld ref=%lld", k, type, n, (long long) res.z, (long long) ref);
    if (ps != res.z || wsum > c) FAIL("stress %d: invalid x", k);
    multi += res.stats.rounds > 1; bigcore += res.stats.coresize > 64;
    run1("stress-split", 1, n, c, p, w, m, ref, 0, 0, 0);
  }
  printf("[%s] stress: %d instances, %d with > 1 reconstruction round, %d with > 64 enumerated types; failures %ld\n",
         KS_CFG_NAME, count, multi, bigcore, fails - f0);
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
  int64_t p[10], w[10], m[10], c, refz[64], got[64];
  bouknap_item it[10];
  bouknap_problem P;
  bouknap_result res;
  btype kbx[64 * 10];
  stype kbz[64];
  int k, n, i, j, r2, K, nref;
  long f0 = fails;
  ref_rng r = {seed};
  for (k = 0; k < count; k++) {
    int type = ref_gen_types[k % ref_gen_ntypes];
    int64_t sw = 0;
    stype lb = 0;
    n = (int) ref_uniform(&r, 1, 8);
    K = Ks[(k / 3) % 5];
    ref_gen01(&r, type, n, (k / ref_gen_ntypes) % 2 ? 100 : 1000, p, w);
    for (i = 0; i < n; i++) { m[i] = ref_uniform(&r, 1, 3); sw += m[i] * w[i]; }
    c = ref_uniform(&r, 1, 100) * sw / 101;
    if (k % 11 == 0) p[0] = 0;
    if (k % 13 == 0) w[n - 1] = 0;
    if (k % 17 == 0) w[0] = c + 1;
    if (k % 19 == 0) m[0] = 0;
    if (k % 5 == 0) lb = (stype) ref_uniform(&r, 1, 1000);
    nref = ref_bkbest(n, c, p, w, m, K, lb > 0 ? lb : -1, refz);
    for (i = 0; i < n; i++) { it[i].p = p[i]; it[i].w = (itype) w[i]; it[i].m = (btype) m[i]; it[i].x = 0; it[i].id = i; }
    P.n = n; P.c = (itype) c; P.items = it;
    if (KS_SYM(bouknap_solve)(&P, ws, lb, 0, FALSE, K, kbx, kbz, NULL, &res) != KS_OK) { FAIL("kbest %d: status %d", k, (int) res.status); continue; }
    checks++;
    if (res.nbest != nref) { FAIL("kbest %d (n=%d K=%d type=%d lb=%lld): nbest=%d expected %d", k, n, K, type, (long long) lb, res.nbest, nref); continue; }
    for (j = 0; j < res.nbest; j++) {
      int64_t ps = 0, wsum = 0;
      for (i = 0; i < n; i++) {
        int64_t x = kbx[j * n + i], mm = capm(c, p[i], w[i], m[i]);
        if (x < 0 || x > mm) { FAIL("kbest %d row %d: x[%d]=%lld out of [0,%lld]", k, j, i, (long long) x, (long long) mm); break; }
        if (mm > 0 && w[i] == 0 && x != mm) FAIL("kbest %d: zero-weight item not at m", k);
        ps += x * p[i]; wsum += x * w[i];
      }
      if (wsum > c) FAIL("kbest %d row %d: infeasible", k, j);
      if (ps != kbz[j]) FAIL("kbest %d row %d: value %lld != %lld", k, j, (long long) ps, (long long) kbz[j]);
      if (j > 0 && kbz[j] > kbz[j - 1]) FAIL("kbest %d: not non-increasing", k);
      for (r2 = 0; r2 < j; r2++)
        if (memcmp(&kbx[j * n], &kbx[r2 * n], (size_t) n * sizeof(btype)) == 0) FAIL("kbest %d: rows %d,%d equal", k, r2, j);
      got[j] = kbz[j];
    }
    qsort(got, (size_t) res.nbest, sizeof(int64_t), cmp_desc64);
    for (j = 0; j < res.nbest; j++)
      if (got[j] != refz[j]) { FAIL("kbest %d (n=%d K=%d type=%d): value[%d]=%lld expected %lld", k, n, K, type, j, (long long) got[j], (long long) refz[j]); break; }
  }
  printf("[%s] kbest: %d instances, failures %ld\n", KS_CFG_NAME, count, fails - f0);
}

/* ------------------------------------------------------- pricing-shaped */
static int read_csp(const char *path, int *n, int64_t *c, int64_t *w, int64_t *d)
{
  FILE *f = fopen(path, "r");
  long long a, b;
  int i;
  if (!f) return 0;
  if (fscanf(f, "%lld %lld", &a, &b) != 2) { fclose(f); return 0; }
  *n = (int) a; *c = b;
  for (i = 0; i < *n; i++) { if (fscanf(f, "%lld %lld", &a, &b) != 2) { fclose(f); return 0; } w[i] = a; d[i] = b; }
  fclose(f);
  return 1;
}

static void pricing(void)
{
  static const char *files[] = {
    "Falkenauer_CSP/Falkenauer_U/Falkenauer_u120_00.txt", "Falkenauer_CSP/Falkenauer_U/Falkenauer_u1000_00.txt",
    "Falkenauer_CSP/Falkenauer_T/Falkenauer_t60_00.txt", "Falkenauer_CSP/Falkenauer_T/Falkenauer_t501_00.txt",
    "Scholl_CSP/Scholl_1/N1C1W1_A.txt", "Scholl_CSP/Scholl_1/N4C3W4_T.txt",
    "Scholl_CSP/Scholl_2/N1W1B1R0.txt", "Scholl_CSP/Scholl_2/N4W4B3R9.txt",
    "Scholl_CSP/Scholl_3/HARD0.txt", "Scholl_CSP/Scholl_3/HARD9.txt",
    "Schwerin_CSP/Schwerin_1/Schwerin1_BPP1.txt", "Schwerin_CSP/Schwerin_2/Schwerin2_BPP1.txt",
    "Waescher_CSP/Waescher_TEST0005.txt", "Waescher_CSP/Waescher_TEST0055B.txt",
    "Hard28_CSP/Hard28_BPP13.txt", "Hard28_CSP/Hard28_BPP900.txt",
    "Randomly_Generated_CSP/BPP_1000_1000_0.1_0.7_0.txt", "Randomly_Generated_CSP/BPP_750_75_0.2_0.8_9.txt",
    "Irnich CSP/csAA125_1.txt", "ANI_AI_CSP/ANI/201_2500_NR_0.txt"};
  static int64_t p[NMAX], w[NMAX], d[NMAX];
  int f, i, n, done = 0;
  long f0 = fails;
  ref_rng r = {2026};
  char path[1024], tag[256];
  for (f = 0; f < 20; f++) {
    int64_t c, ref;
    snprintf(path, sizeof path, "%s/BPP_Benchmarks/%s", LBP_BENCH_DIR, files[f]);
    if (!read_csp(path, &n, &c, w, d)) { FAIL("cannot read %s", path); continue; }
    for (i = 0; i < n; i++) {   /* scaled duals 2^30 w/c with noise */
      int64_t noise = ref_uniform(&r, -((int64_t) 1 << 24), (int64_t) 1 << 24);
      p[i] = (int64_t) (((__int128) w[i] << 30) / c) + noise;
      if (p[i] < 1) p[i] = 1;
    }
    ref = ref_bknap(n, c, p, w, d, NULL);
    snprintf(tag, sizeof tag, "pricing:%s", files[f]);
    check_both(tag, n, c, p, w, d, ref, 0, 0, 0);
    done++;
  }
  printf("[%s] pricing-shaped: %d CSP instances, failures %ld\n", KS_CFG_NAME, done, fails - f0);
}

/* ------------------------------------------------------------ regression */
/* Part D: knapPI_5_10000_100000 instances #1 and #5 with the bench's
   bounds m_i in [1,10] gave x = -3 (two reconstruction rounds; a boundary
   type split into chunks was re-enabled with its full bound). */
static uint64_t rsplit(uint64_t *s)
{
  uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static void regression(void)
{
  static int64_t p[NMAX], w[NMAX], m[NMAX];
  static bouknap_item it[NMAX];
  char path[1024], line[256], name[128];
  FILE *f;
  int want[] = {1, 5}, k = 0, idx, n = 0, i;
  long f0 = fails;
  snprintf(path, sizeof path, "%s/OneDKS_Benchmarks/largecoeff_pisinger/knapPI_5_10000_100000.csv", LBP_BENCH_DIR);
  f = fopen(path, "r");
  if (!f) { printf("[%s] regression: %s is not part of the release (Pisinger's knapsack set), skipped\n", KS_CFG_NAME, path); return; }
  for (idx = 1; idx <= 5 && k < 2; idx++) {
    long long nn, cc, zz, id, pp, ww, xx; double tt;
    if (!fgets(line, sizeof line, f) || sscanf(line, "%127s", name) != 1) break;
    if (fscanf(f, " n %lld c %lld z %lld time %lf", &nn, &cc, &zz, &tt) != 4) break;
    n = (int) nn;
    for (i = 0; i < n; i++) { if (fscanf(f, " %lld,%lld,%lld,%lld", &id, &pp, &ww, &xx) != 4) break; p[i] = pp; w[i] = ww; }
    if (!fgets(line, sizeof line, f)) break;          /* rest of last item line */
    while (fgets(line, sizeof line, f) && line[0] != '-') {}
    if (fgets(line, sizeof line, f) == NULL) {}       /* blank line */
    if (idx != want[k]) continue;
    k++;
    { uint64_t h = 1469598103934665603ULL, s; const char *q;
      for (q = name; *q; q++) { h ^= (unsigned char) *q; h *= 1099511628211ULL; }
      s = h;
      for (i = 0; i < n; i++) m[i] = 1 + (int64_t) (rsplit(&s) % 10); }
    { bouknap_problem P; bouknap_result res; int64_t ps = 0, ws = 0; int bad = 0;
      for (i = 0; i < n; i++) { it[i].p = p[i]; it[i].w = (itype) w[i]; it[i].m = (btype) m[i]; it[i].id = i; }
      P.n = n; P.c = (itype) cc; P.items = it;
      if (KS_SYM(bouknap_solve)(&P, ws_regress, 0, 0, FALSE, 0, NULL, NULL, NULL, &res) != KS_OK) { FAIL("regression %s status", name); continue; }
      for (i = 0; i < n; i++) { if (it[i].x < 0 || it[i].x > m[i]) bad++; ps += it[i].x * p[i]; ws += it[i].x * w[i]; }
      checks++;
      if (bad || ps != res.z || ws > cc) FAIL("regression %s: %d x out of range, sum p x %lld vs z %lld, w %lld vs c %lld (rounds %d)",
                                              name, bad, (long long) ps, (long long) res.z, (long long) ws, (long long) cc, res.stats.rounds);
      run1("regression-split", 1, n, cc, p, w, m, res.z, 0, 0, 0); }
  }
  fclose(f);
  /* the two short-range instances on which the unmodified original returns
     x outside [0, m] (tests/data/bouknap_multiround_*.txt: "n c", n x "p w m") */
  for (idx = 1; idx <= 2; idx++) {
    long long cc, a1, b1, d1;
    snprintf(path, sizeof path, "%s/bouknap_multiround_%d.txt", LBP_TEST_DATA, idx);
    f = fopen(path, "r");
    if (!f || fscanf(f, "%d %lld", &n, &cc) != 2) { FAIL("cannot read %s", path); if (f) fclose(f); continue; }
    for (i = 0; i < n; i++) { if (fscanf(f, "%lld %lld %lld", &a1, &b1, &d1) != 3) break; p[i] = a1; w[i] = b1; m[i] = d1; }
    fclose(f);
    { bouknap_problem P; bouknap_result res; int64_t ps = 0, ws = 0; int bad = 0;
      for (i = 0; i < n; i++) { it[i].p = p[i]; it[i].w = (itype) w[i]; it[i].m = (btype) m[i]; it[i].id = i; }
      P.n = n; P.c = (itype) cc; P.items = it;
      if (KS_SYM(bouknap_solve)(&P, ws_regress, 0, 0, FALSE, 0, NULL, NULL, NULL, &res) != KS_OK) { FAIL("regression file %d status", idx); continue; }
      for (i = 0; i < n; i++) { if (it[i].x < 0 || it[i].x > m[i]) bad++; ps += it[i].x * p[i]; ws += it[i].x * w[i]; }
      checks++; k++;
      if (bad || ps != res.z || ws > cc) FAIL("regression file %d: %d x out of range, sum p x %lld vs z %lld", idx, bad, (long long) ps, (long long) res.z);
      run1("regression-file-split", 1, n, cc, p, w, m, res.z, 0, 0, 0); }
  }
  printf("[%s] regression (multi-round x cases): %d instances, failures %ld\n", KS_CFG_NAME, k, fails - f0);
}

/* -------------------------------------------------------------- budget */
static void budget(void)
{
  int64_t p[60], w[60], m[60], c, sw = 0;
  int i;
  bouknap_item it[60];
  bouknap_problem P;
  bouknap_result res;
  static btype kbx[10 * 60];
  stype kbz[10];
  ref_rng r = {12};
  ks_status st;
  ref_gen01(&r, 6, 60, 1000, p, w);
  for (i = 0; i < 60; i++) { m[i] = 10; sw += 10 * w[i]; }
  c = sw / 2;
  for (i = 0; i < 60; i++) { it[i].p = p[i]; it[i].w = (itype) w[i]; it[i].m = (btype) m[i]; it[i].id = i; }
  P.n = 60; P.c = (itype) c; P.items = it;
  KS_SYM(bouknap_workspace_set_membudget)(ws, (size_t) 1 << 20);
  st = KS_SYM(bouknap_solve)(&P, ws, 0, 0, FALSE, 10, kbx, kbz, NULL, &res);
  if (st != KS_LIMIT || res.nbest != 0 || !res.stats.memstop) FAIL("budget: status %d nbest %d memstop %d", (int) st, res.nbest, res.stats.memstop);
  KS_SYM(bouknap_workspace_set_membudget)(ws, 0);
  { int64_t ref = ref_bknap(60, c, p, w, m, NULL);
    st = KS_SYM(bouknap_solve)(&P, ws, 0, 0, FALSE, 10, kbx, kbz, NULL, &res);
    if (st != KS_OK || res.nbest != 10 || kbz[0] != ref) FAIL("budget default: status %d kbz0 %lld ref %lld", (int) st, (long long) kbz[0], (long long) ref); }
  /* split refuses kbest >= 2 */
  if (KS_SYM(bouknap_solve_split)(&P, ws, 0, 0, FALSE, 2, kbx, kbz, NULL, &res) != KS_BADINPUT) FAIL("split kbest");
  /* plain-mode state budget, both engines: a 256-byte budget stops
     every run whose state buffers must grow */
  {
    static const int types[] = {3, 5, 8, 9, 11, 13};
    int64_t q[200], v[200], mm[200], cc, ref; int t, sp, hits = 0;
    static bouknap_item bi[200];
    bouknap_workspace *ws1 = KS_SYM(bouknap_workspace_alloc)(200, 1);
    for (t = 0; t < 6; t++) {
      int64_t s2 = 0;
      cc = ref_gen01(&r, types[t], 200, 2000, q, v);
      for (i = 0; i < 200; i++) { mm[i] = 1 + (int64_t) (ref_next(&r) % 5); s2 += mm[i] * v[i]; }
      cc = s2 / 3;
      ref = ref_bknap(200, cc, q, v, mm, NULL);
      for (sp = 0; sp < 2; sp++) {
        int64_t ps = 0, wsum = 0;
        for (i = 0; i < 200; i++) { bi[i].p = q[i]; bi[i].w = (itype) v[i]; bi[i].m = (btype) mm[i]; bi[i].id = i; }
        P.n = 200; P.c = (itype) cc; P.items = bi;
        KS_SYM(bouknap_workspace_set_membudget)(ws1, 256);
        st = sp ? KS_SYM(bouknap_solve_split)(&P, ws1, 0, 0, FALSE, 0, NULL, NULL, NULL, &res)
                : KS_SYM(bouknap_solve)(&P, ws1, 0, 0, FALSE, 0, NULL, NULL, NULL, &res);
        for (i = 0; i < 200; i++) { ps += bi[i].x * q[i]; wsum += bi[i].x * v[i]; }
        if (st == KS_LIMIT) {
          hits++;
          if (!res.stats.memstop || res.xvalid) FAIL("plain budget (split %d): memstop %d xvalid %d", sp, res.stats.memstop, res.xvalid);
        } else if (st != KS_OK || res.z != ref || ps != ref || wsum > cc) FAIL("plain budget (split %d): status %d", sp, (int) st);
        KS_SYM(bouknap_workspace_set_membudget)(ws1, 0);
        st = sp ? KS_SYM(bouknap_solve_split)(&P, ws1, 0, 0, FALSE, 0, NULL, NULL, NULL, &res)
                : KS_SYM(bouknap_solve)(&P, ws1, 0, 0, FALSE, 0, NULL, NULL, NULL, &res);
        if (st != KS_OK || res.z != ref || res.stats.memstop) FAIL("plain budget default (split %d): status %d", sp, (int) st);
      }
    }
    KS_SYM(bouknap_workspace_free)(ws1);
    if (hits == 0) FAIL("plain budget: no run reached the budget");
    printf("[%s] plain-mode budget: %d of 12 runs stopped with KS_LIMIT\n", KS_CFG_NAME, hits);
  }
  checks += 3;
}

/* incumbent harvesting of bouknap_solve_split. Every reported
   incumbent is a feasible count vector with x_i <= min(m_i, c / w_i), its value
   equals p·x, the values are strictly increasing within a call, none exceeds the
   optimum, and the call's own solution is unchanged by the callback. */
typedef struct { int n; const int64_t *p, *w, *m; int64_t c; stype last; long count, bad; } hctx;
static void hcb(void *ctx, const btype *x, stype z)
{
  hctx *h = (hctx *) ctx;
  int64_t ws = 0, ps = 0;
  int i;
  for (i = 0; i < h->n; i++) {
    if (x[i] < 0 || x[i] > capm(h->c, h->p[i], h->w[i], h->m[i])) h->bad++;
    ws += (int64_t) x[i] * h->w[i]; ps += (int64_t) x[i] * h->p[i];
  }
  if (ws > h->c || ps != z || (h->count > 0 && z <= h->last)) h->bad++;
  h->last = z; h->count++;
}
static void harvest(int count, uint64_t seed)
{
  static bouknap_item it[64];
  static int64_t p[64], w[64], m[64], x[64];
  ref_rng r = {seed};
  long total = 0, calls = 0;
  int k, i;
  for (k = 0; k < count; k++) {
    int n = (int) ref_uniform(&r, 1, k % 10 == 0 ? 60 : 12);
    int64_t c = ref_uniform(&r, 1, k % 3 == 0 ? 100000 : 1000), ref;
    bouknap_problem P;
    bouknap_result res, res0;
    hctx h;
    for (i = 0; i < n; i++) {
      w[i] = ref_uniform(&r, 1, c); p[i] = ref_uniform(&r, 0, k % 2 ? 1000000 : 100); m[i] = ref_uniform(&r, 1, 12);
    }
    ref = n <= 12 ? ref_bknap(n, c, p, w, m, x) : -1;
    for (i = 0; i < n; i++) { it[i].p = (ptype) p[i]; it[i].w = (itype) w[i]; it[i].m = (btype) m[i]; it[i].x = 0; it[i].id = i; }
    P.n = n; P.c = (itype) c; P.items = it;
    KS_SYM(bouknap_workspace_set_incumbent_cb)(ws, NULL, NULL);
    KS_SYM(bouknap_solve_split)(&P, ws, 0, 0, FALSE, 0, NULL, NULL, NULL, &res0);
    h.n = n; h.p = p; h.w = w; h.m = m; h.c = c; h.last = 0; h.count = 0; h.bad = 0;
    KS_SYM(bouknap_workspace_set_incumbent_cb)(ws, hcb, &h);
    KS_SYM(bouknap_solve_split)(&P, ws, 0, 0, FALSE, 0, NULL, NULL, NULL, &res);
    KS_SYM(bouknap_workspace_set_incumbent_cb)(ws, NULL, NULL);
    checks++; calls++; total += h.count;
    if (h.bad) FAIL("harvest %d: %ld bad incumbents of %ld", k, h.bad, h.count);
    if (res.status != res0.status || res.z != res0.z) FAIL("harvest %d: callback changed the result %lld vs %lld", k, (long long) res.z, (long long) res0.z);
    if (ref >= 0 && res.z != ref) FAIL("harvest %d: z %lld != ref %lld", k, (long long) res.z, (long long) ref);
    if (h.count > 0 && h.last > res.z) FAIL("harvest %d: incumbent %lld above the optimum %lld", k, (long long) h.last, (long long) res.z);
  }
  printf("[%s] harvest: %ld calls, %ld incumbents reported, failures %ld\n", KS_CFG_NAME, calls, total, fails);
}

int main(void)
{
  int ndiff = getenv("LBP_TEST_N") ? atoi(getenv("LBP_TEST_N")) : 20000;
  ws = KS_SYM(bouknap_workspace_alloc)(NMAX, 0);
  cws = KS_SYM(combo_workspace_alloc)(NMAX, 0);
  if (!ws || !cws) { fprintf(stderr, "alloc failed\n"); return 1; }
  ws_regress = KS_SYM(bouknap_workspace_alloc)(NMAX, 0);
  regression();
  pitfalls();
  printf("[%s] pitfalls: failures %ld\n", KS_CFG_NAME, fails);
  budget();
  differential(ndiff, 20261006);
  stress(ndiff / 20, 4242);
  kbest_check(ndiff / 4, 991);
  pricing();
  harvest(ndiff / 2, 20261007);
  KS_SYM(bouknap_workspace_free)(ws);
  KS_SYM(bouknap_workspace_free)(ws_regress);
  KS_SYM(combo_workspace_free)(cws);
  printf("[%s] %ld checks, %ld failures, max solve time %.3f s\n", KS_CFG_NAME, checks, fails, tmax);
  return fails ? 1 : 0;
}
