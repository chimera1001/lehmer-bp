/* test_ssknap.c — Part A: ssknap against brute force (both variants,
 * both configurations). LBP_TEST_N scales the random sets (default 12000). */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ssknap.h"
#include "ref_knap.h"

static ssknap_workspace *ws;
static long fails, checks;
#define FAIL(...) do { fprintf(stderr, "FAIL[" KS_CFG_NAME "] " __VA_ARGS__); fputc('\n', stderr); fails++; } while (0)

#define NB 8
#define CB 200

/* pattern order: profit, load, lexicographically larger non-increasing weight sequence */
static int lexcmp(int n, const int64_t *w, const int64_t *xa, const int64_t *xb)
{
  /* compare the sorted (non-increasing) weight multisets */
  int64_t sa[64], sb[64];
  int na = 0, nb = 0, i, k;
  for (i = 0; i < n; i++) { for (k = 0; k < xa[i]; k++) sa[na++] = w[i]; for (k = 0; k < xb[i]; k++) sb[nb++] = w[i]; }
  for (i = 0; i < na; i++) for (k = i + 1; k < na; k++) if (sa[k] > sa[i]) { int64_t t = sa[i]; sa[i] = sa[k]; sa[k] = t; }
  for (i = 0; i < nb; i++) for (k = i + 1; k < nb; k++) if (sb[k] > sb[i]) { int64_t t = sb[i]; sb[i] = sb[k]; sb[k] = t; }
  for (i = 0; i < na && i < nb; i++) if (sa[i] != sb[i]) return sa[i] > sb[i] ? 1 : -1;
  return na > nb ? 1 : na < nb ? -1 : 0;
}

/* brute force: best pattern (under the order) for every capacity 0..c */
static void brute(int n, int64_t c, const int64_t *w, const int64_t *m, const double *p,
                  double *bestp, int64_t *bestl, int64_t (*bestx)[NB], unsigned char *reach)
{
  int64_t x[NB] = {0}, C;
  int i;
  for (C = 0; C <= c; C++) { bestp[C] = -1; bestl[C] = -1; reach[C] = 0; }
  for (;;) {
    double ps = 0; int64_t ws_ = 0;
    for (i = 0; i < n; i++) { ps += (double) x[i] * p[i]; ws_ += x[i] * w[i]; }
    if (ws_ <= c) {
      reach[ws_] = 1;
      for (C = ws_; C <= c; C++) {
        int better = ps > bestp[C] || (ps == bestp[C] && (ws_ > bestl[C] || (ws_ == bestl[C] && lexcmp(n, w, x, bestx[C]) > 0)));
        if (better) { bestp[C] = ps; bestl[C] = ws_; memcpy(bestx[C], x, sizeof(x)); }
      }
    }
    for (i = 0; i < n; i++) { if (++x[i] <= m[i]) break; x[i] = 0; }
    if (i == n) break;
  }
}

static void random_check(int count, uint64_t seed)
{
  static double bp[CB + 1], f[CB + 1];
  static int64_t bl[CB + 1], bx[CB + 1][NB];
  static unsigned char reach[CB + 1];
  uint64_t rb[CB / 64 + 2];
  ref_rng r = {seed};
  int k, i, v;
  long f0 = fails, ties = 0;
  for (k = 0; k < count; k++) {
    int n = (int) ref_uniform(&r, 1, 6), integral = k % 2 == 0;
    int64_t w[NB], m[NB], c = ref_uniform(&r, 0, CB), C;
    double p[NB];
    ssknap_item it[NB];
    ssknap_problem P;
    for (i = 0; i < n; i++) {
      w[i] = ref_uniform(&r, 0, 40); if (k % 7 == 0 && i == 0) w[i] = 0;
      m[i] = ref_uniform(&r, k % 5 == 0 ? 0 : 1, 3);
      p[i] = integral ? (double) ref_uniform(&r, 0, 6)            /* many exact ties */
                      : (double) ref_uniform(&r, 0, 1000000) / 997.0;
      if (k % 11 == 0) p[i] = (double) w[i];                      /* s = 1 */
      it[i].w = (itype) w[i]; it[i].m = (btype) m[i]; it[i].p = p[i]; it[i].id = i;
    }
    /* duplicate weights break the lex order only between equal sequences: keep weights distinct */
    for (i = 1; i < n; i++) { int q; for (q = 0; q < i; q++) if (w[q] == w[i]) { w[i] += 41 + i; it[i].w = (itype) w[i]; q = -1; } }
    P.n = n; P.c = (itype) c; P.items = it;
    brute(n, c, w, m, p, bp, bl, bx, reach);
    for (v = 0; v < 2; v++) {
      KS_SYM(ssknap_set_variant)(ws, v ? SSKNAP_QUEUE : SSKNAP_SPLIT);
      if (KS_SYM(ssknap_table)(&P, ws, f) != KS_OK) { FAIL("table status k=%d", k); continue; }
      checks++;
      for (C = 0; C <= c; C++) {
        btype x[NB];
        double tol = integral ? 0 : 1e-9 * (1 + fabs(bp[C]));
        if (fabs(f[C] - bp[C]) > tol) { FAIL("k=%d v=%d C=%lld f=%.9g brute=%.9g", k, v, (long long) C, f[C], bp[C]); break; }
        if (C > 0 && f[C] < f[C - 1]) { FAIL("k=%d f not monotone", k); break; }
        if (KS_SYM(ssknap_backtrack)(ws, (itype) C, x) != KS_OK) { FAIL("k=%d backtrack status", k); break; }
        {
          double ps = 0; int64_t wsum = 0, xx[NB];
          for (i = 0; i < n; i++) { if (x[i] < 0 || x[i] > m[i] || (x[i] > 0 && w[i] > c)) FAIL("k=%d x out of range", k); ps += (double) x[i] * p[i]; wsum += x[i] * w[i]; xx[i] = x[i]; }
          if (wsum > C) { FAIL("k=%d v=%d C=%lld infeasible (load %lld)", k, v, (long long) C, (long long) wsum); break; }
          if (fabs(ps - f[C]) > 1e-9 * (1 + fabs(f[C]))) { FAIL("k=%d v=%d C=%lld pattern value %.9g != f %.9g", k, v, (long long) C, ps, f[C]); break; }
          /* exact pattern (tie-breaking) when profits are integral (exact sums) */
          if (integral && (wsum != bl[C] || lexcmp(n, w, xx, bx[C]) != 0)) {
            FAIL("k=%d v=%d C=%lld tie-break: load %lld vs %lld, lex %d", k, v, (long long) C, (long long) wsum, (long long) bl[C], lexcmp(n, w, xx, bx[C]));
            break;
          }
          if (integral && wsum == bl[C]) ties++;
        }
      }
    }
    KS_SYM(ssknap_set_variant)(ws, SSKNAP_SPLIT);
    if (KS_SYM(ssknap_subsetsum)(&P, ws, rb) != KS_OK) { FAIL("subsetsum status"); continue; }
    for (C = 0; C <= c; C++) if (((rb[C / 64] >> (C % 64)) & 1) != reach[C]) { FAIL("k=%d subsetsum C=%lld", k, (long long) C); break; }
    checks++;
    /* SS-1 by bitsets: max load at c, lex-max among max-load patterns */
    {
      double pw[NB];
      btype x[NB];
      int64_t xx[NB], wsum = 0;
      itype ld = -1;
      ssknap_item it2[NB];
      ssknap_problem P2 = P;
      for (i = 0; i < n; i++) { pw[i] = (double) w[i]; it2[i] = it[i]; it2[i].p = pw[i]; }
      P2.items = it2;
      brute(n, c, w, m, pw, bp, bl, bx, reach);
      if (KS_SYM(ssknap_subsetsum_best)(&P2, ws, x, &ld) != KS_OK) { FAIL("k=%d subsetsum_best status", k); continue; }
      for (i = 0; i < n; i++) { xx[i] = x[i]; wsum += x[i] * w[i]; if (x[i] < 0 || x[i] > m[i]) FAIL("k=%d subsetsum_best x range", k); }
      if (wsum != ld || ld != bl[c] || lexcmp(n, w, xx, bx[c]) != 0)
        FAIL("k=%d subsetsum_best: load %lld (reported %lld) brute %lld lex %d", k, (long long) wsum, (long long) ld, (long long) bl[c], lexcmp(n, w, xx, bx[c]));
      checks++;
    }
  }
  printf("[%s] brute force: %d instances (both variants, every capacity; %ld exact profit+load ties checked; bitset SS-1 pattern vs brute force), failures %ld\n", KS_CFG_NAME, count, ties, fails - f0);
}

/* larger instances: split vs queue values (and patterns with integral profits),
   s = 1: f[C] = max reachable load <= C (subset sum) */
static void larger(int count, uint64_t seed)
{
  ref_rng r = {seed};
  int k, i;
  long f0 = fails;
  static double f1[100001], f2[100001];
  static uint64_t rb[100001 / 64 + 2];
  for (k = 0; k < count; k++) {
    int n = (int) ref_uniform(&r, 10, 120), integral = k % 2;
    int64_t c = ref_uniform(&r, 100, k % 10 == 0 ? 100000 : 5000), C, best = 0;
    static ssknap_item it[200];
    static btype x1[200], x2[200];
    ssknap_problem P;
    int s1 = k % 3 == 0;
    for (i = 0; i < n; i++) {
      it[i].w = (itype) ref_uniform(&r, 1, c / 3 + 1);
      it[i].m = (btype) ref_uniform(&r, 1, 12);
      it[i].p = s1 ? (double) it[i].w : integral ? (double) ref_uniform(&r, 0, 50) : pow((double) it[i].w, 1.5);
      it[i].id = i;
    }
    P.n = n; P.c = (itype) c; P.items = it;
    KS_SYM(ssknap_set_variant)(ws, SSKNAP_SPLIT);
    KS_SYM(ssknap_table)(&P, ws, f1); KS_SYM(ssknap_backtrack)(ws, P.c, x1);
    KS_SYM(ssknap_set_variant)(ws, SSKNAP_QUEUE);
    KS_SYM(ssknap_table)(&P, ws, f2); KS_SYM(ssknap_backtrack)(ws, P.c, x2);
    checks++;
    for (C = 0; C <= c; C++) if (fabs(f1[C] - f2[C]) > 1e-9 * (1 + fabs(f1[C]))) { FAIL("larger k=%d C=%lld split %.12g queue %.12g", k, (long long) C, f1[C], f2[C]); break; }
    if (integral || s1) for (i = 0; i < n; i++) if (x1[i] != x2[i]) { FAIL("larger k=%d: split and queue patterns differ (integral profits)", k); break; }
    if (s1) {
      KS_SYM(ssknap_set_variant)(ws, SSKNAP_SPLIT);
      KS_SYM(ssknap_subsetsum)(&P, ws, rb);
      for (C = 0; C <= c; C++) {
        if ((rb[C / 64] >> (C % 64)) & 1) best = C;
        if (f1[C] != (double) best) { FAIL("larger k=%d s=1: f[%lld]=%.0f, max reachable %lld", k, (long long) C, f1[C], (long long) best); break; }
      }
      { itype ld; static btype x3[200];   /* bitset SS-1 = ssknap with p = w, pattern included */
        if (KS_SYM(ssknap_subsetsum_best)(&P, ws, x3, &ld) != KS_OK || ld != best) FAIL("larger k=%d subsetsum_best load", k);
        for (i = 0; i < n; i++) if (x3[i] != x1[i]) { FAIL("larger k=%d subsetsum_best pattern differs from ssknap", k); break; } }
    }
  }
  KS_SYM(ssknap_set_variant)(ws, SSKNAP_SPLIT);
  printf("[%s] larger (split vs queue, s=1 vs subset sum): %d instances, failures %ld\n", KS_CFG_NAME, count, fails - f0);
}

static void api(void)
{
  ssknap_item it[2] = {{3, 1, 1.0, 0}, {4, 1, NAN, 1}};
  ssknap_problem P = {2, 10, it};
  btype x[2];
  double z;
  itype load;
  if (KS_SYM(ssknap_table)(&P, ws, NULL) != KS_BADINPUT) FAIL("NaN profit accepted");
  it[1].p = -1;
  if (KS_SYM(ssknap_solve)(&P, ws, x, &z, &load) != KS_OK || x[1] != 0 || x[0] != 1 || z != 1.0 || load != 3) FAIL("negative profit item");
  P.c = -1;
  if (KS_SYM(ssknap_table)(&P, ws, NULL) != KS_BADINPUT) FAIL("c < 0");
  checks += 3;
}

int main(void)
{
  int nr = getenv("LBP_TEST_N") ? atoi(getenv("LBP_TEST_N")) : 12000;
  ws = KS_SYM(ssknap_workspace_alloc)(256, 100000);
  api();
  random_check(nr, 3003);
  larger(nr / 20, 3004);
  KS_SYM(ssknap_workspace_free)(ws);
  printf("[%s] %ld checks, %ld failures\n", KS_CFG_NAME, checks, fails);
  return fails ? 1 : 0;
}
