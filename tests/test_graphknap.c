/* test_graphknap.c —: graphknap against brute force (both configurations).
 * (i) value mode: random instances (n <= 7, m_i <= 3, c <= 40, profits 0..20) and thresholds around
 * the optimum: the kept arcs are exactly the arcs of the patterns (paths) with value >= thr;
 * (ii) load mode: the same with load >= thr;
 * (iii) reuse: a second member (value or load) filters the first graph: kept = arcs of the patterns
 * whose arcs are all in the first graph and that pass the second test;
 * (iv) compression: the source-terminal paths of the compressed graph are exactly the patterns whose
 * arcs are all kept (no duplicates), ids are topological, counts agree;
 * (v) memory cap -> KS_LIMIT capped, bad input, reuse mismatch.
 * LBP_TEST_N scales (i)-(iv) (default 12000 instances). */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "graphknap.h"

#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"   /* GCC 14 false positive on p1 (initialized) at -O3 */

static long fails, checks;
#define FAIL(...) do { fprintf(stderr, "FAIL[" KS_CFG_NAME "] " __VA_ARGS__); fputc('\n', stderr); fails++; } while (0)

#define NT 7
#define CMAX 40
#define MAXP 20000

static uint64_t rs = 88172645463325252ULL;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static int64_t uni(int64_t lo, int64_t hi) { return lo + (int64_t) (rnd() % (uint64_t) (hi - lo + 1)); }

static int n_;
static int64_t c_;
static graphknap_item it[NT];
static int8_t P[MAXP][NT];
static int np;

static void enumerate(void) {
  int8_t x[NT] = {0};
  np = 0;
  for (;;) {
    int64_t w = 0;
    for (int i = 0; i < n_; ++i) w += x[i] * (int64_t) it[i].w;
    if (w <= c_ && np < MAXP) memcpy(P[np++], x, NT);
    int i = 0;
    while (i < n_) {
      if (x[i] < it[i].m && x[i] < c_ / it[i].w) { x[i]++; break; }
      x[i] = 0;
      ++i;
    }
    if (i == n_) break;
  }
}
static int64_t val(const int8_t *x, const int64_t *p) { int64_t v = 0; for (int i = 0; i < n_; ++i) v += x[i] * p[i]; return v; }
static int64_t load(const int8_t *x) { int64_t v = 0; for (int i = 0; i < n_; ++i) v += x[i] * (int64_t) it[i].w; return v; }

/* arc sets as bit arrays [i][u][k] */
static uint8_t A1[NT][CMAX + 1][4], A2[NT][CMAX + 1][4];
static void arcsOf(const int8_t *x, uint8_t A[NT][CMAX + 1][4]) {
  int64_t u = 0;
  for (int i = 0; i < n_; ++i) { A[i][u][x[i]] = 1; u += x[i] * (int64_t) it[i].w; }
}
static int allIn(const int8_t *x, uint8_t A[NT][CMAX + 1][4]) {
  int64_t u = 0;
  for (int i = 0; i < n_; ++i) { if (!A[i][u][x[i]]) return 0; u += x[i] * (int64_t) it[i].w; }
  return 1;
}
static int compare(graphknap_workspace *ws, uint8_t A[NT][CMAX + 1][4], const char *what, int t) {
  int bad = 0;
  for (int i = 0; i < n_; ++i)
    for (int64_t u = 0; u <= c_; ++u)
      for (int k = 0; k <= 3; ++k) {
        const int got = KS_SYM(graphknap_kept)(ws, i, u, k);
        if (got != A[i][u][k]) bad = 1;
      }
  ++checks;
  if (bad) FAIL("%s %d: kept arcs differ from brute force", what, t);
  return !bad;
}

/* compressed paths by DFS */
static int nv_, na_;
static const graphknap_arc *arc_;
static int adjStart[4096], adjNext[65536];
static int8_t cur[NT];
static int npaths, dup;
static uint8_t seen[MAXP];
static int patIndex(const int8_t *x) {
  for (int q = 0; q < np; ++q) if (!memcmp(P[q], x, NT)) return q;
  return -1;
}
static void dfs(int v) {
  if (v == nv_ - 1) {
    const int q = patIndex(cur);
    ++npaths;
    if (q < 0) { dup = 1000; return; }
    if (seen[q]) dup++;
    seen[q] = 1;
    return;
  }
  for (int e = adjStart[v]; e >= 0; e = adjNext[e]) {
    const graphknap_arc *a = &arc_[e];
    if (a->type >= 0) cur[a->type] = (int8_t) (cur[a->type] + a->k);
    dfs(a->head);
    if (a->type >= 0) cur[a->type] = (int8_t) (cur[a->type] - a->k);
  }
}
static void checkCompressed(const graphknap_result *R, uint8_t A[NT][CMAX + 1][4], int t) {
  nv_ = (int) R->vertices;
  na_ = (int) R->carcs;
  arc_ = R->arc;
  ++checks;
  if (nv_ > 4096 || na_ > 65536) { FAIL("compress %d: too large for the test", t); return; }
  for (int v = 0; v < nv_; ++v) adjStart[v] = -1;
  int64_t items = 0;
  for (int e = na_ - 1; e >= 0; --e) {
    if (arc_[e].tail >= arc_[e].head || arc_[e].tail < 0 || arc_[e].head >= nv_) { FAIL("compress %d: arc %d not topological", t, e); return; }
    adjNext[e] = adjStart[arc_[e].tail];
    adjStart[arc_[e].tail] = e;
    items += arc_[e].type >= 0;
  }
  if (items != R->item_arcs) FAIL("compress %d: %lld item arcs vs kept %lld", t, (long long) items, (long long) R->item_arcs);
  memset(seen, 0, sizeof seen);
  memset(cur, 0, sizeof cur);
  npaths = 0;
  dup = 0;
  if (nv_ >= 2) dfs(0);
  int want = 0, missing = 0;
  for (int q = 0; q < np; ++q)
    if (allIn(P[q], A)) { ++want; if (!seen[q]) ++missing; }
  if (dup || missing || npaths != want) FAIL("compress %d: %d paths, %d wanted, %d missing, %d duplicates", t, npaths, want, missing, dup);
}

static void randomInstance(void) {
  n_ = (int) uni(1, NT);
  c_ = uni(1, CMAX);
  for (int i = 0; i < n_; ++i) {
    it[i].w = (itype) uni(1, c_ + 2 > CMAX ? CMAX : c_ + 2);
    it[i].m = (btype) uni(0, 3);
    it[i].p = (ptype) (uni(0, 4) == 0 ? 0 : uni(0, 20));
  }
}

static int64_t pickThr(int value, const int64_t *p) {
  int64_t best = 0;
  for (int q = 0; q < np; ++q) { const int64_t v = value ? val(P[q], p) : load(P[q]); if (v > best) best = v; }
  const int r = (int) uni(0, 5);
  if (r == 0) return best + 1;            /* nothing passes */
  if (r == 1) return uni(-3, 0);           /* everything passes */
  return best - uni(0, best / 2 + 1);
}

static void runOne(graphknap_workspace *ws, int t) {
  randomInstance();
  enumerate();
  int64_t p1[NT] = {0}, p2[NT] = {0};
  for (int i = 0; i < n_; ++i) p1[i] = it[i].p;
  const int m1 = (int) uni(0, 1), m2 = (int) uni(0, 1);   /* 0 value, 1 load */
  const int64_t t1 = pickThr(m1 == 0, p1);
  graphknap_problem Pb = {n_, (itype) c_, it, m1 == 0 ? GRAPHKNAP_VALUE : GRAPHKNAP_LOAD, (stype) t1, 0, 1, 0};
  graphknap_result R;
  ks_limits L = {0, 0};
  if (KS_SYM(graphknap_solve)(&Pb, ws, &L, &R) != KS_OK) { FAIL("solve %d: status %d", t, R.status); return; }
  memset(A1, 0, sizeof A1);
  for (int q = 0; q < np; ++q)
    if ((m1 == 0 ? val(P[q], p1) : load(P[q])) >= t1) arcsOf(P[q], A1);
  if (!compare(ws, A1, m1 == 0 ? "value" : "load", t)) return;
  checkCompressed(&R, A1, t);
  /* second member on the reduced graph */
  graphknap_item it2[NT];
  memcpy(it2, it, sizeof it2);
  for (int i = 0; i < n_; ++i) { it2[i].p = (ptype) uni(0, 20); p2[i] = it2[i].p; }
  const int64_t t2 = pickThr(m2 == 0, p2);
  graphknap_problem P2 = {n_, (itype) c_, it2, m2 == 0 ? GRAPHKNAP_VALUE : GRAPHKNAP_LOAD, (stype) t2, 1, 1, 0};
  if (KS_SYM(graphknap_solve)(&P2, ws, &L, &R) != KS_OK) { FAIL("reuse %d: status %d", t, R.status); return; }
  memset(A2, 0, sizeof A2);
  for (int q = 0; q < np; ++q)
    if (allIn(P[q], A1) && (m2 == 0 ? val(P[q], p2) : load(P[q])) >= t2) arcsOf(P[q], A2);
  if (!compare(ws, A2, "reuse", t)) return;
  checkCompressed(&R, A2, t);
}

int main(void) {
  long N = 12000;
  if (getenv("LBP_TEST_N")) N = atol(getenv("LBP_TEST_N"));
  graphknap_workspace *ws = KS_SYM(graphknap_workspace_alloc)();
  for (long t = 0; t < N; ++t) runOne(ws, (int) t);
  /* (v) memory cap, bad input, reuse mismatch */
  {
    graphknap_item one[2] = {{5, 1, 3}, {7, 2, 4}};
    graphknap_problem Pb = {2, 30, one, GRAPHKNAP_VALUE, 0, 0, 1, 64};
    graphknap_result R;
    ks_limits L = {0, 0};
    ++checks;
    if (KS_SYM(graphknap_solve)(&Pb, ws, &L, &R) != KS_LIMIT || !R.capped) FAIL("memory cap not reported");
    Pb.mem_bytes = 0;
    ++checks;
    if (KS_SYM(graphknap_solve)(&Pb, ws, &L, &R) != KS_OK) FAIL("small solve failed");
    graphknap_item other[2] = {{5, 1, 3}, {8, 2, 4}};
    graphknap_problem P2 = {2, 30, other, GRAPHKNAP_LOAD, 0, 1, 0, 0};
    ++checks;
    if (KS_SYM(graphknap_solve)(&P2, ws, &L, &R) != KS_BADINPUT) FAIL("reuse mismatch not rejected");
    graphknap_item bad[1] = {{0, 1, 3}};
    graphknap_problem P3 = {1, 30, bad, GRAPHKNAP_VALUE, 0, 0, 0, 0};
    ++checks;
    if (KS_SYM(graphknap_solve)(&P3, ws, &L, &R) != KS_BADINPUT) FAIL("w = 0 not rejected");
    graphknap_item neg[1] = {{3, 1, -1}};
    graphknap_problem P4 = {1, 30, neg, GRAPHKNAP_VALUE, 0, 0, 0, 0};
    ++checks;
    if (KS_SYM(graphknap_solve)(&P4, ws, &L, &R) != KS_BADINPUT) FAIL("negative profit not rejected");
  }
  KS_SYM(graphknap_workspace_free)(ws);
  printf("graphknap [%s]: %ld instances, %ld checks, %ld failures\n", KS_CFG_NAME, N, checks, fails);
  return fails ? 1 : 0;
}
