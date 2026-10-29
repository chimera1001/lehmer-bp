/* test_enumknap.c —: enumknap against brute force (both configurations).
 * (i) random instances (n <= 9, m_i <= 4, c <= 60), profits >= 0 with zeros, a few
 * negative ones, random terms (pair / count values of both signs, apart, together)
 * and thresholds around the optimum: the emitted set equals the brute-force set
 * {x != 0: x <= m, w·x <= c, rules hold, value >= thr}, every emitted pattern is
 * valid with its exact value, no duplicates, the order is deterministic (two runs);
 * (ii) max_patterns: |E| - 1 gives KS_LIMIT with capped = 1 and |E| - 1 patterns, |E|
 * gives KS_OK; the callback stop; max_nodes;
 * (iii) pricing-shaped: BPP-like weights with scaled duals (2^30 scale), thresholds at
 * S (1 - beta) - N_max for beta in {0, 0.02, 0.05}: emitted set = brute force;
 * (iv) bad input / overflow.
 * (i) and (iii) run with both bounds: the DP bound (default) and Dantzig only (dp_cells < 0).
 * LBP_TEST_N scales (i) (default 12000). */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "enumknap.h"
#include "ref_knap.h"

static enumknap_workspace *ws;
static long fails, checks;
#define FAIL(...) do { fprintf(stderr, "FAIL[" KS_CFG_NAME "] " __VA_ARGS__); fputc('\n', stderr); fails++; } while (0)

#define NE 12
#define MAXE 400000

typedef struct { int8_t x[NE]; int64_t v; } pat;
static pat bf[MAXE], got[MAXE], got2[MAXE];
static int nbf, ngot, ngot2;

static int n_;
static enumknap_item it[NE];
static enumknap_term tm[64];
static int nt;
static int64_t thr_;
static int64_t dpCells;   /* 0: DP bound (default), -1: Dantzig only */

static int64_t valueOf(const int8_t *x, int *ok) {
  int64_t v = 0;
  *ok = 1;
  for (int i = 0; i < n_; ++i) v += (int64_t) x[i] * it[i].p;
  for (int q = 0; q < nt; ++q) {
    const enumknap_term *T = &tm[q];
    switch (T->kind) {
      case ENUMKNAP_PAIR: if (x[T->i] >= 1 && x[T->j] >= 1) v += T->v; break;
      case ENUMKNAP_COUNT: if (x[T->i] >= T->k) v += T->v; break;
      case ENUMKNAP_APART: if (x[T->i] >= 1 && x[T->j] >= 1) *ok = 0; break;
      default: if ((x[T->i] >= 1) != (x[T->j] >= 1)) *ok = 0; break;
    }
  }
  return v;
}

static void brute(int64_t c) {
  int8_t x[NE] = {0};
  nbf = 0;
  for (;;) {
    int64_t w = 0;
    int nz = 0;
    for (int i = 0; i < n_; ++i) { w += x[i] * (int64_t) it[i].w; nz |= x[i] != 0; }
    int ok;
    const int64_t v = valueOf(x, &ok);
    if (nz && ok && w <= c && v >= thr_ && nbf < MAXE) { memcpy(bf[nbf].x, x, NE); bf[nbf].v = v; ++nbf; }
    int i;
    for (i = 0; i < n_; ++i) { if (++x[i] <= it[i].m) break; x[i] = 0; }
    if (i == n_) break;
  }
}

typedef struct { pat *buf; int *cnt; int64_t c; int stopAt; } ectx;

static int emit(void *ctx, int32_t nnz, const int32_t *idx, const btype *cnt, stype value) {
  ectx *E = ctx;
  if (*E->cnt >= MAXE) return 1;
  pat *P = &E->buf[(*E->cnt)++];
  memset(P->x, 0, NE);
  int64_t w = 0;
  for (int q = 0; q < nnz; ++q) {
    if (idx[q] < 0 || idx[q] >= n_ || (q > 0 && idx[q] <= idx[q - 1]) || cnt[q] <= 0 || cnt[q] > it[idx[q]].m) {
      FAIL("emit: bad sparse entry");
      return 1;
    }
    P->x[idx[q]] = (int8_t) cnt[q];
    w += (int64_t) cnt[q] * it[idx[q]].w;
  }
  int ok;
  P->v = valueOf(P->x, &ok);
  if (!ok || w > E->c || P->v != (int64_t) value || value < thr_) FAIL("emit: invalid pattern (ok %d w %lld c %lld v %lld rep %lld)", ok, (long long) w, (long long) E->c, (long long) P->v, (long long) value);
  return E->stopAt > 0 && *E->cnt >= E->stopAt;
}

static int cmpPat(const void *a, const void *b) { return memcmp(((const pat *) a)->x, ((const pat *) b)->x, NE); }

static ks_status run(int64_t c, int64_t maxp, pat *buf, int *cnt, int stopAt, uint64_t maxNodes, enumknap_result *r) {
  ectx E = {buf, cnt, c, stopAt};
  *cnt = 0;
  enumknap_problem P = {n_, (itype) c, it, nt, tm, (stype) thr_, maxp, emit, &E, dpCells};
  ks_limits L = {maxNodes, 0};
  return KS_SYM(enumknap_solve)(&P, ws, &L, r);
}

static void compare(const char *what, long t) {
  qsort(bf, (size_t) nbf, sizeof(pat), cmpPat);
  pat *g = malloc(sizeof(pat) * (size_t) (ngot > 0 ? ngot : 1));
  memcpy(g, got, sizeof(pat) * (size_t) ngot);
  qsort(g, (size_t) ngot, sizeof(pat), cmpPat);
  ++checks;
  int dup = 0;
  for (int q = 1; q < ngot; ++q) dup |= cmpPat(&g[q - 1], &g[q]) == 0;
  if (dup) FAIL("%s %ld: duplicate pattern", what, t);
  if (ngot != nbf) FAIL("%s %ld: %d patterns vs brute force %d (thr %lld)", what, t, ngot, nbf, (long long) thr_);
  else
    for (int q = 0; q < nbf; ++q)
      if (cmpPat(&g[q], &bf[q])) { FAIL("%s %ld: pattern sets differ", what, t); break; }
  free(g);
}

static void testRandom(long N, ref_rng *R) {
  long withTerms = 0, total = 0, capped = 0;
  for (long t = 0; t < N; ++t) {
    n_ = (int) ref_uniform(R, 1, 9);
    const int64_t c = ref_uniform(R, 5, 60);
    for (int i = 0; i < n_; ++i) {
      it[i].w = (itype) ref_uniform(R, 1, c);
      it[i].m = (btype) ref_uniform(R, 0, 4);
      const int64_t u = ref_uniform(R, 0, 9);
      it[i].p = u == 0 ? 0 : u == 1 ? -ref_uniform(R, 1, 20) : ref_uniform(R, 1, 100);
    }
    nt = 0;
    const int want = n_ >= 2 ? (int) ref_uniform(R, 0, 6) : (int) ref_uniform(R, 0, 2);
    for (int q = 0; q < want; ++q) {
      enumknap_term T;
      T.kind = (int32_t) ref_uniform(R, 0, 3);
      T.i = (int32_t) ref_uniform(R, 0, n_ - 1);
      T.j = (int32_t) ref_uniform(R, 0, n_ - 1);
      T.k = (btype) ref_uniform(R, 1, 3);
      T.v = ref_uniform(R, -60, 60);
      if (T.kind != ENUMKNAP_COUNT && (n_ < 2 || T.i == T.j)) continue;
      if (T.kind == ENUMKNAP_COUNT) T.j = T.i;
      tm[nt++] = T;
    }
    withTerms += nt > 0;
    /* threshold around the optimum value */
    thr_ = -1000000;
    brute(c);
    int64_t best = -1000000;
    for (int q = 0; q < nbf; ++q) if (bf[q].v > best) best = bf[q].v;
    const int mode = (int) ref_uniform(R, 0, 4);
    thr_ = mode == 0 ? -1000000 : mode == 1 ? best : best - ref_uniform(R, 0, best > 0 ? best : 50);
    brute(c);
    enumknap_result r;
    ks_status s = run(c, 0, got, &ngot, 0, 0, &r);
    if (s != KS_OK) { FAIL("random %ld: status %d", t, s); continue; }
    if (r.count != ngot) FAIL("random %ld: count %lld vs emitted %d", t, (long long) r.count, ngot);
    compare("random", t);
    total += ngot;
    /* determinism */
    run(c, 0, got2, &ngot2, 0, 0, &r);
    ++checks;
    if (ngot2 != ngot || memcmp(got, got2, sizeof(pat) * (size_t) ngot)) FAIL("random %ld: second run differs", t);
    /* cap */
    if (nbf >= 2) {
      ks_status s1 = run(c, nbf - 1, got2, &ngot2, 0, 0, &r);
      ++checks;
      if (s1 != KS_LIMIT || !r.capped || ngot2 != nbf - 1) FAIL("random %ld: cap |E|-1: status %d capped %d got %d of %d", t, s1, r.capped, ngot2, nbf);
      s1 = run(c, nbf, got2, &ngot2, 0, 0, &r);
      ++checks;
      if (s1 != KS_OK || r.capped || ngot2 != nbf) FAIL("random %ld: cap |E|: status %d capped %d", t, s1, r.capped);
      s1 = run(c, 0, got2, &ngot2, 1, 0, &r);
      ++checks;
      if (s1 != KS_LIMIT || !r.stopped || ngot2 != 1) FAIL("random %ld: callback stop", t);
      ++capped;
    }
  }
  printf("enumknap[%s] random (%s bound): %ld instances (%ld with terms), %ld patterns, %ld cap checks\n", KS_CFG_NAME,
         dpCells < 0 ? "Dantzig" : "DP", N, withTerms, total, capped);
}

/* pricing-shaped: duals pi_i ~ w_i / c perturbed, scaled by 2^30; thr = floor(S (1 - beta)) - N_max */
static void testPricing(long N, ref_rng *R) {
  long total = 0;
  for (long t = 0; t < N; ++t) {
    n_ = (int) ref_uniform(R, 3, 9);
    const int64_t c = ref_uniform(R, 100, 1000);
    int64_t nmax = 0, left = c;
    for (int i = 0; i < n_; ++i) {
      it[i].w = (itype) ref_uniform(R, c / 10 + 1, c / 2);
      it[i].m = (btype) ref_uniform(R, 1, 4);
    }
    /* N_max: greedy count of the smallest weights */
    {
      int64_t ws_[NE], ms[NE];
      for (int i = 0; i < n_; ++i) { ws_[i] = it[i].w; ms[i] = it[i].m; }
      for (int a = 0; a < n_; ++a) for (int b = a + 1; b < n_; ++b) if (ws_[b] < ws_[a]) { int64_t x = ws_[a]; ws_[a] = ws_[b]; ws_[b] = x; x = ms[a]; ms[a] = ms[b]; ms[b] = x; }
      for (int i = 0; i < n_; ++i) for (int64_t k = 0; k < ms[i] && ws_[i] <= left; ++k) { left -= ws_[i]; ++nmax; }
    }
    const double S = (double) (1LL << 30);
    for (int i = 0; i < n_; ++i) {
      const double pi = (double) it[i].w / (double) c * (0.9 + 0.2 * (double) ref_uniform(R, 0, 1000) / 1000.0);
      it[i].p = (ptype) (pi * S);
    }
    nt = 0;
    if (n_ >= 2 && ref_uniform(R, 0, 1)) {   /* one pair-dual term and one Ryan-Foster rule */
      tm[nt++] = (enumknap_term) {ENUMKNAP_PAIR, 0, 1, 1, (ptype) (0.05 * S)};
      tm[nt++] = (enumknap_term) {ENUMKNAP_APART, 1, 2 % n_ == 1 ? 0 : 2 % n_, 1, 0};
      if (tm[1].i == tm[1].j) nt = 1;
    }
    const double betas[3] = {0.0, 0.02, 0.05};
    for (int b = 0; b < 3; ++b) {
      thr_ = (int64_t) (S * (1.0 - betas[b])) - nmax;
      brute(c);
      enumknap_result r;
      if (run(c, 0, got, &ngot, 0, 0, &r) != KS_OK) { FAIL("pricing %ld: status", t); continue; }
      compare("pricing", t);
      total += ngot;
    }
  }
  printf("enumknap[%s] pricing-shaped (%s bound): %ld instances x 3 thresholds, %ld patterns\n", KS_CFG_NAME, dpCells < 0 ? "Dantzig" : "DP", N, total);
}

static void testApi(void) {
  enumknap_result r;
  n_ = 2;
  it[0] = (enumknap_item) {5, 3, 2};
  it[1] = (enumknap_item) {4, 0, 1};   /* w = 0: bad input */
  nt = 0;
  thr_ = 0;
  ++checks;
  if (run(10, 0, got, &ngot, 0, 0, &r) != KS_BADINPUT) FAIL("api: w = 0 accepted");
  it[1].w = 2;
  tm[0] = (enumknap_term) {ENUMKNAP_PAIR, 0, 0, 1, 1};
  nt = 1;
  ++checks;
  if (run(10, 0, got, &ngot, 0, 0, &r) != KS_BADINPUT) FAIL("api: pair with i = j accepted");
  tm[0] = (enumknap_term) {ENUMKNAP_COUNT, 0, 0, 0, 1};
  ++checks;
  if (run(10, 0, got, &ngot, 0, 0, &r) != KS_BADINPUT) FAIL("api: count with k = 0 accepted");
  nt = 0;
  it[0].p = (ptype) (KS_PTYPE_MAX / 2);
  ++checks;
  if (run(10, 0, got, &ngot, 0, 0, &r) != KS_OVERFLOW) FAIL("api: overflow not detected");
  it[0].p = 5;
  thr_ = -100;
  ++checks;
  if (run(10, 0, got, &ngot, 0, 2, &r) != KS_LIMIT || !r.limit) FAIL("api: max_nodes not honoured");
  ++checks;
  if (run(10, 0, got, &ngot, 0, 0, &r) != KS_OK || ngot != 5) FAIL("api: all patterns of (3x2, 2x1) at c 10: %d (5 expected)", ngot);
  n_ = 0;
  ++checks;
  if (run(10, 0, got, &ngot, 0, 0, &r) != KS_OK || ngot != 0) FAIL("api: n = 0");
}

int main(void) {
  const char *e = getenv("LBP_TEST_N");
  const long N = e ? atol(e) : 12000;
  ws = KS_SYM(enumknap_workspace_alloc)(4, 4);   /* grows on demand */
  ref_rng R = {20261007ULL};
  for (int mode = 0; mode < 2; ++mode) {
    dpCells = mode == 0 ? 0 : -1;
    testRandom(N, &R);
    testPricing(N / 4, &R);
  }
  dpCells = 0;
  testApi();
  KS_SYM(enumknap_workspace_free)(ws);
  printf("enumknap[%s]: %ld checks, %ld failures\n", KS_CFG_NAME, checks, fails);
  return fails ? 1 : 0;
}
