/* test_fknap.c — fknap against references (both configurations).
 * (i) exhaustive enumeration, n <= 12, m_i <= 3, forbidden sets drawn from the
 * reference's top-10 patterns (plus random and infeasible rows); profits
 * include zeros and negatives (the p <= 0 rerun rule); fknap_solve, the
 * K-best list with forbids (positive profits), and fknap_bb.
 * (ii) K-best with nforbid = 0 vs the enumeration over the items with p > 0.
 * (iii) pricing-shaped: BPP instances with scaled "w/c" duals (profits <= 1e5 per
 * pattern), forbid the top 1..5 patterns of bouknap's K-best; the answer must
 * equal the best non-forbidden pattern of a profit-indexed DP enumeration.
 * (iv) API: budget, limits, bad input.
 * LBP_TEST_N scales (i) (default 20000). */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "fknap.h"
#include "bouknap.h"
#include "ref_knap.h"

static fknap_workspace *ws;
static long fails, checks;
#define FAIL(...) do { fprintf(stderr, "FAIL[" KS_CFG_NAME "] " __VA_ARGS__); fputc('\n', stderr); fails++; } while (0)

#define NE 12
#define MAXPAT 300000

/* ------------------------------------------------------------ enumeration */
typedef struct { int64_t p, w; int8_t x[NE]; } pat;
static pat pats[MAXPAT];
static int npats;

static void enumerate(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m)
{
  int8_t x[NE] = {0};
  int i;
  npats = 0;
  for (;;) {
    int64_t ws_ = 0, ps = 0;
    for (i = 0; i < n; i++) { ws_ += x[i] * w[i]; ps += x[i] * p[i]; }
    if (ws_ <= c && npats < MAXPAT) { pats[npats].p = ps; pats[npats].w = ws_; memcpy(pats[npats].x, x, sizeof(x)); npats++; }
    for (i = 0; i < n; i++) { if (++x[i] <= m[i]) break; x[i] = 0; }
    if (i == n) break;
  }
}

static int cmp_pat(const void *a, const void *b)
{
  const pat *x = a, *y = b;
  return x->p > y->p ? -1 : x->p < y->p ? 1 : 0;
}

static int isrow(const btype *F, int nf, int n, const int8_t *x)
{
  int r, i;
  for (r = 0; r < nf; r++) {
    for (i = 0; i < n; i++) if (F[(size_t) r * n + i] != x[i]) break;
    if (i == n) return 1;
  }
  return 0;
}

static int isrowb(const btype *F, int nf, int n, const btype *x)
{
  int8_t y[NE];
  int i;
  for (i = 0; i < n; i++) { if (x[i] < 0 || x[i] > 127) return 0; y[i] = (int8_t) x[i]; }
  return isrow(F, nf, n, y);
}

/* x valid for (n, c, p, w, m) with value z? */
static int validx(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, const btype *x, int64_t z)
{
  int64_t ws_ = 0, ps = 0;
  int i;
  for (i = 0; i < n; i++) { if (x[i] < 0 || x[i] > m[i]) return 0; ws_ += x[i] * w[i]; ps += x[i] * p[i]; }
  return ws_ <= c && ps == z;
}

/* ------------------------------------------------------------ (i) + (ii) */
static void exhaustive(int count, uint64_t seed)
{
  ref_rng r = {seed};
  long f0 = fails, reran = 0, bites = 0, kb = 0;
  int k, i;
  static btype F[40 * NE], kbx[16 * NE];
  stype kbz[16];
  int32_t nb;
  for (k = 0; k < count; k++) {
    int n = (int) ref_uniform(&r, 1, NE), nf = 0, posonly = k % 3 == 0;
    int64_t p[NE], w[NE], m[NE], c, prodm = 1;
    fknap_item it[NE];
    fknap_problem P;
    fknap_result res;
    int64_t refbest = 0;
    int found = 0;
    for (i = 0; i < n; i++) {
      m[i] = ref_uniform(&r, k % 7 == 0 ? 0 : 1, 3);
      while (prodm * (m[i] + 1) > 70000 && m[i] > 0) m[i]--;
      prodm *= m[i] + 1;
      w[i] = ref_uniform(&r, k % 13 == 0 && i == 0 ? 0 : 1, 30);
      p[i] = ref_uniform(&r, 0, 40);
      if (!posonly) {
        int u = (int) ref_uniform(&r, 0, 19);
        if (u == 0) p[i] = 0; else if (u == 1) p[i] = -ref_uniform(&r, 1, 10);
      } else if (p[i] == 0) p[i] = 1;
    }
    c = ref_uniform(&r, 0, 60);
    enumerate(n, c, p, w, m);
    qsort(pats, (size_t) npats, sizeof(pat), cmp_pat);
    /* forbidden: random subset of the top-10, sometimes a random row and an infeasible row */
    for (i = 0; i < npats && i < 10; i++)
      if (ref_uniform(&r, 0, 2) > 0) { int q; for (q = 0; q < n; q++) F[(size_t) nf * n + q] = pats[i].x[q]; nf++; }
    if (k % 5 == 0) { int q; for (q = 0; q < n; q++) F[(size_t) nf * n + q] = (btype) ref_uniform(&r, 0, 3); nf++; }
    if (k % 9 == 0) { int q; for (q = 0; q < n; q++) F[(size_t) nf * n + q] = (btype) (m[q] + 1); nf++; }
    for (i = 0; i < npats; i++) if (!isrow(F, nf, n, pats[i].x)) { refbest = pats[i].p; found = 1; break; }
    if (found && npats > 0 && refbest < pats[0].p) bites++;
    for (i = 0; i < n; i++) { it[i].p = p[i]; it[i].w = (itype) w[i]; it[i].m = (btype) m[i]; it[i].id = i; }
    P.n = n; P.c = (itype) c; P.items = it; P.nforbid = nf; P.forbid = F;
    checks++;
    if (KS_SYM(fknap_solve)(&P, ws, 0, NULL, NULL, NULL, NULL, &res) != KS_OK) { FAIL("k=%d status %d", k, (int) res.status); continue; }
    if (res.stats.reran) reran++;
    if (!found) { if (res.xvalid) FAIL("k=%d: everything forbidden but fknap returned z=%lld", k, (long long) res.z); }
    else {
      btype x[NE];
      for (i = 0; i < n; i++) x[i] = it[i].x;
      if (!res.xvalid || res.z != refbest) { FAIL("k=%d: fknap z=%lld (xvalid %d) ref %lld (nf %d, n %d, c %lld)", k, (long long) res.z, res.xvalid, (long long) refbest, nf, n, (long long) c); continue; }
      if (!validx(n, c, p, w, m, x, res.z)) FAIL("k=%d: invalid x", k);
      if (isrowb(F, nf, n, x)) FAIL("k=%d: forbidden x returned", k);
    }
    /* branch-and-bound fallback on the same instance */
    for (i = 0; i < n; i++) it[i].x = 0;
    checks++;
    if (KS_SYM(fknap_bb)(&P, ws, NULL, &res) != KS_OK) FAIL("k=%d bb status", k);
    else if (found != (int) res.xvalid || (found && res.z != refbest)) FAIL("k=%d: bb z=%lld ref %lld", k, (long long) res.z, (long long) refbest);
    else if (found) {
      btype x[NE];
      for (i = 0; i < n; i++) x[i] = it[i].x;
      if (!validx(n, c, p, w, m, x, res.z) || isrowb(F, nf, n, x)) FAIL("k=%d: bb x invalid or forbidden", k);
    }
    /* K-best with forbids (positive profits: no p <= 0 items in play) */
    if (posonly) {
      int K = (int) ref_uniform(&r, 1, 8), got = 0;
      int64_t refz[16];
      for (i = 0; i < npats && got < K; i++) if (!isrow(F, nf, n, pats[i].x)) refz[got++] = pats[i].p;
      checks++;
      if (KS_SYM(fknap_solve)(&P, ws, K, kbx, kbz, &nb, NULL, &res) != KS_OK || nb != got) { FAIL("k=%d kbest+forbid: nbest %d ref %d", k, nb, got); continue; }
      for (i = 0; i < nb; i++) {
        int q;
        if (kbz[i] != refz[i]) { FAIL("k=%d kbest+forbid: z[%d]=%lld ref %lld", k, i, (long long) kbz[i], (long long) refz[i]); break; }
        if (!validx(n, c, p, w, m, kbx + (size_t) i * n, kbz[i]) || isrowb(F, nf, n, kbx + (size_t) i * n)) { FAIL("k=%d kbest row %d invalid/forbidden", k, i); break; }
        for (q = 0; q < i; q++) if (!memcmp(kbx + (size_t) q * n, kbx + (size_t) i * n, (size_t) n * sizeof(btype))) FAIL("k=%d kbest rows %d,%d equal", k, q, i);
      }
      kb++;
    }
    /* (ii) K-best with nforbid = 0 vs the reference (reduced item set) */
    if (k % 2 == 0) {
      int K = (int) ref_uniform(&r, 1, 16), got;
      int64_t refz[16];
      /* reference: the enumeration restricted to x_i = 0 for p_i <= 0 (zero-weight
         items are ordinary types in fknap: all counts 0..m, unlike ref_bkbest) */
      got = 0;
      for (i = 0; i < npats && got < K; i++) {
        int q, ok = 1;
        for (q = 0; q < n; q++) if (p[q] <= 0 && pats[i].x[q] != 0) ok = 0;
        if (ok) refz[got++] = pats[i].p;
      }
      P.nforbid = 0;
      checks++;
      if (KS_SYM(fknap_solve)(&P, ws, K, kbx, kbz, &nb, NULL, &res) != KS_OK || nb != got) { FAIL("k=%d kbest: nbest %d ref %d", k, nb, got); continue; }
      for (i = 0; i < nb; i++) {
        int q;
        if (kbz[i] != refz[i]) { FAIL("k=%d kbest: z[%d]=%lld ref %lld", k, i, (long long) kbz[i], (long long) refz[i]); break; }
        if (!validx(n, c, p, w, m, kbx + (size_t) i * n, kbz[i])) { FAIL("k=%d kbest row %d invalid", k, i); break; }
        for (q = 0; q < n; q++) if (p[q] <= 0 && kbx[(size_t) i * n + q] != 0) FAIL("k=%d kbest uses a p <= 0 item", k);
        for (q = 0; q < i; q++) if (!memcmp(kbx + (size_t) q * n, kbx + (size_t) i * n, (size_t) n * sizeof(btype))) FAIL("k=%d kbest rows %d,%d equal", k, q, i);
      }
    }
  }
  printf("[%s] exhaustive: %d instances (forbidden set bites on %ld, p<=0 rerun on %ld, kbest+forbid on %ld), failures %ld\n",
         KS_CFG_NAME, count, bites, reran, kb, fails - f0);
}

/* ------------------------------------------------------------ (iii) pricing-shaped */
static int read_csp(const char *path, int *n, int64_t *c, int64_t *w, int64_t *d)
{
  FILE *f = fopen(path, "r");
  int i;
  if (!f) return 0;
  if (fscanf(f, "%d %lld", n, (long long *) c) != 2) { fclose(f); return 0; }
  for (i = 0; i < *n; i++) if (fscanf(f, "%lld %lld", (long long *) &w[i], (long long *) &d[i]) != 2) { fclose(f); return 0; }
  fclose(f);
  return 1;
}

#define UMAX 100000
static int32_t *gtab;   /* (n+1) x (U+1): min weight with profit exactly P using types < k */

/* enumerate patterns with profit exactly R over types < k, weight <= cap; stop at the first non-forbidden */
static int64_t ex[1000];
static int pn;
static const int64_t *pp_, *pw_, *pm_;
static const btype *pF;
static int pnf, pfound;
static int64_t pfoundx[1000];
static long enumcount;
static void penum(int k, int64_t R, int64_t cap)
{
  int64_t t;
  if (pfound || enumcount > 1000000) return;
  if (k == 0) {
    int r, i;
    if (R != 0) return;
    enumcount++;
    for (r = 0; r < pnf; r++) {
      for (i = 0; i < pn; i++) if (pF[(size_t) r * pn + i] != ex[i]) break;
      if (i == pn) return;   /* forbidden */
    }
    pfound = 1; memcpy(pfoundx, ex, sizeof(int64_t) * (size_t) pn);
    return;
  }
  for (t = 0; t <= pm_[k - 1] && t * pp_[k - 1] <= R && t * pw_[k - 1] <= cap; t++) {
    int32_t g = gtab[(size_t) (k - 1) * (UMAX + 1) + (size_t) (R - t * pp_[k - 1])];
    if (g < 0 || g > cap - t * pw_[k - 1]) continue;
    ex[k - 1] = t;
    penum(k - 1, R - t * pp_[k - 1], cap - t * pw_[k - 1]);
    if (pfound) return;
  }
  ex[k - 1] = 0;
}

static void pricing(void)
{
  static const char *files[] = {
    "Falkenauer_CSP/Falkenauer_U/Falkenauer_u120_00.txt", "Falkenauer_CSP/Falkenauer_T/Falkenauer_t60_00.txt",
    "Scholl_CSP/Scholl_1/N1C1W1_A.txt", "Scholl_CSP/Scholl_1/N2C2W2_B.txt", "Scholl_CSP/Scholl_2/N1W1B1R0.txt",
    "Scholl_CSP/Scholl_2/N2W2B2R3.txt", "Schwerin_CSP/Schwerin_1/Schwerin1_BPP1.txt", "Schwerin_CSP/Schwerin_2/Schwerin2_BPP1.txt",
    "Waescher_CSP/Waescher_TEST0005.txt", "Hard28_CSP/Hard28_BPP13.txt", "Hard28_CSP/Hard28_BPP40.txt",
    "Randomly_Generated_CSP/BPP_100_100_0.1_0.7_0.txt", "Randomly_Generated_CSP/BPP_50_1000_0.2_0.8_3.txt",
    "ANI_AI_CSP/ANI/201_2500_NR_0.txt", "ANI_AI_CSP/AI/201_2500_DI_1.txt"};
  static int64_t w[1000], d[1000], p[1000], m[1000];
  static fknap_item it[1000];
  static bouknap_item bi[1000];
  static btype kbx[5 * 1000], F[5 * 1000];
  stype kbz[5];
  long f0 = fails, nruns = 0, skipped = 0;
  int fi, i, nf;
  bouknap_workspace *bws = KS_SYM(bouknap_workspace_alloc)(1000, 0);
  ref_rng r = {4242};
  gtab = malloc(sizeof(int32_t) * 201 * (UMAX + 1));
  for (fi = 0; fi < (int) (sizeof files / sizeof *files); fi++) {
    char path[512];
    int n, k;
    int64_t c, P0;
    bouknap_problem BP;
    bouknap_result br;
    snprintf(path, sizeof path, "%s/BPP_Benchmarks/%s", LBP_BENCH_DIR, files[fi]);
    if (!read_csp(path, &n, &c, w, d)) { FAIL("read %s", path); continue; }
    if (n > 200) { skipped++; continue; }
    /* p_i = floor(0.9e5 w_i/c (1 + U[-0.1, 0.1])) >= 1: every pattern has profit < 1e5 */
    for (i = 0; i < n; i++) {
      double u = (double) ref_uniform(&r, -1000, 1000) / 10000.0;
      p[i] = (int64_t) (0.9e5 * (double) w[i] / (double) c * (1 + u));
      if (p[i] < 1) p[i] = 1;
      m[i] = d[i] < c / w[i] ? d[i] : c / w[i];
    }
    /* profit-indexed table: gtab[k][P] = min weight, types < k+1 */
    for (k = 0; k < n; k++) {
      int32_t *g = gtab + (size_t) k * (UMAX + 1), *gp = k > 0 ? gtab + (size_t) (k - 1) * (UMAX + 1) : NULL;
      int64_t PP, t;
      for (PP = 0; PP <= UMAX; PP++) {
        int32_t best = -1;
        for (t = 0; t <= m[k] && t * p[k] <= PP; t++) {
          int32_t prev = gp ? gp[PP - t * p[k]] : (PP - t * p[k] == 0 ? 0 : -1);
          if (prev < 0) continue;
          if (prev + t * w[k] <= c && (best < 0 || prev + t * w[k] < best)) best = (int32_t) (prev + t * w[k]);
        }
        g[PP] = best;
      }
    }
    for (i = 0; i < n; i++) { bi[i].p = p[i]; bi[i].w = (itype) w[i]; bi[i].m = (btype) m[i]; bi[i].id = i; }
    BP.n = n; BP.c = (itype) c; BP.items = bi;
    if (KS_SYM(bouknap_solve)(&BP, bws, 0, 0, 0, 5, kbx, kbz, NULL, &br) != KS_OK || br.nbest < 5) { FAIL("%s: bouknap kbest", files[fi]); continue; }
    for (nf = 1; nf <= 5; nf++) {
      fknap_problem FP;
      fknap_result fr;
      int64_t refz = -1;
      memcpy(F, kbx, sizeof(btype) * (size_t) nf * (size_t) n);
      pn = n; pp_ = p; pw_ = w; pm_ = m; pF = F; pnf = nf;
      for (P0 = UMAX; P0 >= 0 && refz < 0; P0--) {
        if (gtab[(size_t) (n - 1) * (UMAX + 1) + (size_t) P0] < 0) continue;
        pfound = 0; enumcount = 0;
        penum(n, P0, c);
        if (enumcount > 1000000) { FAIL("%s: enumeration too large", files[fi]); break; }
        if (pfound) refz = P0;
      }
      for (i = 0; i < n; i++) { it[i].p = p[i]; it[i].w = (itype) w[i]; it[i].m = (btype) d[i]; it[i].id = i; }
      FP.n = n; FP.c = (itype) c; FP.items = it; FP.nforbid = nf; FP.forbid = F;
      checks++; nruns++;
      if (KS_SYM(fknap_solve)(&FP, ws, 0, NULL, NULL, NULL, NULL, &fr) != KS_OK || !fr.xvalid) { FAIL("%s nf=%d: status %d", files[fi], nf, (int) fr.status); continue; }
      if (fr.z != refz) FAIL("%s nf=%d: fknap %lld ref %lld (bouknap top %lld..%lld)", files[fi], nf, (long long) fr.z, (long long) refz, (long long) kbz[0], (long long) kbz[4]);
      {
        btype x[1000];
        for (i = 0; i < n; i++) x[i] = it[i].x;
        if (!validx(n, c, p, w, d, x, fr.z)) FAIL("%s nf=%d: invalid x", files[fi], nf);
        for (k = 0; k < nf; k++) if (!memcmp(F + (size_t) k * n, x, sizeof(btype) * (size_t) n)) FAIL("%s nf=%d: forbidden x", files[fi], nf);
      }
    }
  }
  free(gtab);
  KS_SYM(bouknap_workspace_free)(bws);
  printf("[%s] pricing-shaped: %ld runs (%ld files skipped, n > 200), failures %ld\n", KS_CFG_NAME, nruns, skipped, fails - f0);
}

/* ------------------------------------------------------------ (iv) API */
static void api(void)
{
  int64_t p[200], w[200], c;
  int i;
  static fknap_item it[200];
  fknap_problem P;
  fknap_result res;
  ks_limits lim = {10, 0};
  ref_rng r = {99};
  fknap_workspace *w1 = KS_SYM(fknap_workspace_alloc)(200, 0);
  c = ref_gen01(&r, 3, 200, 10000, p, w);
  for (i = 0; i < 200; i++) { it[i].p = p[i]; it[i].w = (itype) w[i]; it[i].m = 3; it[i].id = i; }
  P.n = 200; P.c = (itype) c; P.items = it; P.nforbid = 0; P.forbid = NULL;
  KS_SYM(fknap_workspace_set_membudget)(w1, 1024);
  if (KS_SYM(fknap_solve)(&P, w1, 0, NULL, NULL, NULL, NULL, &res) != KS_LIMIT || !res.stats.memstop || res.xvalid) FAIL("budget");
  KS_SYM(fknap_workspace_set_membudget)(w1, 0);
  if (KS_SYM(fknap_solve)(&P, w1, 0, NULL, NULL, NULL, NULL, &res) != KS_OK || !res.xvalid) FAIL("default budget");
  else {
    int64_t m3[200], ref;
    for (i = 0; i < 200; i++) m3[i] = 3;
    ref = ref_bknap(200, c, p, w, m3, NULL);
    if (res.z != ref) FAIL("plain bounded: %lld vs %lld", (long long) res.z, (long long) ref);
  }
  if (KS_SYM(fknap_solve)(&P, w1, 0, NULL, NULL, NULL, &lim, &res) != KS_LIMIT || res.xvalid) FAIL("node limit");
  P.n = -1;
  if (KS_SYM(fknap_solve)(&P, w1, 0, NULL, NULL, NULL, NULL, &res) != KS_BADINPUT) FAIL("bad n");
  P.n = 200;
  if (KS_SYM(fknap_solve)(&P, w1, 2, NULL, NULL, NULL, NULL, &res) != KS_BADINPUT) FAIL("kbest without arrays");
  KS_SYM(fknap_workspace_free)(w1);
  checks += 5;
}

int main(void)
{
  int nr = getenv("LBP_TEST_N") ? atoi(getenv("LBP_TEST_N")) : 20000;
  ws = KS_SYM(fknap_workspace_alloc)(1000, 0);
  api();
  exhaustive(nr, 4004);
  pricing();
  KS_SYM(fknap_workspace_free)(ws);
  printf("[%s] %ld checks, %ld failures\n", KS_CFG_NAME, checks, fails);
  return fails ? 1 : 0;
}
