/* gibbsknap.c — sum-product bounded knapsack (see gibbsknap.h).
 * LBP, 2026-10-06. New code;.
 *
 * Layer k of the table (k = 0..nt) is A_k[C], C = 0..c, after the first k reduced
 * types; A_0 = (0, -inf,..., -inf). One step (type k-1 -> layer k):
 * A_k[C] = LSE_{t=0..T(C)} (A_{k-1}[C - t w] + s t p), T(C) = min(m, C / w)
 * evaluated as max + log(sum exp(term - max)) in a fixed order (t ascending), so
 * a layer recomputed from a checkpoint is bit-identical to the stored one.
 * The first forward pass also carries, per load C, the mean and the central
 * second moment of v = p·a under the pattern law restricted to load C (combined
 * by the parallel-axis rule, no E[v^2] - E[v]^2 cancellation).
 */
#define _POSIX_C_SOURCE 200809L
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "gibbsknap.h"

#define MAX(a,b) ((a) > (b) ? (a) : (b))
#define MIN(a,b) ((a) < (b) ? (a) : (b))

struct gibbs_workspace {
  int32_t n_max;
  size_t  max_table_bytes;
  int32_t every_default, force_every;
  /* last forward */
  int32_t n, nt;
  stype   c;
  double  s;
  int32_t *tid; stype *tw, *tm; double *tp;   /* reduced types (caller id, w, m, p) */
  int32_t every;                              /* stored layer spacing                */
  double *tab;  size_t tabcap;                /* stored layers k = 0, every, 2 every, ... */
  double *last; size_t lastcap;               /* layer nt                            */
  double *r0, *r1, *m0, *m1, *v0, *v1; size_t rcap;   /* forward scratch           */
  double *term; size_t termcap;               /* terms of one cell (max count + 1)   */
  double logPhi, logZ0nz;                     /* log Phi; log of the nonzero load-0 mass (-inf if none) */
  int valid;
};

static const double NINF = -HUGE_VAL;

/* ---------------------------------------------------------------- workspace */

gibbs_workspace *KS_SYM(gibbs_workspace_alloc)(int32_t n_max, itype c_max)
{
  gibbs_workspace *ws;
  (void) c_max;
  if (n_max < 0) return NULL;
  ws = calloc(1, sizeof(*ws));
  if (!ws) return NULL;
  ws->n_max = n_max;
  ws->max_table_bytes = (size_t) 1 << 30;
  ws->every_default = 8;
  ws->tid = malloc(((size_t) n_max + 1) * sizeof(int32_t));
  ws->tw = malloc(((size_t) n_max + 1) * sizeof(stype));
  ws->tm = malloc(((size_t) n_max + 1) * sizeof(stype));
  ws->tp = malloc(((size_t) n_max + 1) * sizeof(double));
  if (!ws->tid || !ws->tw || !ws->tm || !ws->tp) { KS_SYM(gibbs_workspace_free)(ws); return NULL; }
  return ws;
}

void KS_SYM(gibbs_workspace_free)(gibbs_workspace *ws)
{
  if (!ws) return;
  free(ws->tid); free(ws->tw); free(ws->tm); free(ws->tp); free(ws->tab); free(ws->last);
  free(ws->r0); free(ws->r1); free(ws->m0); free(ws->m1); free(ws->v0); free(ws->v1); free(ws->term);
  free(ws);
}

void KS_SYM(gibbs_set_table)(gibbs_workspace *ws, size_t max_table_bytes, int32_t every, int32_t force_every)
{
  if (!ws) return;
  ws->max_table_bytes = max_table_bytes > 0 ? max_table_bytes : (size_t) 1 << 30;
  ws->every_default = every > 0 ? every : 8;
  ws->force_every = force_every > 0 ? force_every : 0;
}

static int growd(double **p, size_t *cap, size_t need)
{
  double *q;
  if (*cap >= need) return 1;
  q = realloc(*p, need * sizeof(double));
  if (!q) return 0;
  *p = q; *cap = need;
  return 1;
}

/* ---------------------------------------------------------------- one layer */

/* next = step(prev) for type k; moments (mean/var per load) when mp != NULL.
   The terms of one cell are evaluated once into ws scratch (exp once per term). */
static double step(const gibbs_workspace *ws, int32_t k, const double *prev, double *next,
                   const double *mp, const double *vp, double *mn, double *vn)
{
  const stype c = ws->c, w = ws->tw[k], m = ws->tm[k];
  const double sp = ws->s * ws->tp[k], p = ws->tp[k];
  double ops = 0, *e = ws->term;
  stype C, t;
  for (C = 0; C <= c; C++) {
    stype T = w > 0 ? MIN(m, C / w) : m;
    double mx = NINF, sum = 0;
    for (t = 0; t <= T; t++) {
      double v = prev[C - t * w] + (double) t * sp;
      e[t] = v;
      if (v > mx) mx = v;
    }
    ops += (double) (T + 1);
    if (mx == NINF) { next[C] = NINF; if (mp) { mn[C] = 0; vn[C] = 0; } continue; }
    for (t = 0; t <= T; t++) { e[t] = exp(e[t] - mx); sum += e[t]; }
    next[C] = mx + log(sum);
    if (mp) {
      double mean = 0, var = 0;
      for (t = 0; t <= T; t++)
        if (e[t] > 0) mean += e[t] / sum * (mp[C - t * w] + (double) t * p);
      for (t = 0; t <= T; t++)
        if (e[t] > 0) { double d = mp[C - t * w] + (double) t * p - mean; var += e[t] / sum * (vp[C - t * w] + d * d); }
      mn[C] = mean; vn[C] = var;
    }
  }
  return ops;
}

/* stored layer k (k % every == 0) */
static const double *stored(const gibbs_workspace *ws, int32_t k)
{
  return ws->tab + (size_t) (k / ws->every) * ((size_t) ws->c + 1);
}

/* layers base..base+len-1 into buf (len rows), base % every == 0 */
static void segment(const gibbs_workspace *ws, int32_t base, int32_t len, double *buf)
{
  size_t row = (size_t) ws->c + 1;
  int32_t j;
  memcpy(buf, stored(ws, base), row * sizeof(double));
  for (j = 1; j < len; j++) step(ws, base + j - 1, buf + (size_t) (j - 1) * row, buf + (size_t) j * row, NULL, NULL, NULL, NULL);
}

/* ---------------------------------------------------------------- forward */

ks_status KS_SYM(gibbs_forward)(const gibbs_problem *P, double s, gibbs_workspace *ws, gibbs_stats *st)
{
  int32_t j, k = 0, nslots;
  stype c, C;
  size_t row, full;
  double ops = 0, *prev, *next, *mp, *mn, *vp, *vn, lw0;
  if (!ws) return KS_BADINPUT;
  ws->valid = 0;
  if (!P || !st || P->n < 0 || P->n > ws->n_max || P->c < 0 || (P->n > 0 && !P->items) || !isfinite(s)) return KS_BADINPUT;
  memset(st, 0, sizeof(*st));
  c = (stype) P->c;
  for (j = 0; j < P->n; j++) {
    const gibbs_item *it = &P->items[j];
    stype m = it->m;
    if (it->w < 0 || !isfinite(it->p)) return KS_BADINPUT;
    if (m <= 0 || (stype) it->w > c) continue;
    if (it->w == 0 && m > 64) return KS_BADINPUT;
    if (it->w > 0 && m > c / (stype) it->w) m = c / (stype) it->w;
    ws->tid[k] = j; ws->tw[k] = it->w; ws->tm[k] = m; ws->tp[k] = it->p; k++;
  }
  ws->n = P->n; ws->nt = k; ws->c = c; ws->s = s;
  {
    stype mt = 1;
    for (j = 0; j < k; j++) mt = MAX(mt, ws->tm[j] + 1);
    if (!growd(&ws->term, &ws->termcap, (size_t) mt + 1)) return KS_NOMEM;
  }
  row = (size_t) c + 1;
  full = ((size_t) k + 1) * row * sizeof(double);
  ws->every = ws->force_every > 0 ? ws->force_every : (full <= ws->max_table_bytes ? 1 : ws->every_default);
  nslots = k / ws->every + 1;
  if (!growd(&ws->tab, &ws->tabcap, (size_t) nslots * row) || !growd(&ws->last, &ws->lastcap, row)) return KS_NOMEM;
  if (ws->rcap < row) {
    double **b[6] = {&ws->r0, &ws->r1, &ws->m0, &ws->m1, &ws->v0, &ws->v1};
    int q;
    for (q = 0; q < 6; q++) { double *x = realloc(*b[q], row * sizeof(double)); if (!x) return KS_NOMEM; *b[q] = x; }
    ws->rcap = row;
  }
  prev = ws->r0; next = ws->r1; mp = ws->m0; mn = ws->m1; vp = ws->v0; vn = ws->v1;
  for (C = 0; C <= c; C++) { prev[C] = NINF; mp[C] = 0; vp[C] = 0; }
  prev[0] = 0;
  memcpy(ws->tab, prev, row * sizeof(double));
  for (j = 0; j < k; j++) {
    double *t;
    ops += step(ws, j, prev, next, mp, vp, mn, vn);
    if ((j + 1) % ws->every == 0) memcpy(ws->tab + (size_t) ((j + 1) / ws->every) * row, next, row * sizeof(double));
    t = prev; prev = next; next = t;
    t = mp; mp = mn; mn = t;
    t = vp; vp = vn; vn = t;
  }
  memcpy(ws->last, prev, row * sizeof(double));
  /* nonzero patterns: loads C >= 1, and the load-0 column minus the empty pattern
     (A[0] = log(1 + mass of the nonzero zero-load patterns), zero-weight types only) */
  lw0 = prev[0] > 0 ? log(expm1(prev[0])) : NINF;
  {
    double mx = lw0, sum = 0, mean = 0, var = 0, m0 = 0, v0 = 0;
    for (C = 1; C <= c; C++) if (prev[C] > mx) mx = prev[C];
    if (mx == NINF) {
      ws->logPhi = NINF;
    } else {
      if (lw0 > NINF) {   /* moments of the zero-load nonzero part */
        double Z0 = exp(prev[0]), r = Z0 / (Z0 - 1);
        m0 = mp[0] * r;
        v0 = (vp[0] + mp[0] * mp[0]) * r - m0 * m0;
        if (v0 < 0) v0 = 0;
        sum += exp(lw0 - mx);
      }
      for (C = 1; C <= c; C++) if (prev[C] > NINF) sum += exp(prev[C] - mx);
      ws->logPhi = mx + log(sum);
      if (lw0 > NINF) mean += exp(lw0 - ws->logPhi) * m0;
      for (C = 1; C <= c; C++) if (prev[C] > NINF) mean += exp(prev[C] - ws->logPhi) * mp[C];
      if (lw0 > NINF) var += exp(lw0 - ws->logPhi) * (v0 + (m0 - mean) * (m0 - mean));
      for (C = 1; C <= c; C++) if (prev[C] > NINF) var += exp(prev[C] - ws->logPhi) * (vp[C] + (mp[C] - mean) * (mp[C] - mean));
      st->meanValue = mean;
      st->varValue = var;
    }
  }
  ws->logZ0nz = lw0;
  st->logPhi = ws->logPhi;
  /* log(1 + Phi e^{-s}) and log(1 + Phi) */
  {
    double a = ws->logPhi - s, b = ws->logPhi;
    st->logPhiCost = a > 0 ? a + log1p(exp(-a)) : log1p(exp(a));
    st->logZall = b > 0 ? b + log1p(exp(-b)) : log1p(exp(b));
  }
  st->nuBar = s != 0 ? ws->logPhi / s - 1 : HUGE_VAL;
  st->entropy = ws->logPhi > NINF ? ws->logPhi - s * st->meanValue : 0;
  st->ops = ops;
  st->checkpoint = ws->every;
  ws->valid = 1;
  return KS_OK;
}

/* ---------------------------------------------------------------- marginals */

ks_status KS_SYM(gibbs_marginals)(const gibbs_workspace *ws, double *Ea, double *EaCost)
{
  size_t row;
  double *R, *Rn, *seg = NULL, sigma, logPhiCost, a;
  int32_t k, j, segbase = -1, every;
  stype c, C, t;
  if (!ws || !ws->valid) return KS_BADINPUT;
  c = ws->c; row = (size_t) c + 1; every = ws->every;
  for (j = 0; j < ws->n; j++) { if (Ea) Ea[j] = 0; if (EaCost) EaCost[j] = 0; }
  if (ws->logPhi == NINF) return KS_OK;
  R = malloc(row * sizeof(double)); Rn = malloc(row * sizeof(double));
  seg = malloc((size_t) every * row * sizeof(double));
  if (!R || !Rn || !seg) { free(R); free(Rn); free(seg); return KS_NOMEM; }
  a = ws->logPhi - ws->s;
  logPhiCost = a > 0 ? a + log1p(exp(-a)) : log1p(exp(a));
  sigma = exp(a - logPhiCost);   /* P~(A) */
  for (C = 0; C <= c; C++) R[C] = 0;   /* R_nt: only the empty completion */
  for (k = ws->nt; k >= 1; k--) {
    const int32_t ty = k - 1;
    const stype w = ws->tw[ty], m = ws->tm[ty];
    const double sp = ws->s * ws->tp[ty];
    const double *A;
    double lnum = NINF, mx;
    int32_t base = (ty / every) * every;
    if (base != segbase) { segment(ws, base, MIN(every, ws->nt - base + 1), seg); segbase = base; }
    A = seg + (size_t) (ty - base) * row;   /* layer k-1 = ty */
    /* numerator: sum_t t sum_C exp(A[C] + s t p + R[C + t w]) */
    for (t = 1; t <= m; t++) {
      double lt, s2 = 0;
      if (w > 0 && t * w > c) break;
      mx = NINF;
      for (C = 0; C + t * w <= c; C++) { double v = A[C] + R[C + t * w]; if (v > mx) mx = v; }
      if (mx == NINF) continue;
      for (C = 0; C + t * w <= c; C++) s2 += exp(A[C] + R[C + t * w] - mx);
      lt = mx + log(s2) + (double) t * sp + log((double) t);
      lnum = lnum > lt ? lnum + log1p(exp(lt - lnum)) : (lnum == NINF ? lt : lt + log1p(exp(lnum - lt)));
    }
    if (lnum > NINF) {
      double e = exp(lnum - ws->logPhi);
      if (Ea) Ea[ws->tid[ty]] = e;
      if (EaCost) EaCost[ws->tid[ty]] = e * sigma;
    }
    /* R_{k-1}[C] = LSE_t (s t p + R_k[C + t w]) */
    for (C = 0; C <= c; C++) {
      stype T = w > 0 ? MIN(m, (c - C) / w) : m;
      double s2 = 0;
      mx = NINF;
      for (t = 0; t <= T; t++) { double v = R[C + t * w] + (double) t * sp; if (v > mx) mx = v; }
      if (mx == NINF) { Rn[C] = NINF; continue; }
      for (t = 0; t <= T; t++) s2 += exp(R[C + t * w] + (double) t * sp - mx);
      Rn[C] = mx + log(s2);
    }
    { double *x = R; R = Rn; Rn = x; }
  }
  free(R); free(Rn); free(seg);
  return KS_OK;
}

/* ---------------------------------------------------------------- sampling */

typedef struct { uint64_t s[4]; } xoshiro;

static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t xnext(xoshiro *r)
{
  uint64_t res = rotl(r->s[1] * 5, 7) * 9, t = r->s[1] << 17;
  r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
  r->s[2] ^= t; r->s[3] = rotl(r->s[3], 45);
  return res;
}

static double xunif(xoshiro *r) { return (double) (xnext(r) >> 11) * 0x1.0p-53; }

static void xseed(xoshiro *r, uint64_t seed)
{
  int i;
  for (i = 0; i < 4; i++) {
    uint64_t z = (seed += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    r->s[i] = z ^ (z >> 31);
  }
}

ks_status KS_SYM(gibbs_sample)(const gibbs_workspace *ws, int32_t nsamp, uint64_t seed, btype *x)
{
  size_t row;
  double *cdf = NULL, *seg = NULL, tot = 0;
  stype *load = NULL, c, C;
  int32_t i, k, every, pending, *todo = NULL, ntodo;
  long rejects = 0;
  xoshiro rng;
  ks_status ret = KS_OK;
  if (!ws || !ws->valid || nsamp < 0 || (nsamp > 0 && !x)) return KS_BADINPUT;
  if (nsamp == 0) return KS_OK;
  if (ws->logPhi == NINF) return KS_INFEASIBLE;   /* no nonzero pattern */
  c = ws->c; row = (size_t) c + 1; every = ws->every;
  cdf = malloc(row * sizeof(double));
  seg = malloc((size_t) every * row * sizeof(double));
  load = malloc((size_t) nsamp * sizeof(stype));
  todo = malloc((size_t) nsamp * sizeof(int32_t));
  if (!cdf || !seg || !load || !todo) { ret = KS_NOMEM; goto done; }
  xseed(&rng, seed);
  /* load distribution of the nonzero patterns: C >= 1, and C = 0 for the nonzero zero-load mass */
  for (C = 0; C <= c; C++) {
    double lw = C == 0 ? ws->logZ0nz : ws->last[C];
    tot += lw > NINF ? exp(lw - ws->logPhi) : 0;
    cdf[C] = tot;
  }
  memset(x, 0, (size_t) nsamp * (size_t) ws->n * sizeof(btype));
  for (i = 0; i < nsamp; i++) todo[i] = i;
  ntodo = nsamp;
  while (ntodo > 0) {
    int32_t segbase = -1;
    for (pending = 0; pending < ntodo; pending++) {
      double u = xunif(&rng) * tot;
      int32_t lo = 0, hi = (int32_t) c;
      while (lo < hi) { int32_t mid = (lo + hi) / 2; if (cdf[mid] > u) hi = mid; else lo = mid + 1; }
      load[todo[pending]] = lo;
    }
    for (k = ws->nt; k >= 1; k--) {
      const int32_t ty = k - 1;
      const stype w = ws->tw[ty], m = ws->tm[ty];
      const double sp = ws->s * ws->tp[ty];
      const double *A;
      int32_t base = (ty / every) * every;
      if (base != segbase) { segment(ws, base, MIN(every, ws->nt - base + 1), seg); segbase = base; }
      A = seg + (size_t) (ty - base) * row;
      for (pending = 0; pending < ntodo; pending++) {
        int32_t si = todo[pending];
        stype CC = load[si], T = w > 0 ? MIN(m, CC / w) : m, t;
        double mx = NINF, sum = 0, u, acc = 0;
        for (t = 0; t <= T; t++) { double v = A[CC - t * w] + (double) t * sp; if (v > mx) mx = v; }
        for (t = 0; t <= T; t++) sum += exp(A[CC - t * w] + (double) t * sp - mx);
        u = xunif(&rng) * sum;
        for (t = 0; t < T; t++) { acc += exp(A[CC - t * w] + (double) t * sp - mx); if (acc > u) break; }
        x[(size_t) si * ws->n + ws->tid[ty]] = (btype) t;
        load[si] = CC - t * w;
      }
    }
    /* reject empty patterns (possible only for load 0 with zero-weight types) */
    {
      int32_t q = 0;
      for (pending = 0; pending < ntodo; pending++) {
        int32_t si = todo[pending], j2, nz = 0;
        for (j2 = 0; j2 < ws->n && !nz; j2++) nz = x[(size_t) si * ws->n + j2] != 0;
        if (!nz) todo[q++] = si;
      }
      rejects += q;
      ntodo = q;
      if (rejects > 1000000) { ret = KS_LIMIT; goto done; }
    }
  }
done:
  free(cdf); free(seg); free(load); free(todo);
  return ret;
}
