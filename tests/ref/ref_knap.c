/* ref_knap.c — reference solvers and generators (see ref_knap.h). */
#include "ref_knap.h"

#include <stdlib.h>
#include <string.h>

uint64_t ref_next(ref_rng *r)
{
  uint64_t z = (r->s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

int64_t ref_uniform(ref_rng *r, int64_t lo, int64_t hi)
{
  uint64_t span = (uint64_t) (hi - lo) + 1;
  if (hi < lo) return lo;
  return lo + (int64_t) (ref_next(r) % span);
}

/* classification shared by all references */
static int usable(int64_t c, int64_t p, int64_t w) { return p > 0 && w > 0 && w <= c; }
static int forced(int64_t c, int64_t p, int64_t w) { (void) c; return p > 0 && w == 0; }

int64_t ref_knap01_exhaustive(int n, int64_t c, const int64_t *p, const int64_t *w, int8_t *x)
{
  int idx[64], m = 0, i;
  int64_t z0 = 0, best = 0;
  uint64_t s, bests = 0, lim;
  for (i = 0; i < n; i++) {
    if (x) x[i] = 0;
    if (forced(c, p[i], w[i])) { z0 += p[i]; if (x) x[i] = 1; }
    else if (usable(c, p[i], w[i])) idx[m++] = i;
  }
  lim = (uint64_t) 1 << m;
  for (s = 0; s < lim; s++) {
    int64_t ps = 0, ww = 0;
    for (i = 0; i < m; i++) if (s >> i & 1) { ps += p[idx[i]]; ww += w[idx[i]]; }
    if (ww <= c && ps > best) { best = ps; bests = s; }
  }
  if (x) for (i = 0; i < m; i++) x[idx[i]] = (int8_t) (bests >> i & 1);
  return z0 + best;
}

int64_t ref_knap01_dense(int n, int64_t c, const int64_t *p, const int64_t *w, int8_t *x)
{
  int64_t *f = calloc((size_t) c + 1, sizeof(int64_t));
  uint8_t *take = x ? calloc((size_t) n * ((size_t) c + 1), 1) : NULL;
  int64_t z0 = 0, cc, z;
  int i;
  for (i = 0; i < n; i++) {
    if (x) x[i] = 0;
    if (forced(c, p[i], w[i])) { z0 += p[i]; if (x) x[i] = 1; continue; }
    if (!usable(c, p[i], w[i])) continue;
    for (cc = c; cc >= w[i]; cc--) {
      int64_t v = f[cc - w[i]] + p[i];
      if (v > f[cc]) { f[cc] = v; if (take) take[(size_t) i * ((size_t) c + 1) + (size_t) cc] = 1; }
    }
  }
  z = f[c];
  if (x) {
    cc = c;
    for (i = n - 1; i >= 0; i--)
      if (take[(size_t) i * ((size_t) c + 1) + (size_t) cc]) { x[i] = 1; cc -= w[i]; }
  }
  free(f); free(take);
  return z0 + z;
}

typedef struct { int64_t w, p; } pst;

int64_t ref_knap01_sparse(int n, int64_t c, const int64_t *p, const int64_t *w)
{
  size_t lcap = 1024, ncap = 2048, sz = 1, a, b, k;
  pst *L = malloc(lcap * sizeof(pst)), *N = malloc(ncap * sizeof(pst)), *t;
  int64_t z0 = 0, best;
  int i;
  L[0].w = 0; L[0].p = 0;
  for (i = 0; i < n; i++) {
    if (forced(c, p[i], w[i])) { z0 += p[i]; continue; }
    if (!usable(c, p[i], w[i])) continue;
    if (ncap < 2 * sz) { ncap = 2 * sz; N = realloc(N, ncap * sizeof(pst)); }
    a = b = k = 0;
    while (a < sz || b < sz) {   /* merge L and L + item, keep the Pareto front */
      pst s;
      if (b >= sz || (a < sz && L[a].w <= L[b].w + w[i])) s = L[a++];
      else { s.w = L[b].w + w[i]; s.p = L[b].p + p[i]; b++; if (s.w > c) { b = sz; continue; } }
      if (k > 0 && s.p <= N[k-1].p) continue;
      if (k > 0 && s.w == N[k-1].w) { N[k-1] = s; continue; }
      N[k++] = s;
    }
    t = L; L = N; N = t;
    { size_t tc = lcap; lcap = ncap; ncap = tc; }
    sz = k;
  }
  best = L[sz - 1].p;
  free(L); free(N);
  return z0 + best;
}

int64_t ref_knap01(int n, int64_t c, const int64_t *p, const int64_t *w, int8_t *x, char *method)
{
  int i, m = 0;
  for (i = 0; i < n; i++) if (usable(c, p[i], w[i])) m++;
  if (m <= 20) { if (method) *method = 'E'; return ref_knap01_exhaustive(n, c, p, w, x); }
  if (c <= 1000000) { if (method) *method = 'D'; return ref_knap01_dense(n, c, p, w, x); }
  if (method) *method = 'S';
  if (x) memset(x, 0, (size_t) n);
  return ref_knap01_sparse(n, c, p, w);
}

static int cmp_desc(const void *a, const void *b)
{
  int64_t x = *(const int64_t *) a, y = *(const int64_t *) b;
  return x < y ? 1 : x > y ? -1 : 0;
}

int ref_kbest01(int n, int64_t c, const int64_t *p, const int64_t *w, int K, int64_t lb, int64_t *z)
{
  int idx[64], m = 0, i, cnt = 0, out;
  int64_t z0 = 0, *vals;
  uint64_t s, lim;
  for (i = 0; i < n; i++) {
    if (forced(c, p[i], w[i])) z0 += p[i];
    else if (usable(c, p[i], w[i])) idx[m++] = i;
  }
  lim = (uint64_t) 1 << m;
  vals = malloc(lim * sizeof(int64_t));
  for (s = 0; s < lim; s++) {
    int64_t ps = z0, ww = 0;
    for (i = 0; i < m; i++) if (s >> i & 1) { ps += p[idx[i]]; ww += w[idx[i]]; }
    if (ww <= c && ps > lb) vals[cnt++] = ps;
  }
  if (cnt > 0) qsort(vals, (size_t) cnt, sizeof(int64_t), cmp_desc);
  out = cnt < K ? cnt : K;
  memcpy(z, vals, (size_t) out * sizeof(int64_t));
  free(vals);
  return out;
}

static int64_t capm(int64_t c, int64_t p, int64_t w, int64_t m)
{
  if (p <= 0 || m <= 0 || w > c) return 0;
  if (w == 0) return m;
  return m < c / w ? m : c / w;
}

int64_t ref_bknap(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, int64_t *x)
{
  int64_t *bp = NULL, *bw = NULL, z, z0 = 0;
  int *own = NULL, *mult = NULL, nb = 0, cap = 0, i;
  int8_t *bx;
  for (i = 0; i < n; i++) {
    int64_t mm = capm(c, p[i], w[i], m[i]), k = 1;
    if (x) x[i] = 0;
    if (mm > 0 && w[i] == 0) { z0 += mm * p[i]; if (x) x[i] = mm; continue; }
    while (mm > 0) {
      int64_t t = k < mm ? k : mm;
      if (nb == cap) { cap = cap ? 2 * cap : 64; bp = realloc(bp, cap * sizeof(int64_t)); bw = realloc(bw, cap * sizeof(int64_t));
                       own = realloc(own, cap * sizeof(int)); mult = realloc(mult, cap * sizeof(int)); }
      bp[nb] = t * p[i]; bw[nb] = t * w[i]; own[nb] = i; mult[nb] = (int) t; nb++;
      mm -= t; k *= 2;
    }
  }
  bx = malloc((size_t) nb + 1);
  if (c <= 2000000) z = ref_knap01_dense(nb, c, bp, bw, bx);
  else { z = ref_knap01_sparse(nb, c, bp, bw); memset(bx, 0, (size_t) nb + 1); }
  if (x) for (i = 0; i < nb; i++) if (bx[i]) x[own[i]] += mult[i];
  free(bp); free(bw); free(own); free(mult); free(bx);
  return z0 + z;
}

/* enumerate count vectors of the reduced item set; calls f for each feasible */
static void bk_enum(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m,
                    void (*f)(void *, int64_t), void *ctx)
{
  int64_t cm[64], cnt[64], z0 = 0;
  int idx[64], k = 0, i;
  for (i = 0; i < n; i++) {
    int64_t mm = capm(c, p[i], w[i], m[i]);
    if (mm > 0 && w[i] == 0) { z0 += mm * p[i]; continue; }
    if (mm > 0) { idx[k] = i; cm[k] = mm; cnt[k] = 0; k++; }
  }
  for (;;) {
    int64_t ps = z0, ww = 0;
    for (i = 0; i < k; i++) { ps += cnt[i] * p[idx[i]]; ww += cnt[i] * w[idx[i]]; }
    if (ww <= c) f(ctx, ps);
    for (i = 0; i < k; i++) { if (++cnt[i] <= cm[i]) break; cnt[i] = 0; }
    if (i == k) break;
  }
}

static void bk_max(void *ctx, int64_t v) { int64_t *b = ctx; if (v > *b) *b = v; }

int64_t ref_bknap_exhaustive(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m)
{
  int64_t best = 0;
  bk_enum(n, c, p, w, m, bk_max, &best);
  return best;
}

typedef struct { int64_t *v; size_t n, cap; int64_t lb; } bk_list;
static void bk_add(void *ctx, int64_t v)
{
  bk_list *L = ctx;
  if (v <= L->lb) return;
  if (L->n == L->cap) { L->cap = L->cap ? 2 * L->cap : 1024; L->v = realloc(L->v, L->cap * sizeof(int64_t)); }
  L->v[L->n++] = v;
}

int ref_bkbest(int n, int64_t c, const int64_t *p, const int64_t *w, const int64_t *m, int K, int64_t lb, int64_t *z)
{
  bk_list L = {NULL, 0, 0, lb};
  int out;
  bk_enum(n, c, p, w, m, bk_add, &L);
  if (L.n > 0) qsort(L.v, L.n, sizeof(int64_t), cmp_desc);
  out = (int) L.n < K ? (int) L.n : K;
  if (out > 0) memcpy(z, L.v, (size_t) out * sizeof(int64_t));
  free(L.v);
  return out;
}

const int ref_gen_types[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13};
const int ref_gen_ntypes = 12;

static void gen_item(ref_rng *r, int type, int64_t R, int64_t *p, int64_t *w)
{
  int64_t q = R / 10 > 0 ? R / 10 : 1;
  switch (type) {
    case 1: *w = ref_uniform(r, 1, R); *p = ref_uniform(r, 1, R); break;
    case 2: *w = ref_uniform(r, 1, R); *p = ref_uniform(r, *w - q, *w + q); if (*p < 1) *p = 1; break;
    case 3: *w = ref_uniform(r, 1, R); *p = *w + q; break;
    case 4: *p = ref_uniform(r, 1, R); *w = *p + q; break;
    case 5: { int64_t e = R / 500; *w = ref_uniform(r, 1, R); *p = ref_uniform(r, *w + q - e, *w + q + e); break; }
    case 6: *w = ref_uniform(r, 1, R); *p = *w; break;
    case 7: *w = 2 * ref_uniform(r, 1, R / 2 > 0 ? R / 2 : 1); *p = *w; break;
    case 8: *w = 2 * ref_uniform(r, 1, R / 2 > 0 ? R / 2 : 1); *p = *w + q; break;
    case 9: *w = ref_uniform(r, 100 * R, 100 * R + R / 10); *p = ref_uniform(r, 1, R); break;
    default: *w = ref_uniform(r, 1, R); *p = ref_uniform(r, 1, R); break;
  }
}

int64_t ref_gen01(ref_rng *r, int type, int n, int64_t R, int64_t *p, int64_t *w)
{
  int i, H = 100;
  int64_t sw = 0, c, h;
  if (type >= 11 && type <= 13) {   /* span(2,10) */
    int64_t sp[2], swt[2], mm = 10;
    for (i = 0; i < 2; i++) {
      gen_item(r, type - 10, R, &sp[i], &swt[i]);
      sp[i] = sp[i] / (mm + 1) > 0 ? sp[i] / (mm + 1) : 1;
      swt[i] = swt[i] / (mm + 1) > 0 ? swt[i] / (mm + 1) : 1;
    }
    for (i = 0; i < n; i++) {
      int k = (int) ref_uniform(r, 0, 1);
      int64_t a = ref_uniform(r, 1, mm);
      p[i] = a * sp[k]; w[i] = a * swt[k];
    }
  } else {
    for (i = 0; i < n; i++) gen_item(r, type, R, &p[i], &w[i]);
  }
  for (i = 0; i < n; i++) sw += w[i];
  h = ref_uniform(r, 1, H);
  c = (h * sw) / (H + 1);
  if ((type == 7 || type == 8) && c % 2 == 0) c = c > 0 ? c - 1 : 1;
  return c;
}
