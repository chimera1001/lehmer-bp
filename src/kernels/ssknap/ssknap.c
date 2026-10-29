/* ssknap.c — suddency knapsack (see ssknap.h). LBP, 2026-10-06.
 * New code. Item types are processed in non-decreasing weight; for every
 * capacity C the DP keeps the best pattern under the order
 * (profit, load, number of copies of the current type) (each "larger is better"),
 * which yields the profit-max, then load-max, then lexicographically largest
 * non-increasing weight sequence (the last criterion: patterns that tie on
 * profit and load are compared at the largest type first, and more copies of
 * the largest type is lexicographically larger). The order is invariant under
 * adding the same chunk to both candidates, so the binary-splitting 0/1 DP
 * computes the exact maximum.
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ssknap.h"

#define MAX(a,b) ((a) > (b) ? (a) : (b))

typedef struct { int32_t type; stype t; stype tw; double tp; } chunk;   /* t copies of a type */
typedef struct { stype w, m; double p; int32_t id; } titem;            /* reduced item type */

struct ssknap_workspace {
  int32_t n_max;
  ssknap_variant variant;
  /* last problem (for backtrack) */
  int32_t n, nt;          /* caller items, reduced types */
  stype   c;
  titem  *ty;             /* reduced types, non-decreasing weight */
  btype  *fixed;          /* x of non-DP items (w = 0: m, else 0) per caller item */
  /* DP arrays */
  double  *P;  stype *L;  stype *cnt;  size_t ccap;
  chunk   *ch; size_t chcap; int32_t nch;
  uint64_t *bits; size_t bitcap; size_t words;   /* split: nch rows of `words` words */
  int32_t *K; size_t kcap;                       /* queue: nt rows of c+1 counts */
  long double *oP; size_t ocap;                   /* queue: residue-class copies */
  stype   *oL; size_t olcap;
  stype   *dq; size_t dqcap;
  int     valid;
};

static int cmp_types(const void *a, const void *b)
{
  const titem *x = a, *y = b;
  if (x->w != y->w) return x->w < y->w ? -1 : 1;
  return x->id < y->id ? -1 : (x->id > y->id);
}

static void *growp(void *p, size_t *cap, size_t need, size_t sz, int *ok)
{
  void *q;
  size_t nc;
  if (*cap >= need) return p;
  nc = MAX(need, 2 * *cap);
  q = realloc(p, nc * sz);
  if (q == NULL) { *ok = 0; return p; }
  *cap = nc;
  return q;
}

ssknap_workspace *KS_SYM(ssknap_workspace_alloc)(int32_t n_max, itype c_max)
{
  ssknap_workspace *ws;
  (void) c_max;
  if (n_max < 0) return NULL;
  ws = calloc(1, sizeof(*ws));
  if (!ws) return NULL;
  ws->n_max = n_max;
  ws->variant = SSKNAP_SPLIT;
  ws->ty = malloc(((size_t) n_max + 1) * sizeof(titem));
  ws->fixed = malloc(((size_t) n_max + 1) * sizeof(btype));
  if (!ws->ty || !ws->fixed) { KS_SYM(ssknap_workspace_free)(ws); return NULL; }
  return ws;
}

void KS_SYM(ssknap_workspace_free)(ssknap_workspace *ws)
{
  if (!ws) return;
  free(ws->ty); free(ws->fixed); free(ws->P); free(ws->L); free(ws->cnt);
  free(ws->ch); free(ws->bits); free(ws->K); free(ws->oP); free(ws->oL); free(ws->dq);
  free(ws);
}

void KS_SYM(ssknap_set_variant)(ssknap_workspace *ws, ssknap_variant v)
{
  if (ws) ws->variant = v;
}

/* reduce: validate, fix w = 0 items, drop w > c / m <= 0 / p < 0, cap m,
   sort by weight; returns the profit of the fixed items in *pfix */
static ks_status reduce(const ssknap_problem *P, ssknap_workspace *ws, double *pfix)
{
  int32_t j, k = 0;
  stype c;
  double pf = 0;
  if (!P || !ws || P->n < 0 || P->n > ws->n_max || P->c < 0 || (P->n > 0 && !P->items)) return KS_BADINPUT;
  c = (stype) P->c;
  for (j = 0; j < P->n; j++) {
    const ssknap_item *it = &P->items[j];
    if (it->w < 0 || isnan(it->p) || isinf(it->p)) return KS_BADINPUT;
    ws->fixed[j] = 0;
    if (it->m <= 0 || it->p < 0 || (stype) it->w > c) continue;
    if (it->w == 0) { ws->fixed[j] = it->m; pf += (double) it->m * it->p; continue; }
    ws->ty[k].w = it->w;
    ws->ty[k].m = it->m < c / (stype) it->w ? it->m : c / (stype) it->w;
    ws->ty[k].p = it->p;
    ws->ty[k].id = j;
    k++;
  }
  qsort(ws->ty, (size_t) k, sizeof(titem), cmp_types);
  ws->n = P->n; ws->nt = k; ws->c = c;
  *pfix = pf;
  return KS_OK;
}

/* candidate (p, l, k) better than incumbent (P, L, K)? */
#define BETTER(p, l, k, P0, L0, K0) ((p) > (P0) || ((p) == (P0) && ((l) > (L0) || ((l) == (L0) && (k) > (K0)))))

static ks_status table_split(ssknap_workspace *ws)
{
  stype c = ws->c, C;
  int32_t i, j;
  int ok = 1;
  /* chunks 1, 2, 4, ..., remainder per type */
  ws->nch = 0;
  for (i = 0; i < ws->nt; i++) {
    stype mm = ws->ty[i].m, t = 1;
    while (mm > 0) {
      stype u = t < mm ? t : mm;
      ws->ch = growp(ws->ch, &ws->chcap, (size_t) ws->nch + 1, sizeof(chunk), &ok);
      if (!ok) return KS_NOMEM;
      ws->ch[ws->nch].type = i; ws->ch[ws->nch].t = u;
      ws->ch[ws->nch].tw = u * ws->ty[i].w; ws->ch[ws->nch].tp = (double) u * ws->ty[i].p;
      ws->nch++;
      mm -= u; t += t;
    }
  }
  ws->words = (size_t) c / 64 + 1;
  ws->bits = growp(ws->bits, &ws->bitcap, (size_t) ws->nch * ws->words + 1, sizeof(uint64_t), &ok);
  if (!ok) return KS_NOMEM;
  memset(ws->bits, 0, ((size_t) ws->nch * ws->words + 1) * sizeof(uint64_t));
  for (C = 0; C <= c; C++) { ws->P[C] = 0; ws->L[C] = 0; ws->cnt[C] = 0; }
  for (j = 0; j < ws->nch; j++) {
    const chunk *h = &ws->ch[j];
    uint64_t *row = ws->bits + (size_t) j * ws->words;
    if (j == 0 || ws->ch[j - 1].type != h->type) for (C = 0; C <= c; C++) ws->cnt[C] = 0;
    for (C = c; C >= h->tw; C--) {
      double p = ws->P[C - h->tw] + h->tp;
      stype l = ws->L[C - h->tw] + h->tw, k = ws->cnt[C - h->tw] + h->t;
      if (BETTER(p, l, k, ws->P[C], ws->L[C], ws->cnt[C])) {
        ws->P[C] = p; ws->L[C] = l; ws->cnt[C] = k;
        row[C >> 6] |= (uint64_t) 1 << (C & 63);
      }
    }
  }
  return KS_OK;
}

static ks_status table_queue(ssknap_workspace *ws)
{
  stype c = ws->c, C;
  int32_t i;
  int ok = 1;
  ws->K = growp(ws->K, &ws->kcap, (size_t) ws->nt * ((size_t) c + 1) + 1, sizeof(int32_t), &ok);
  if (!ok) return KS_NOMEM;
  for (C = 0; C <= c; C++) { ws->P[C] = 0; ws->L[C] = 0; }
  for (i = 0; i < ws->nt; i++) {
    stype w = ws->ty[i].w, m = ws->ty[i].m, r;
    long double p = ws->ty[i].p;
    int32_t *Krow = ws->K + (size_t) i * ((size_t) c + 1);
    size_t len = (size_t) (c / w) + 1;
    ws->oP = growp(ws->oP, &ws->ocap, len, sizeof(long double), &ok);
    if (ok) ws->oL = growp(ws->oL, &ws->olcap, len, sizeof(stype), &ok);
    if (ok) ws->dq = growp(ws->dq, &ws->dqcap, len, sizeof(stype), &ok);
    if (!ok) return KS_NOMEM;
    for (r = 0; r < w && r <= c; r++) {
      stype jn = (c - r) / w, jj, head = 0, tail = 0;
      for (jj = 0; jj <= jn; jj++) { ws->oP[jj] = ws->P[r + jj * w]; ws->oL[jj] = ws->L[r + jj * w]; }
      for (jj = 0; jj <= jn; jj++) {
        /* push t = jj: drop worse candidates at the back (key order is
           independent of the position: (oP[t] - t p, oL[t] - t w, -t)) */
        while (tail > head) {
          stype t = ws->dq[tail - 1];
          long double kt = ws->oP[t] - (long double) t * p, kn = ws->oP[jj] - (long double) jj * p;
          stype lt = ws->oL[t] - t * w, ln = ws->oL[jj] - jj * w;
          if (kn > kt || (kn == kt && ln > lt)) tail--; else break;
        }
        ws->dq[tail++] = jj;
        while (ws->dq[head] < jj - m) head++;
        {
          stype t = ws->dq[head], k = jj - t;
          stype CC = r + jj * w;
          ws->P[CC] = (double) (ws->oP[t] + (long double) k * p);
          ws->L[CC] = ws->oL[t] + k * w;
          Krow[CC] = (int32_t) k;
        }
      }
    }
  }
  return KS_OK;
}

ks_status KS_SYM(ssknap_table)(const ssknap_problem *P, ssknap_workspace *ws, double *f)
{
  double pf;
  stype C;
  int ok = 1;
  ks_status st = reduce(P, ws, &pf);
  if (st != KS_OK) { if (ws) ws->valid = 0; return st; }
  ws->P = growp(ws->P, &ws->ccap, (size_t) ws->c + 1, sizeof(double), &ok);
  if (ok) { size_t cc = ws->ccap; ws->L = realloc(ws->L, cc * sizeof(stype)); ws->cnt = realloc(ws->cnt, cc * sizeof(stype));
            if (!ws->L || !ws->cnt) ok = 0; }
  if (!ok) { ws->valid = 0; return KS_NOMEM; }
  st = ws->variant == SSKNAP_QUEUE ? table_queue(ws) : table_split(ws);
  if (st != KS_OK) { ws->valid = 0; return st; }
  ws->valid = 1;
  if (f) for (C = 0; C <= ws->c; C++) f[C] = ws->P[C] + pf;
  return KS_OK;
}

ks_status KS_SYM(ssknap_backtrack)(const ssknap_workspace *ws, itype C0, btype *x)
{
  int32_t j;
  stype C = (stype) C0;
  if (!ws || !ws->valid || C < 0 || C > ws->c || !x) return KS_BADINPUT;
  for (j = 0; j < ws->n; j++) x[j] = ws->fixed[j];
  if (ws->variant == SSKNAP_QUEUE) {
    for (j = ws->nt - 1; j >= 0; j--) {
      stype k = ws->K[(size_t) j * ((size_t) ws->c + 1) + (size_t) C];
      x[ws->ty[j].id] = (btype) k;
      C -= k * ws->ty[j].w;
    }
  } else {
    for (j = ws->nch - 1; j >= 0; j--) {
      const uint64_t *row = ws->bits + (size_t) j * ws->words;
      if (row[C >> 6] >> (C & 63) & 1) {
        x[ws->ty[ws->ch[j].type].id] = (btype) (x[ws->ty[ws->ch[j].type].id] + ws->ch[j].t);
        C -= ws->ch[j].tw;
      }
    }
  }
  return C >= 0 ? KS_OK : KS_BADINPUT;
}

ks_status KS_SYM(ssknap_solve)(const ssknap_problem *P, ssknap_workspace *ws, btype *x, double *z, itype *load)
{
  ks_status st = KS_SYM(ssknap_table)(P, ws, NULL);
  double pf = 0;
  int32_t j;
  if (st != KS_OK) return st;
  for (j = 0; j < P->n; j++) if (ws->fixed[j] > 0) pf += (double) ws->fixed[j] * P->items[j].p;
  if (z) *z = ws->P[ws->c] + pf;
  if (load) *load = (itype) ws->L[ws->c];
  return x ? KS_SYM(ssknap_backtrack)(ws, P->c, x) : KS_OK;
}

ks_status KS_SYM(ssknap_subsetsum)(const ssknap_problem *P, ssknap_workspace *ws, uint64_t *reach)
{
  double pf;
  int32_t i;
  size_t words, q, k;
  ks_status st = reduce(P, ws, &pf);
  if (st != KS_OK) return st;
  if (!reach) return KS_BADINPUT;
  ws->valid = 0;   /* tables of the last ssknap_table are not kept here */
  words = (size_t) ws->c / 64 + 1;
  memset(reach, 0, words * sizeof(uint64_t));
  reach[0] = 1;
  for (i = 0; i < ws->nt; i++) {
    stype mm = ws->ty[i].m, t = 1;
    while (mm > 0) {
      stype u = t < mm ? t : mm, sh = u * ws->ty[i].w;
      size_t ws_ = (size_t) sh / 64, bs = (size_t) sh % 64;
      /* reach |= reach << sh  (from the top word down) */
      for (q = words; q-- > ws_; ) {
        uint64_t v = reach[q - ws_] << bs;
        if (bs && q - ws_ > 0) v |= reach[q - ws_ - 1] >> (64 - bs);
        reach[q] |= v;
      }
      mm -= u; t += t;
    }
  }
  /* clear bits above c */
  k = (size_t) ws->c % 64;
  if (k != 63) reach[words - 1] &= (((uint64_t) 1 << (k + 1)) - 1);
  return KS_OK;
}

/* LBP: SS-1 by bitsets. Row i of ws->bits holds the loads
   reachable with types 0..i (non-decreasing weight; row -1 = {0}). The pattern
   is recovered from the largest type down, taking at each type the largest
   count that leaves a load reachable by the smaller types: this is the
   lexicographically largest non-increasing weight sequence among the patterns
   of maximum load (the same tie order as ssknap_solve with p = w).
   Memory: nt * (c/64 + 1) words. */
static int reach_bit(const uint64_t *row, stype C)
{
  return row == NULL ? C == 0 : (int) (row[C >> 6] >> (C & 63) & 1);
}

ks_status KS_SYM(ssknap_subsetsum_best)(const ssknap_problem *P, ssknap_workspace *ws, btype *x, itype *load)
{
  double pf;
  int32_t i, j;
  size_t words, q;
  stype C, best;
  int ok = 1;
  ks_status st = reduce(P, ws, &pf);
  if (st != KS_OK) return st;
  if (!x) return KS_BADINPUT;
  ws->valid = 0;
  words = (size_t) ws->c / 64 + 1;
  ws->bits = growp(ws->bits, &ws->bitcap, (size_t) (ws->nt > 0 ? ws->nt : 1) * words, sizeof(uint64_t), &ok);
  if (!ok) return KS_NOMEM;
  for (i = 0; i < ws->nt; i++) {
    uint64_t *row = ws->bits + (size_t) i * words;
    stype mm = ws->ty[i].m, t = 1;
    if (i == 0) { memset(row, 0, words * sizeof(uint64_t)); row[0] = 1; }
    else memcpy(row, row - words, words * sizeof(uint64_t));
    while (mm > 0) {
      stype u = t < mm ? t : mm, sh = u * ws->ty[i].w;
      size_t ws_ = (size_t) sh / 64, bs = (size_t) sh % 64;
      for (q = words; q-- > ws_; ) {
        uint64_t v = row[q - ws_] << bs;
        if (bs && q - ws_ > 0) v |= row[q - ws_ - 1] >> (64 - bs);
        row[q] |= v;
      }
      mm -= u; t += t;
    }
  }
  for (j = 0; j < ws->n; j++) x[j] = ws->fixed[j];
  best = 0;
  if (ws->nt > 0) {
    const uint64_t *top = ws->bits + (size_t) (ws->nt - 1) * words;
    for (C = ws->c; C > 0; C--) if (reach_bit(top, C)) break;
    best = C;
  }
  C = best;
  for (i = ws->nt - 1; i >= 0; i--) {
    const uint64_t *below = i > 0 ? ws->bits + (size_t) (i - 1) * words : NULL;
    stype w = ws->ty[i].w, k = ws->ty[i].m < C / w ? ws->ty[i].m : C / w;
    while (k > 0 && !reach_bit(below, C - k * w)) k--;
    x[ws->ty[i].id] = (btype) k;
    C -= k * w;
  }
  if (C != 0) return KS_BADINPUT;   /* cannot happen */
  if (load) *load = (itype) best;
  return KS_OK;
}
