/* enumknap.c — enumeration of the patterns above a value threshold (see enumknap.h).
 * LBP, 2026-10-07. New code;.
 *
 * Order. Positions 0..n-1 hold the types: first those with p > 0 in non-increasing
 * p/w (ties: smaller type index), then p = 0, then p < 0 (ties: index). The Dantzig
 * bound of positions s.. at capacity r uses only the p > 0 prefix: with prefix
 * sums CW (weights m w) and CP (profits m p) over that prefix, the largest u with
 * CW[u] - CW[s] <= r is found by binary search and the bound is
 * CP[u] - CP[s] + floor(p_u (r - CW[u] + CW[s]) / w_u) (exact in __int128).
 *
 * DP bound. F[t][r] = max { Σ_{u >= t} p_u x_u: x_u <= m_u, Σ w_u x_u <= r } over the
 * positions t..n-1 (row t = row t+1 plus the binary chunks of the type at t, 0/1 style
 * in decreasing r; non-decreasing in r). Used instead of the Dantzig bound when
 * (n + 1)(c + 1) <= dp_cells. Without the DP the count loop stops at the first cut on a
 * p > 0 position with no term (monotone bound, below); with it, it continues. The DP bound
 * needs no ratio order, so with it the types that occur in a term come first (then the
 * others by ratio): every term is resolved near the top of the search and the optimistic
 * part RP vanishes below it.
 *
 * Terms. A term is resolved at the later position of its types; its value (pair /
 * count) or its rule (apart / together) is applied when that position's count is
 * chosen. RP[t] = Σ max(v, 0) over the value terms resolved at positions >= t (the
 * optimistic part of the bound).
 *
 * Search. rec(t, r, V): counts x = min(m, r / w).. 0 for the type at position t;
 * for each, the terms resolved at t are applied (a broken rule skips x), and the
 * subtree is entered iff V' + RP[t+1] + D(t+1, r - x w) >= thr. On a p > 0 position
 * with no term resolved there the bound is non-increasing as x decreases (the freed
 * capacity is worth at most p_t / w_t per unit, and floor(f + p) = floor(f) + p), so
 * the loop stops at the first cut. Leaves (t = n) with x != 0 and V >= thr are
 * emitted. Every pattern of E passes every bound test on its path (the bound
 * dominates every completion), so E is enumerated exactly.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "enumknap.h"

typedef __int128 prod;
#define MIN(a,b) ((a) < (b) ? (a) : (b))

struct enumknap_workspace {
  int32_t n_cap, t_cap;
  int32_t *ord, *pos, *tstart, *tlist, *stk, *idx;
  stype *pw, *ww, *mc, *CW, *CP, *RP;
  btype *x, *cnt;
  stype *F; size_t fcap;               /* DP bound (n + 1) x (c + 1)  */
};

typedef struct {
  const enumknap_problem *P;
  enumknap_workspace *ws;
  enumknap_result *res;
  int32_t n, npos, nnz;
  int dp;
  size_t stride;
  uint64_t max_nodes;
  double deadline;
  int stop;
} search;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

static int grow(enumknap_workspace *ws, int32_t n, int32_t nt) {
  if (n <= ws->n_cap && nt <= ws->t_cap) return 1;
  int32_t N = n > ws->n_cap ? n : ws->n_cap, T = nt > ws->t_cap ? nt : ws->t_cap;
  size_t a = (size_t) N + 1;
  free(ws->ord); free(ws->pos); free(ws->tstart); free(ws->tlist); free(ws->stk); free(ws->idx);
  free(ws->pw); free(ws->ww); free(ws->mc); free(ws->CW); free(ws->CP); free(ws->RP); free(ws->x); free(ws->cnt);
  ws->ord = malloc(a * sizeof(int32_t)); ws->pos = malloc(a * sizeof(int32_t));
  ws->tstart = malloc((a + 1) * sizeof(int32_t)); ws->tlist = malloc(((size_t) T + 1) * sizeof(int32_t));
  ws->stk = malloc(a * sizeof(int32_t)); ws->idx = malloc(a * sizeof(int32_t));
  ws->pw = malloc(a * sizeof(stype)); ws->ww = malloc(a * sizeof(stype)); ws->mc = malloc(a * sizeof(stype));
  ws->CW = malloc((a + 1) * sizeof(stype)); ws->CP = malloc((a + 1) * sizeof(stype)); ws->RP = malloc((a + 1) * sizeof(stype));
  ws->x = malloc(a * sizeof(btype)); ws->cnt = malloc(a * sizeof(btype));
  ws->n_cap = N; ws->t_cap = T;
  return ws->ord && ws->pos && ws->tstart && ws->tlist && ws->stk && ws->idx && ws->pw && ws->ww && ws->mc && ws->CW &&
         ws->CP && ws->RP && ws->x && ws->cnt;
}

enumknap_workspace *KS_SYM(enumknap_workspace_alloc)(int32_t n_max, int32_t nterms_max) {
  enumknap_workspace *ws = calloc(1, sizeof(*ws));
  if (!ws) return NULL;
  ws->n_cap = -1; ws->t_cap = -1;
  if (!grow(ws, n_max > 0 ? n_max : 1, nterms_max > 0 ? nterms_max : 1)) { KS_SYM(enumknap_workspace_free)(ws); return NULL; }
  return ws;
}

void KS_SYM(enumknap_workspace_free)(enumknap_workspace *ws) {
  if (!ws) return;
  free(ws->ord); free(ws->pos); free(ws->tstart); free(ws->tlist); free(ws->stk); free(ws->idx);
  free(ws->pw); free(ws->ww); free(ws->mc); free(ws->CW); free(ws->CP); free(ws->RP); free(ws->x); free(ws->cnt);
  free(ws->F);
  free(ws);
}

/* bound of positions s.. at capacity r: the DP value, or the Dantzig bound (p > 0 prefix only) */
static stype dantzig(const search *S, int32_t s, stype r) {
  const enumknap_workspace *ws = S->ws;
  if (S->dp) return r < 0 ? 0 : ws->F[(size_t) s * S->stride + (size_t) r];
  if (s >= S->npos || r <= 0) return 0;
  int32_t lo = s, hi = S->npos;   /* largest u in [s, npos] with CW[u] - CW[s] <= r */
  while (lo < hi) {
    int32_t mid = lo + (hi - lo + 1) / 2;
    if (ws->CW[mid] - ws->CW[s] <= r) lo = mid; else hi = mid - 1;
  }
  stype b = ws->CP[lo] - ws->CP[s];
  if (lo < S->npos) {
    stype rem = r - (ws->CW[lo] - ws->CW[s]);
    b += (stype) (((prod) ws->pw[lo] * (prod) rem) / (prod) ws->ww[lo]);
  }
  return b;
}

static int cmpByRatio(const enumknap_item *it, int32_t a, int32_t b) {
  /* -1 if a before b */
  const ptype pa = it[a].p, pb = it[b].p;
  const int ga = pa > 0 ? 0 : pa == 0 ? 1 : 2, gb = pb > 0 ? 0 : pb == 0 ? 1 : 2;
  if (ga != gb) return ga < gb ? -1 : 1;
  if (ga == 0) {
    const prod l = (prod) pa * (prod) it[b].w, r = (prod) pb * (prod) it[a].w;
    if (l != r) return l > r ? -1 : 1;
  }
  return a < b ? -1 : (a > b ? 1 : 0);
}

static void emitLeaf(search *S, stype V) {
  enumknap_workspace *ws = S->ws;
  const enumknap_problem *P = S->P;
  if (P->max_patterns > 0 && S->res->count >= P->max_patterns) { S->res->capped = 1; S->stop = 1; return; }
  int32_t k = S->nnz;
  for (int32_t q = 0; q < k; ++q) ws->idx[q] = ws->stk[q];
  for (int32_t q = 1; q < k; ++q) {   /* insertion sort (nnz is small) */
    int32_t v = ws->idx[q], r = q - 1;
    while (r >= 0 && ws->idx[r] > v) { ws->idx[r + 1] = ws->idx[r]; --r; }
    ws->idx[r + 1] = v;
  }
  for (int32_t q = 0; q < k; ++q) ws->cnt[q] = ws->x[ws->idx[q]];
  ++S->res->count;
  if (P->emit && P->emit(P->ctx, k, ws->idx, ws->cnt, V)) { S->res->stopped = 1; S->stop = 1; }
}

static void rec(search *S, int32_t t, stype r, stype V) {
  enumknap_workspace *ws = S->ws;
  const enumknap_problem *P = S->P;
  if (t == S->n) {
    if (S->nnz > 0 && V >= P->thr) emitLeaf(S, V);
    return;
  }
  const int32_t ty = ws->ord[t];
  const stype w = ws->ww[t], p = ws->pw[t];
  stype maxx = MIN(ws->mc[t], r / w);
  const int32_t t0 = ws->tstart[t], t1 = ws->tstart[t + 1];
  const int monotone = !S->dp && t < S->npos && t0 == t1;
  for (stype xx = maxx; xx >= 0 && !S->stop; --xx) {
    if (++S->res->nodes, S->max_nodes && S->res->nodes > S->max_nodes) { S->res->limit = 1; S->stop = 1; return; }
    if (S->deadline > 0 && (S->res->nodes & 4095) == 0 && now() > S->deadline) { S->res->limit = 1; S->stop = 1; return; }
    ws->x[ty] = (btype) xx;
    stype V2 = V + xx * p;
    int ok = 1;
    for (int32_t q = t0; q < t1 && ok; ++q) {
      const enumknap_term *T = &P->terms[ws->tlist[q]];
      int hit;
      switch (T->kind) {
        case ENUMKNAP_COUNT: hit = ws->x[T->i] >= T->k; if (hit) V2 += T->v; break;
        case ENUMKNAP_PAIR: hit = ws->x[T->i] >= 1 && ws->x[T->j] >= 1; if (hit) V2 += T->v; break;
        case ENUMKNAP_APART: ok = !(ws->x[T->i] >= 1 && ws->x[T->j] >= 1); break;
        default: ok = (ws->x[T->i] >= 1) == (ws->x[T->j] >= 1); break;
      }
    }
    if (!ok) continue;
    const stype r2 = r - xx * w;
    if (V2 + ws->RP[t + 1] + dantzig(S, t + 1, r2) < P->thr) {
      if (monotone) break;
      continue;
    }
    if (xx > 0) ws->stk[S->nnz++] = ty;
    rec(S, t + 1, r2, V2);
    if (xx > 0) --S->nnz;
  }
  ws->x[ty] = 0;
}

ks_status KS_SYM(enumknap_solve)(const enumknap_problem *P, enumknap_workspace *ws, const ks_limits *lim, enumknap_result *res) {
  memset(res, 0, sizeof(*res));
  res->status = KS_BADINPUT;
  if (!P || !ws || P->n < 0 || P->c < 0 || P->nterms < 0 || (P->n > 0 && !P->items) || (P->nterms > 0 && !P->terms)) return res->status;
  const int32_t n = P->n;
  prod tot = 0;
  for (int32_t i = 0; i < n; ++i) {
    if (P->items[i].w <= 0 || P->items[i].m < 0) return res->status;
    const stype m = MIN((stype) P->items[i].m, (stype) (P->c / P->items[i].w));
    tot += (prod) (P->items[i].p < 0 ? -P->items[i].p : P->items[i].p) * (prod) m;
  }
  for (int32_t q = 0; q < P->nterms; ++q) {
    const enumknap_term *T = &P->terms[q];
    if (T->kind < ENUMKNAP_PAIR || T->kind > ENUMKNAP_TOGETHER || T->i < 0 || T->i >= n) return res->status;
    if (T->kind == ENUMKNAP_COUNT && T->k < 1) return res->status;
    if (T->kind != ENUMKNAP_COUNT && (T->j < 0 || T->j >= n || T->j == T->i)) return res->status;
    tot += (prod) (T->v < 0 ? -T->v : T->v);
  }
  if (tot > (prod) (KS_STYPE_MAX / 4)) { res->status = KS_OVERFLOW; return res->status; }
  if (!grow(ws, n, P->nterms)) { res->status = KS_NOMEM; return res->status; }
  /* DP bound applicable? */
  const int64_t cells = P->dp_cells == 0 ? ((int64_t) 1 << 23) : P->dp_cells;
  int useDp = cells > 0 && (prod) (n + 1) * (prod) ((int64_t) P->c + 1) <= (prod) cells;
  if (useDp) {   /* allocate first: the term-first order is valid only with the DP bound */
    const size_t need = (size_t) (n + 1) * ((size_t) P->c + 1);
    if (ws->fcap < need) {
      free(ws->F);
      ws->F = malloc(need * sizeof(stype));
      ws->fcap = ws->F ? need : 0;
    }
    if (!ws->F) useDp = 0;
  }
  /* order: insertion sort by ratio (n is a few hundred types at most); with the DP bound the types of the
     terms first (ws->x marks them) */
  for (int32_t i = 0; i < n; ++i) ws->x[i] = 0;
  if (useDp)
    for (int32_t q = 0; q < P->nterms; ++q) { ws->x[P->terms[q].i] = 1; ws->x[P->terms[q].j] = 1; }
  for (int32_t i = 0; i < n; ++i) {
    int32_t r = i - 1;
    while (r >= 0 && (ws->x[i] > ws->x[ws->ord[r]] || (ws->x[i] == ws->x[ws->ord[r]] && cmpByRatio(P->items, i, ws->ord[r]) < 0))) {
      ws->ord[r + 1] = ws->ord[r];
      --r;
    }
    ws->ord[r + 1] = i;
  }
  search S;
  memset(&S, 0, sizeof(S));
  S.P = P; S.ws = ws; S.res = res; S.n = n;
  S.npos = 0;
  ws->CW[0] = 0; ws->CP[0] = 0;
  for (int32_t t = 0; t < n; ++t) {
    const int32_t ty = ws->ord[t];
    ws->pos[ty] = t;
    ws->pw[t] = P->items[ty].p;
    ws->ww[t] = P->items[ty].w;
    ws->mc[t] = MIN((stype) P->items[ty].m, (stype) (P->c / P->items[ty].w));
    ws->x[ty] = 0;
    if (P->items[ty].p > 0 && S.npos == t) {   /* the Dantzig prefix (ratio order without the DP) */
      S.npos = t + 1;
      ws->CW[t + 1] = ws->CW[t] + ws->mc[t] * ws->ww[t];
      ws->CP[t + 1] = ws->CP[t] + ws->mc[t] * ws->pw[t];
    }
  }
  /* terms by resolve position (CSR, stable) and the optimistic suffix RP */
  for (int32_t t = 0; t <= n; ++t) { ws->tstart[t] = 0; ws->RP[t] = 0; }
  for (int32_t q = 0; q < P->nterms; ++q) {
    const enumknap_term *T = &P->terms[q];
    int32_t at = ws->pos[T->i];
    if (T->kind != ENUMKNAP_COUNT && ws->pos[T->j] > at) at = ws->pos[T->j];
    ++ws->tstart[at + 1];
    if ((T->kind == ENUMKNAP_PAIR || T->kind == ENUMKNAP_COUNT) && T->v > 0) ws->RP[at] += T->v;
  }
  for (int32_t t = 0; t < n; ++t) ws->tstart[t + 1] += ws->tstart[t];
  for (int32_t t = n - 1; t >= 0; --t) ws->RP[t] += ws->RP[t + 1];
  {
    /* fill tlist stably: positions' write cursors in idx (n + 1 ints available) */
    for (int32_t t = 0; t < n; ++t) ws->idx[t] = ws->tstart[t];
    for (int32_t q = 0; q < P->nterms; ++q) {
      const enumknap_term *T = &P->terms[q];
      int32_t at = ws->pos[T->i];
      if (T->kind != ENUMKNAP_COUNT && ws->pos[T->j] > at) at = ws->pos[T->j];
      ws->tlist[ws->idx[at]++] = q;
    }
  }
  {   /* DP bound */
    if (useDp) {
      {
        S.dp = 1;
        S.stride = (size_t) P->c + 1;
        stype *Fn = ws->F + (size_t) n * S.stride;
        for (size_t r = 0; r < S.stride; ++r) Fn[r] = 0;
        for (int32_t t = n - 1; t >= 0; --t) {
          stype *Ft = ws->F + (size_t) t * S.stride, *F1 = Ft + S.stride;
          memcpy(Ft, F1, S.stride * sizeof(stype));
          if (ws->pw[t] <= 0) continue;
          stype left = ws->mc[t];
          for (stype ch = 1; left > 0; ch *= 2) {
            const stype k = ch < left ? ch : left;
            left -= k;
            const stype kw = k * ws->ww[t], kp = k * ws->pw[t];
            for (stype r = (stype) P->c; r >= kw; --r)
              if (Ft[r - kw] + kp > Ft[r]) Ft[r] = Ft[r - kw] + kp;
          }
        }
      }
    }
    res->dp = S.dp;
  }
  S.max_nodes = lim ? lim->max_nodes : 0;
  S.deadline = (lim && lim->max_seconds > 0) ? now() + lim->max_seconds : 0;
  if (n > 0) rec(&S, 0, (stype) P->c, 0);
  res->status = S.stop ? KS_LIMIT : KS_OK;
  return res->status;
}
