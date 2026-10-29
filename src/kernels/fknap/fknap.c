/* fknap.c — forbidden-aware bounded knapsack by K-dominance (see fknap.h).
 * LBP, 2026-10-06. New code;.
 *
 * Representation. The weight-indexed DP table is stored sparsely: a list of
 * states sorted by weight (ascending), each weight holding at most K states
 * sorted by profit (descending), pairwise distinct as count vectors. A state is
 * (weight, profit, 64-bit hash of its count vector, history node). Histories
 * are "parent pointer + delta": node = (chunk index, parent node); node 0 is the
 * empty pattern. Unreachable nodes are removed by mark & compact.
 *
 * Stages. Item types in non-increasing p/w (zero-weight positive-profit types
 * first, non-positive zero-weight types last), each split into binary chunks
 * 1, 2, 4,..., rest. Processing chunk j merges the list with its copy shifted by
 * the chunk (weight t*w, profit t*p) and keeps, per weight, the K best distinct
 * candidates whose profit exceeds the K-th best profit kept at smaller weights
 * (K-dominance; a min-heap of the K best profits so far = the
 * "running K-th best profit" prefix array). Then a state is removed if its upper
 * bound (profit + Dantzig bound of the remaining chunks) is below the K-th best
 * profit of the list (K distinct kept patterns beat every completion).
 * Final scan: states by profit (desc), the first non-forbidden ones are returned.
 * The correctness argument is in docs/kernels/fknap.md.
 *
 * Hash: h(x) = sum_i x_i r_i (mod 2^64), r_i = splitmix64(i); maintained
 * incrementally (+ t r_i per chunk). Equal (weight, profit, hash) candidates are
 * compared as full vectors (reconstructed from the histories).
 */
#define _POSIX_C_SOURCE 200809L
#include <stdlib.h>
#include <string.h>
#include <setjmp.h>
#include <time.h>

#include "fknap.h"

typedef __int128 prod;
#define MAX(a,b) ((a) > (b) ? (a) : (b))
#define MIN(a,b) ((a) < (b) ? (a) : (b))
#define SINF ((stype) ((((uint64_t) 1) << 62)))

typedef struct { stype p, w, m; int32_t id; } ftype;            /* reduced item type */
typedef struct { int32_t type; stype t, tw, tp; } fchunk;       /* t copies of a type */
typedef struct { stype w, p; uint64_t h; uint32_t node; } fstate;
typedef struct { int32_t chunk; uint32_t parent; } fnode;
typedef struct { uint64_t h; int32_t row; } fhash;

struct fknap_workspace {
  int32_t   n_max;
  size_t    membudget;
  uint64_t *rnd;                       /* n_max hash keys            */
  btype    *v1, *v2;                   /* n_max scratch vectors      */
  ftype    *ty;                        /* n_max reduced types        */
  stype    *bx, *bbest;                /* B&B counts per type        */
  fchunk   *ch;  size_t chcap;
  stype    *suf; size_t sufcap;        /* suffix sums of positive chunk profits */
  fstate   *A, *B; size_t acap, bcap, na;
  fnode    *nodes; size_t nnodes, nodecap, gcnext;
  uint8_t  *mark;  uint32_t *remap; size_t markcap, remapcap;
  fhash    *fb;    size_t fbcap;
  stype    *heap;  size_t heapcap;
  uint32_t *ord;   size_t ordcap;
  /* per call */
  jmp_buf   jb;
  const fknap_problem *P;
  int32_t   nt, nch, K;
  stype     c;
  uint64_t  statecount, max_nodes;
  double    deadline;
  fknap_stats st;
};

/* ---------------------------------------------------------------- utilities */

static double now(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

static uint64_t splitmix64(uint64_t x)
{
  uint64_t z = x + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

/* bytes held by the growable buffers (for the memory budget) */
static size_t memuse(const fknap_workspace *ws)
{
  return ws->acap * sizeof(fstate) + ws->bcap * sizeof(fstate) + ws->nodecap * sizeof(fnode)
       + ws->markcap * sizeof(uint8_t) + ws->remapcap * sizeof(uint32_t) + ws->ordcap * sizeof(uint32_t)
       + ws->chcap * sizeof(fchunk) + ws->sufcap * sizeof(stype) + ws->heapcap * sizeof(stype)
       + ws->fbcap * sizeof(fhash);
}

/* grow *p to >= need elements; over the budget -> KS_LIMIT, failure -> KS_NOMEM */
static void *grow(fknap_workspace *ws, void *p, size_t *cap, size_t need, size_t sz)
{
  size_t nc;
  void *q;
  if (*cap >= need) return p;
  nc = MAX(need, 2 * *cap);
  if (memuse(ws) + nc * sz > ws->membudget) {   /* realloc may hold old + new */
    ws->st.memstop = 1;
    longjmp(ws->jb, KS_LIMIT);
  }
  q = realloc(p, nc * sz);
  if (q == NULL) longjmp(ws->jb, KS_NOMEM);
  *cap = nc;
  return q;
}

static void checklimits(fknap_workspace *ws)
{
  if ((ws->max_nodes && ws->statecount >= ws->max_nodes) || (ws->deadline > 0 && now() >= ws->deadline))
    longjmp(ws->jb, KS_LIMIT);
}

/* ---------------------------------------------------------------- workspace */

fknap_workspace *KS_SYM(fknap_workspace_alloc)(int32_t n_max, itype c_max)
{
  fknap_workspace *ws;
  int32_t i;
  (void) c_max;
  if (n_max < 0) return NULL;
  ws = calloc(1, sizeof(*ws));
  if (!ws) return NULL;
  ws->n_max = n_max;
  ws->membudget = FKNAP_DEFAULT_MEMBUDGET;
  ws->rnd = malloc(((size_t) n_max + 1) * sizeof(uint64_t));
  ws->v1 = malloc(((size_t) n_max + 1) * sizeof(btype));
  ws->v2 = malloc(((size_t) n_max + 1) * sizeof(btype));
  ws->ty = malloc(((size_t) n_max + 1) * sizeof(ftype));
  ws->bx = malloc(((size_t) n_max + 1) * sizeof(stype));
  ws->bbest = malloc(((size_t) n_max + 1) * sizeof(stype));
  if (!ws->rnd || !ws->v1 || !ws->v2 || !ws->ty || !ws->bx || !ws->bbest) { KS_SYM(fknap_workspace_free)(ws); return NULL; }
  for (i = 0; i <= n_max; i++) ws->rnd[i] = splitmix64(0x5EEDF00DULL + (uint64_t) i);
  return ws;
}

void KS_SYM(fknap_workspace_free)(fknap_workspace *ws)
{
  if (!ws) return;
  free(ws->rnd); free(ws->v1); free(ws->v2); free(ws->ty); free(ws->bx); free(ws->bbest);
  free(ws->ch); free(ws->suf); free(ws->A); free(ws->B); free(ws->nodes); free(ws->mark);
  free(ws->remap); free(ws->fb); free(ws->heap); free(ws->ord);
  free(ws);
}

void KS_SYM(fknap_workspace_set_membudget)(fknap_workspace *ws, size_t bytes)
{
  if (ws) ws->membudget = bytes > 0 ? bytes : FKNAP_DEFAULT_MEMBUDGET;
}

/* ---------------------------------------------------------------- forbidden set */

static int cmp_fhash(const void *a, const void *b)
{
  const fhash *x = a, *y = b;
  if (x->h != y->h) return x->h < y->h ? -1 : 1;
  return x->row < y->row ? -1 : (x->row > y->row);
}

static void buildforbid(fknap_workspace *ws)
{
  const fknap_problem *P = ws->P;
  int32_t r, i;
  ws->fb = grow(ws, ws->fb, &ws->fbcap, (size_t) P->nforbid + 1, sizeof(fhash));
  for (r = 0; r < P->nforbid; r++) {
    const btype *f = P->forbid + (size_t) r * (size_t) P->n;
    uint64_t h = 0;
    for (i = 0; i < P->n; i++) h += (uint64_t) f[i] * ws->rnd[i];
    ws->fb[r].h = h; ws->fb[r].row = r;
  }
  qsort(ws->fb, (size_t) P->nforbid, sizeof(fhash), cmp_fhash);
}

/* is the vector v (hash h, n entries) forbidden? */
static boolean isforbidden(const fknap_workspace *ws, const btype *v, uint64_t h)
{
  const fknap_problem *P = ws->P;
  int32_t lo = 0, hi = P->nforbid, i;
  while (lo < hi) { int32_t mid = (lo + hi) / 2; if (ws->fb[mid].h < h) lo = mid + 1; else hi = mid; }
  for (; lo < P->nforbid && ws->fb[lo].h == h; lo++) {
    const btype *f = P->forbid + (size_t) ws->fb[lo].row * (size_t) P->n;
    for (i = 0; i < P->n; i++) if (f[i] != v[i]) break;
    if (i == P->n) return TRUE;
  }
  return FALSE;
}

/* ---------------------------------------------------------------- histories */

static void vec(const fknap_workspace *ws, uint32_t node, btype *v)
{
  memset(v, 0, (size_t) ws->P->n * sizeof(btype));
  while (node != 0) {
    const fchunk *h = &ws->ch[ws->nodes[node].chunk];
    v[ws->ty[h->type].id] = (btype) (v[ws->ty[h->type].id] + h->t);
    node = ws->nodes[node].parent;
  }
}

static uint32_t newnode(fknap_workspace *ws, int32_t chunk, uint32_t parent)
{
  if (ws->nnodes >= (size_t) UINT32_MAX) longjmp(ws->jb, KS_NOMEM);
  ws->nodes = grow(ws, ws->nodes, &ws->nodecap, ws->nnodes + 1, sizeof(fnode));
  ws->nodes[ws->nnodes].chunk = chunk;
  ws->nodes[ws->nnodes].parent = parent;
  return (uint32_t) ws->nnodes++;
}

/* mark & compact: parents precede children in the node array */
static void gcnodes(fknap_workspace *ws)
{
  size_t v, nw = 0, s;
  if (ws->nnodes < ws->gcnext) return;
  ws->mark = grow(ws, ws->mark, &ws->markcap, ws->nnodes, sizeof(uint8_t));
  ws->remap = grow(ws, ws->remap, &ws->remapcap, ws->nnodes, sizeof(uint32_t));
  memset(ws->mark, 0, ws->nnodes);
  ws->mark[0] = 1;
  for (s = 0; s < ws->na; s++) {
    uint32_t u = ws->A[s].node;
    while (!ws->mark[u]) { ws->mark[u] = 1; u = ws->nodes[u].parent; }
  }
  for (v = 0; v < ws->nnodes; v++) {
    if (!ws->mark[v]) continue;
    ws->remap[v] = (uint32_t) nw;
    ws->nodes[nw].chunk = ws->nodes[v].chunk;
    ws->nodes[nw].parent = v == 0 ? 0 : ws->remap[ws->nodes[v].parent];
    nw++;
  }
  for (s = 0; s < ws->na; s++) ws->A[s].node = ws->remap[ws->A[s].node];
  ws->nnodes = nw;
  ws->gcnext = MAX(2 * nw, (size_t) 1 << 20);
  ws->st.gc++;
}

/* ---------------------------------------------------------------- heap (min, size <= K) */

static void heap_push(stype *hp, int32_t *cnt, int32_t K, stype v)
{
  int32_t i;
  if (*cnt == K) {               /* replace the minimum if v is larger, sift down */
    if (v <= hp[0]) return;
    i = 0;
    for (;;) {
      int32_t l = 2 * i + 1, r = l + 1, m = l;
      if (l >= K) break;
      if (r < K && hp[r] < hp[l]) m = r;
      if (hp[m] >= v) break;
      hp[i] = hp[m]; i = m;
    }
    hp[i] = v;
    return;
  }
  i = (*cnt)++;
  while (i > 0 && hp[(i - 1) / 2] > v) { hp[i] = hp[(i - 1) / 2]; i = (i - 1) / 2; }
  hp[i] = v;
}

/* ---------------------------------------------------------------- types and chunks */

/* 0: w = 0 < p (ratio +inf), 1: w > 0, 2: w = 0 and p <= 0 */
static int tcat(const ftype *t) { return t->w == 0 ? (t->p > 0 ? 0 : 2) : 1; }

static int cmp_types(const void *a, const void *b)
{
  const ftype *x = a, *y = b;
  int cx = tcat(x), cy = tcat(y);
  if (cx != cy) return cx < cy ? -1 : 1;
  if (cx == 1) {
    prod l = (prod) x->p * y->w, r = (prod) y->p * x->w;   /* x->p/x->w vs y->p/y->w */
    if (l != r) return l > r ? -1 : 1;
  } else if (x->p != y->p) return x->p > y->p ? -1 : 1;
  return x->id < y->id ? -1 : (x->id > y->id);
}

/* reduced types (p > 0 only unless all) and their chunks */
static void buildtypes(fknap_workspace *ws, boolean all)
{
  const fknap_problem *P = ws->P;
  int32_t j, k = 0, i;
  for (j = 0; j < P->n; j++) {
    const fknap_item *it = &P->items[j];
    stype m = it->m;
    if (m <= 0 || (stype) it->w > ws->c) continue;
    if (!all && it->p <= 0) continue;
    if (it->w > 0 && m > ws->c / (stype) it->w) m = ws->c / (stype) it->w;
    ws->ty[k].p = it->p; ws->ty[k].w = it->w; ws->ty[k].m = m; ws->ty[k].id = j; k++;
  }
  qsort(ws->ty, (size_t) k, sizeof(ftype), cmp_types);
  ws->nt = k;
  ws->nch = 0;
  for (i = 0; i < k; i++) {
    stype mm = ws->ty[i].m, t = 1;
    while (mm > 0) {
      stype u = t < mm ? t : mm;
      ws->ch = grow(ws, ws->ch, &ws->chcap, (size_t) ws->nch + 1, sizeof(fchunk));
      ws->ch[ws->nch].type = i; ws->ch[ws->nch].t = u;
      ws->ch[ws->nch].tw = u * ws->ty[i].w; ws->ch[ws->nch].tp = u * ws->ty[i].p;
      ws->nch++;
      mm -= u; t += t;
    }
  }
  ws->suf = grow(ws, ws->suf, &ws->sufcap, (size_t) ws->nch + 1, sizeof(stype));
  ws->suf[ws->nch] = 0;
  for (i = ws->nch - 1; i >= 0; i--) ws->suf[i] = ws->suf[i + 1] + MAX(ws->ch[i].tp, 0);
}

/* upper bound on the profit of any completion of a state (w, p) by chunks j1.. */
static stype ubound(const fknap_workspace *ws, int32_t j1, stype w, stype p)
{
  const ftype *r;
  stype b;
  if (j1 >= ws->nch) return p;
  b = p + ws->suf[j1];
  r = &ws->ty[ws->ch[j1].type];
  if (r->w > 0) {
    stype f = r->p <= 0 ? 0 : (stype) (((prod) (ws->c - w) * r->p) / r->w);
    if (p + f < b) b = p + f;
  }
  return b;
}

/* ---------------------------------------------------------------- DP */

/* are the vectors of B-state q and of candidate (A-state a, plus chunk j if shifted) equal? */
static boolean samevec(fknap_workspace *ws, const fstate *q, const fstate *a, int32_t j)
{
  int32_t i;
  vec(ws, q->node, ws->v1);
  vec(ws, a->node, ws->v2);
  if (j >= 0) {
    const fchunk *h = &ws->ch[j];
    ws->v2[ws->ty[h->type].id] = (btype) (ws->v2[ws->ty[h->type].id] + h->t);
  }
  for (i = 0; i < ws->P->n; i++) if (ws->v1[i] != ws->v2[i]) return FALSE;
  return TRUE;
}

static void merge(fknap_workspace *ws, int32_t j)
{
  const fchunk *h = &ws->ch[j];
  const uint64_t dh = (uint64_t) h->t * ws->rnd[ws->ty[h->type].id];
  const int32_t K = ws->K;
  size_t na = ws->na, i = 0, k = 0, nb = 0, s;
  int32_t hc = 0;
  stype lb;
  fstate *A, *B, *T;

  ws->B = grow(ws, ws->B, &ws->bcap, 2 * na + 1, sizeof(fstate));
  A = ws->A; B = ws->B;
  for (;;) {
    stype wi = i < na ? A[i].w : SINF;
    stype wk = (k < na && A[k].w + h->tw <= ws->c) ? A[k].w + h->tw : SINF;
    stype W = MIN(wi, wk);
    size_t i1 = i, k1 = k, ii, kk, g0 = nb;
    int32_t sel = 0;
    boolean full = hc == K;
    stype thr = full ? ws->heap[0] : 0;
    if (W == SINF) break;
    while (i1 < na && A[i1].w == W) i1++;
    if (wk == W) while (k1 < na && A[k1].w + h->tw == W) k1++;
    ii = i; kk = k;
    while (sel < K && (ii < i1 || kk < k1)) {
      boolean fromA = ii < i1 && (kk >= k1 || A[ii].p >= A[kk].p + h->tp);
      const fstate *a = fromA ? &A[ii] : &A[kk];
      stype cp = fromA ? a->p : a->p + h->tp;
      uint64_t chh = fromA ? a->h : a->h + dh;
      boolean dup = FALSE;
      if (full && cp <= thr) break;   /* K kept states of smaller weight have profit >= cp */
      for (s = g0; s < nb; s++)
        if (B[s].p == cp && B[s].h == chh) {
          ws->st.collisions++;
          if (samevec(ws, &B[s], a, fromA ? -1 : j)) { dup = TRUE; break; }
        }
      if (!dup) {
        B[nb].w = W; B[nb].p = cp; B[nb].h = chh;
        B[nb].node = fromA ? a->node : newnode(ws, j, a->node);
        nb++; sel++;
      }
      if (fromA) ii++; else kk++;
    }
    ws->st.dom_pruned += (uint64_t) ((i1 - ii) + (k1 - kk));
    for (s = g0; s < nb; s++) heap_push(ws->heap, &hc, K, B[s].p);
    i = i1; k = k1;
  }
  ws->statecount += nb;
  /* bound pruning against the K-th best profit of the list */
  if (hc == K) {
    size_t q = 0;
    lb = ws->heap[0];
    for (s = 0; s < nb; s++) {
      if (ubound(ws, j + 1, B[s].w, B[s].p) < lb) { ws->st.bound_pruned++; continue; }
      B[q++] = B[s];
    }
    nb = q;
  }
  T = ws->A; ws->A = ws->B; ws->B = T;
  { size_t tc = ws->acap; ws->acap = ws->bcap; ws->bcap = tc; }
  ws->na = nb;
  if (nb > ws->st.states_max) ws->st.states_max = nb;
}

static int cmp_ord_ws(const fstate *A, uint32_t x, uint32_t y)
{
  if (A[x].p != A[y].p) return A[x].p > A[y].p ? -1 : 1;
  if (A[x].w != A[y].w) return A[x].w < A[y].w ? -1 : 1;
  return x < y ? -1 : (x > y);
}

/* sort of the final states by (p desc, w asc, index) */
static void sortord(fknap_workspace *ws)
{
  /* bottom-up merge sort on ord with a scratch half in remap */
  size_t n = ws->na, width, i;
  uint32_t *a, *b, *t;
  ws->ord = grow(ws, ws->ord, &ws->ordcap, n + 1, sizeof(uint32_t));
  ws->remap = grow(ws, ws->remap, &ws->remapcap, n + 1, sizeof(uint32_t));
  a = ws->ord; b = ws->remap;
  for (i = 0; i < n; i++) a[i] = (uint32_t) i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      size_t l = i, m = MIN(i + width, n), r = MIN(i + 2 * width, n), p = l, q = m, o = l;
      while (p < m && q < r) b[o++] = cmp_ord_ws(ws->A, a[p], a[q]) <= 0 ? a[p++] : a[q++];
      while (p < m) b[o++] = a[p++];
      while (q < r) b[o++] = a[q++];
    }
    t = a; a = b; b = t;
  }
  if (a != ws->ord) memcpy(ws->ord, a, n * sizeof(uint32_t));
}

/* one DP run; writes up to `want` non-forbidden patterns (rows of out_x, values
   out_z); returns their number */
static int32_t dprun(fknap_workspace *ws, boolean all, int32_t want, btype *out_x, stype *out_z)
{
  int32_t j, got = 0;
  size_t s;
  buildtypes(ws, all);
  ws->heap = grow(ws, ws->heap, &ws->heapcap, (size_t) ws->K + 1, sizeof(stype));
  ws->A = grow(ws, ws->A, &ws->acap, 16, sizeof(fstate));
  ws->nnodes = 0; ws->gcnext = (size_t) 1 << 20;
  newnode(ws, -1, 0);
  ws->A[0].w = 0; ws->A[0].p = 0; ws->A[0].h = 0; ws->A[0].node = 0;
  ws->na = 1;
  for (j = 0; j < ws->nch; j++) {
    checklimits(ws);
    merge(ws, j);
    gcnodes(ws);
  }
  ws->st.chunks = ws->nch;
  sortord(ws);
  for (s = 0; s < ws->na && got < want; s++) {
    const fstate *x = &ws->A[ws->ord[s]];
    btype *row = out_x + (size_t) got * (size_t) ws->P->n;
    vec(ws, x->node, row);
    if (ws->P->nforbid > 0 && isforbidden(ws, row, x->h)) { ws->st.forbidden_hit++; continue; }
    out_z[got++] = x->p;
  }
  return got;
}

/* ---------------------------------------------------------------- B&B fallback */

typedef struct { fknap_workspace *ws; stype best; uint64_t nodes; boolean found; } bbinfo;

static stype dantzig(const fknap_workspace *ws, int32_t d, stype cap)
{
  stype b = 0;
  int32_t i;
  for (i = d; i < ws->nt; i++) {
    const ftype *t = &ws->ty[i];
    if (t->p <= 0) break;                         /* sorted: no positive ratio left */
    if (t->w == 0) { b += t->p * t->m; continue; }
    if (t->m * t->w <= cap) { b += t->p * t->m; cap -= t->m * t->w; }
    else { b += (stype) (((prod) cap * t->p) / t->w); break; }
  }
  return b;
}

static void bbrec(bbinfo *bi, int32_t d, stype W, stype Pv)
{
  fknap_workspace *ws = bi->ws;
  stype t, tmax;
  bi->nodes++;
  if ((bi->nodes & 1023) == 0) { ws->statecount = bi->nodes; checklimits(ws); }
  if (d == ws->nt) {
    if (!bi->found || Pv > bi->best) {
      uint64_t h = 0;
      int32_t i;
      memset(ws->v1, 0, (size_t) ws->P->n * sizeof(btype));
      for (i = 0; i < ws->nt; i++) { ws->v1[ws->ty[i].id] = (btype) ws->bx[i]; h += (uint64_t) ws->bx[i] * ws->rnd[ws->ty[i].id]; }
      if (ws->P->nforbid > 0 && isforbidden(ws, ws->v1, h)) { ws->st.forbidden_hit++; return; }
      bi->best = Pv; bi->found = TRUE;
      memcpy(ws->bbest, ws->bx, (size_t) ws->nt * sizeof(stype));
    }
    return;
  }
  if (bi->found && Pv + dantzig(ws, d, ws->c - W) <= bi->best) return;
  tmax = ws->ty[d].m;
  if (ws->ty[d].w > 0 && tmax > (ws->c - W) / ws->ty[d].w) tmax = (ws->c - W) / ws->ty[d].w;
  for (t = tmax; t >= 0; t--) {
    ws->bx[d] = t;
    bbrec(bi, d + 1, W + t * ws->ty[d].w, Pv + t * ws->ty[d].p);
  }
  ws->bx[d] = 0;
}

/* ---------------------------------------------------------------- entry points */

static ks_status prepare(const fknap_problem *P, fknap_workspace *ws, const ks_limits *lim, fknap_result *res)
{
  int32_t j;
  prod sp = 0;
  if (!res) return KS_BADINPUT;
  memset(res, 0, sizeof(*res));
  if (!P || !ws || P->n < 0 || P->n > ws->n_max || P->c < 0 || (P->n > 0 && !P->items) ||
      P->nforbid < 0 || (P->nforbid > 0 && !P->forbid)) return KS_BADINPUT;
  for (j = 0; j < P->n; j++) {
    const fknap_item *it = &P->items[j];
    stype m = it->m;
    if (it->w < 0) return KS_BADINPUT;
    if (m <= 0 || (stype) it->w > (stype) P->c) continue;
    if (it->w > 0 && m > (stype) P->c / (stype) it->w) m = (stype) P->c / (stype) it->w;
    sp += (prod) (it->p < 0 ? -it->p : it->p) * m;
  }
  if (sp > ((prod) 1 << 62)) return KS_OVERFLOW;
  memset(&ws->st, 0, sizeof(ws->st));
  ws->P = P;
  ws->c = (stype) P->c;
  ws->statecount = 0;
  ws->max_nodes = lim ? lim->max_nodes : 0;
  ws->deadline = (lim && lim->max_seconds > 0) ? now() + lim->max_seconds : 0;
  for (j = 0; j < P->n; j++) P->items[j].x = 0;
  return KS_OK;
}

static ks_status finish(fknap_workspace *ws, fknap_result *res, ks_status st)
{
  res->status = st;
  res->stats = ws->st;
  res->nodes = ws->statecount;
  return st;
}

ks_status KS_SYM(fknap_bb)(const fknap_problem *P, fknap_workspace *ws, const ks_limits *lim, fknap_result *res)
{
  volatile int jst;
  bbinfo bi;
  int32_t i;
  ks_status st = prepare(P, ws, lim, res);
  if (st != KS_OK) { if (res) res->status = st; return st; }
  ws->st.bb = 1;
  jst = setjmp(ws->jb);
  if (jst != 0) {
    for (i = 0; i < P->n; i++) P->items[i].x = 0;
    res->xvalid = FALSE;
    return finish(ws, res, (ks_status) jst);
  }
  if (P->nforbid > 0) buildforbid(ws);
  buildtypes(ws, TRUE);
  bi.ws = ws; bi.best = 0; bi.nodes = 0; bi.found = FALSE;
  for (i = 0; i < ws->nt; i++) ws->bx[i] = 0;
  bbrec(&bi, 0, 0, 0);
  ws->statecount = bi.nodes;
  if (bi.found) {
    for (i = 0; i < ws->nt; i++) P->items[ws->ty[i].id].x = (btype) ws->bbest[i];
    res->z = bi.best; res->xvalid = TRUE;
  }
  return finish(ws, res, KS_OK);
}

ks_status KS_SYM(fknap_solve)(const fknap_problem *P, fknap_workspace *ws,
                              int32_t kbest, btype *kb_x, stype *kb_z, int32_t *nbest,
                              const ks_limits *lim, fknap_result *res)
{
  volatile int jst;
  int32_t want, got, i, r;
  btype *ox;
  stype *oz;
  ks_status st;
  if (nbest) *nbest = 0;
  if (kbest < 0 || (kbest > 0 && (!kb_x || !kb_z || !nbest))) { if (res) { memset(res, 0, sizeof(*res)); res->status = KS_BADINPUT; } return KS_BADINPUT; }
  if (P && P->nforbid > FKNAP_BB_THRESHOLD && kbest <= 1) {
    st = KS_SYM(fknap_bb)(P, ws, lim, res);
    if (st == KS_OK && kbest == 1 && res->xvalid) {
      for (i = 0; i < P->n; i++) kb_x[i] = P->items[i].x;
      kb_z[0] = res->z; *nbest = 1;
    }
    return st;
  }
  st = prepare(P, ws, lim, res);
  if (st != KS_OK) { if (res) res->status = st; return st; }
  want = MAX(kbest, 1);
  ws->K = P->nforbid + want;
  ws->st.K = ws->K;
  jst = setjmp(ws->jb);
  if (jst != 0) {
    for (i = 0; i < P->n; i++) P->items[i].x = 0;
    res->xvalid = FALSE;
    return finish(ws, res, (ks_status) jst);
  }
  if (P->nforbid > 0) buildforbid(ws);
  /* output rows: kb_x when given, else the scratch v2 (want = 1) */
  ox = kbest > 0 ? kb_x : ws->v2;
  oz = kbest > 0 ? kb_z : &res->z;
  got = dprun(ws, FALSE, want, ox, oz);
  if (P->nforbid > 0) {
    /* p <= 0 items can matter only if a feasible forbidden pattern without them
       beats the restricted answer (or too few patterns were found) */
    boolean anynp = FALSE, rerun = got < want;
    for (i = 0; i < P->n; i++)
      if (P->items[i].p <= 0 && P->items[i].m > 0 && (stype) P->items[i].w <= ws->c) anynp = TRUE;
    for (r = 0; anynp && !rerun && r < P->nforbid; r++) {
      const btype *f = P->forbid + (size_t) r * (size_t) P->n;
      prod fw = 0, fp = 0;
      boolean ok = TRUE;
      for (i = 0; i < P->n && ok; i++) {
        if (f[i] == 0) continue;
        if (f[i] < 0 || f[i] > P->items[i].m || P->items[i].p <= 0) ok = FALSE;
        fw += (prod) f[i] * P->items[i].w; fp += (prod) f[i] * P->items[i].p;
      }
      if (ok && fw <= ws->c && fp > (prod) oz[got - 1]) rerun = TRUE;
    }
    if (anynp && rerun) {
      ws->st.reran = 1;
      ws->st.forbidden_hit = 0;
      got = dprun(ws, TRUE, want, ox, oz);
    }
  }
  if (got > 0) {
    for (i = 0; i < P->n; i++) P->items[i].x = ox[i];
    res->z = oz[0]; res->xvalid = TRUE;
  }
  if (kbest > 0) *nbest = got;
  return finish(ws, res, KS_OK);
}
