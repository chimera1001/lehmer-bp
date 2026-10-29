/* graphknap.c — reduced-cost arc fixing on the layered knapsack graph (see graphknap.h).
 * LBP, 2026-10-10. New code;.
 *
 * Mask. Layer i has m_i + 1 rows (k = 0..m_i, m_i clamped to floor(c / w_i)); row k is a
 * bitset over u = 0..c (W = ceil((c + 1) / 64) words) whose bit u says that the arc
 * (i, u) -> (i + 1, u + k w_i) is in the current graph. A fresh graph sets the bits
 * u <= c - k w_i.
 *
 * Value mode. Forward F_0 = (0 at u = 0, NEG elsewhere), F_{i+1}(u + k w) = max over the
 * arcs (i, u, k) with F_i(u) > NEG of F_i(u) + k p_i (all layers kept: (n + 1)(c + 1)
 * values). Backward rows B_n = 0, B_i(u) = max over the arcs (i, u, k) of k p_i + B_{i+1}
 * (u + k w), and the arcs of layer i are tested when B_{i+1} is known:
 * keep iff F_i(u) > NEG, B_{i+1}(u + k w) > NEG and F_i(u) + k p_i + B_{i+1}(u + k w) >= thr.
 * F and B are maxima over the current (input) graph; the test keeps exactly the arcs of
 * the passing paths (a passing path's prefix and suffix values are bounded by F and B).
 *
 * Load mode. Forward reachability R_0 = {0}, R_{i+1} = OR_k ((R_i AND row_k) << k w);
 * backward Q_n = {u >= thr}, Q_i = OR_k (row_k AND (Q_{i+1} >> k w)); the new row is
 * row_k AND R_i AND (Q_{i+1} >> k w). Word-parallel shifts.
 *
 * Compression: one pass over the layers with, per load u, the latest compressed vertex
 * last[u] and whether the skip chain since it is intact (see graphknap.h).
 */
#define _POSIX_C_SOURCE 200809L
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "graphknap.h"

#define NEG (-(KS_STYPE_MAX / 4))

struct graphknap_workspace {
  int32_t n, valid;
  int64_t c, W;                       /* capacity, words per row                 */
  int64_t *w, *m;                     /* the graph's types (m clamped)           */
  size_t *off;                        /* word offset of layer i's row 0          */
  uint64_t *mask; size_t mask_cap;    /* words                                   */
  stype *F; size_t f_cap;             /* value mode: (n + 1)(c + 1)              */
  uint64_t *R; size_t r_cap;          /* load mode: (n + 1) W                    */
  stype *B0, *B1; size_t b_cap;       /* backward rows (c + 1)                   */
  uint64_t *Q0, *Q1, *T; size_t q_cap;/* backward rows / scratch (W)             */
  int32_t *cur, *nxt, *last; uint8_t *intact; size_t v_cap;   /* compression rows (c + 1) */
  graphknap_arc *arcs; size_t a_cap;
  size_t mem;
};

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

graphknap_workspace *KS_SYM(graphknap_workspace_alloc)(void) { return calloc(1, sizeof(graphknap_workspace)); }

void KS_SYM(graphknap_workspace_free)(graphknap_workspace *ws) {
  if (!ws) return;
  free(ws->w); free(ws->m); free(ws->off); free(ws->mask); free(ws->F); free(ws->R); free(ws->B0); free(ws->B1);
  free(ws->Q0); free(ws->Q1); free(ws->T); free(ws->cur); free(ws->nxt); free(ws->last); free(ws->intact); free(ws->arcs);
  free(ws);
}

/* grow *p to at least `need` elements of `sz` bytes (contents not kept); 0 on failure */
static int ensure(void **p, size_t *cap, size_t need, size_t sz) {
  if (need <= *cap && *p) return 1;
  free(*p);
  *p = malloc((need ? need : 1) * sz);
  *cap = *p ? need : 0;
  return *p != NULL;
}

static inline int getbit(const uint64_t *row, int64_t u) { return (int) ((row[u >> 6] >> (u & 63)) & 1u); }

/* dst = src << s (bits move to higher u), W words, bits above c cleared by the caller's mask */
static void shl(uint64_t *dst, const uint64_t *src, int64_t W, int64_t s) {
  const int64_t q = s >> 6, r = s & 63;
  for (int64_t j = W - 1; j >= 0; --j) {
    uint64_t v = 0;
    if (j - q >= 0) {
      v = src[j - q] << r;
      if (r && j - q - 1 >= 0) v |= src[j - q - 1] >> (64 - r);
    }
    dst[j] = v;
  }
}
/* dst = src >> s (bits move to lower u) */
static void shr(uint64_t *dst, const uint64_t *src, int64_t W, int64_t s) {
  const int64_t q = s >> 6, r = s & 63;
  for (int64_t j = 0; j < W; ++j) {
    uint64_t v = 0;
    if (j + q < W) {
      v = src[j + q] >> r;
      if (r && j + q + 1 < W) v |= src[j + q + 1] << (64 - r);
    }
    dst[j] = v;
  }
}

static int64_t popcount_row(const uint64_t *row, int64_t W) {
  int64_t s = 0;
  for (int64_t j = 0; j < W; ++j) s += __builtin_popcountll(row[j]);
  return s;
}

/* bits 0..lim set (lim < 0: none) */
static void fill_prefix(uint64_t *row, int64_t W, int64_t lim) {
  for (int64_t j = 0; j < W; ++j) {
    const int64_t lo = j * 64;
    if (lim < lo) row[j] = 0;
    else if (lim >= lo + 63) row[j] = ~(uint64_t) 0;
    else row[j] = (~(uint64_t) 0) >> (63 - (lim - lo));
  }
}

int KS_SYM(graphknap_kept)(const graphknap_workspace *ws, int32_t i, int64_t u, int64_t k) {
  if (!ws || !ws->valid || i < 0 || i >= ws->n || u < 0 || u > ws->c || k < 0 || k > ws->m[i]) return 0;
  return getbit(ws->mask + ws->off[i] + (size_t) k * (size_t) ws->W, u);
}

static void push_arc(graphknap_workspace *ws, graphknap_result *res, int32_t t, int32_t h, int32_t type, btype k, size_t memcap, int *fail) {
  if ((size_t) res->carcs >= ws->a_cap) {
    size_t nc = ws->a_cap ? 2 * ws->a_cap : 1024;
    if (ws->mem + (nc - ws->a_cap) * sizeof(graphknap_arc) > memcap) { *fail = 1; return; }
    graphknap_arc *na = realloc(ws->arcs, nc * sizeof(graphknap_arc));
    if (!na) { *fail = 2; return; }
    ws->mem += (nc - ws->a_cap) * sizeof(graphknap_arc);
    ws->arcs = na;
    ws->a_cap = nc;
  }
  graphknap_arc *a = &ws->arcs[res->carcs++];
  a->tail = t; a->head = h; a->type = type; a->k = k;
}

ks_status KS_SYM(graphknap_solve)(const graphknap_problem *P, graphknap_workspace *ws, const ks_limits *lim, graphknap_result *res) {
  memset(res, 0, sizeof(*res));
  res->best = -1;
  const double t0 = now();
  const double deadline = lim && lim->max_seconds > 0 ? t0 + lim->max_seconds : 0;
  if (!P || !ws || P->n < 0 || P->c < 0 || (P->n > 0 && !P->items)) return res->status = KS_BADINPUT;
  const int32_t n = P->n;
  const int64_t c = P->c, W = (c + 64) / 64;
  const size_t memcap = P->mem_bytes > 0 ? (size_t) P->mem_bytes : ((size_t) 8 << 30);
  const int value = P->mode == GRAPHKNAP_VALUE;
  if (!value && P->mode != GRAPHKNAP_LOAD) return res->status = KS_BADINPUT;
  /* types (m clamped to floor(c / w)), overflow of the path values */
  stype psum = 0;
  for (int32_t i = 0; i < n; ++i) {
    const graphknap_item *it = &P->items[i];
    if (it->w <= 0 || it->m < 0 || (value && it->p < 0)) return res->status = KS_BADINPUT;
    if (value) {
      const int64_t mm = it->m < c / it->w ? (int64_t) it->m : c / it->w;
      if (it->p > 0 && (stype) mm > (KS_STYPE_MAX / 8 - psum) / it->p) return res->status = KS_OVERFLOW;
      psum += (stype) mm * it->p;
    }
  }
  if (P->reuse) {
    int ok = ws->valid && ws->n == n && ws->c == c;
    for (int32_t i = 0; ok && i < n; ++i) {
      const int64_t mm = P->items[i].m < c / P->items[i].w ? (int64_t) P->items[i].m : c / P->items[i].w;
      ok = ws->w[i] == P->items[i].w && ws->m[i] == mm;
    }
    if (!ok) return res->status = KS_BADINPUT;
  }
  /* memory estimate */
  size_t words = 0;
  for (int32_t i = 0; i < n; ++i) {
    const int64_t mm = P->items[i].m < c / P->items[i].w ? (int64_t) P->items[i].m : c / P->items[i].w;
    words += (size_t) (mm + 1) * (size_t) W;
  }
  const size_t cells = (size_t) (n + 1) * (size_t) (c + 1);
  size_t est = words * 8 + (size_t) n * 24 + (size_t) (c + 1) * (2 * sizeof(stype) + 3 * sizeof(int32_t) + 1) + 3 * (size_t) W * 8;
  est += value ? cells * sizeof(stype) : (size_t) (n + 1) * (size_t) W * 8;
  if (est > memcap) { res->capped = 1; ws->valid = 0; return res->status = KS_LIMIT; }
  /* allocation */
  int ok = 1;
  if (!P->reuse) {
    ws->valid = 0;
    free(ws->w); free(ws->m); free(ws->off);
    ws->w = malloc(((size_t) n + 1) * sizeof(int64_t));
    ws->m = malloc(((size_t) n + 1) * sizeof(int64_t));
    ws->off = malloc(((size_t) n + 1) * sizeof(size_t));
    ok = ws->w && ws->m && ws->off;
    if (ok && !ensure((void **) &ws->mask, &ws->mask_cap, words, 8)) ok = 0;
  }
  if (ok && value && !ensure((void **) &ws->F, &ws->f_cap, cells, sizeof(stype))) ok = 0;
  if (ok && !value && !ensure((void **) &ws->R, &ws->r_cap, (size_t) (n + 1) * (size_t) W, 8)) ok = 0;
  if (ok && !ensure((void **) &ws->B0, &ws->b_cap, (size_t) c + 1, sizeof(stype))) ok = 0;
  if (ok) { size_t bc = 0; free(ws->B1); ws->B1 = NULL; ok = ensure((void **) &ws->B1, &bc, (size_t) c + 1, sizeof(stype)); }
  if (ok && !ensure((void **) &ws->Q0, &ws->q_cap, (size_t) W, 8)) ok = 0;
  if (ok) { size_t qc = 0; free(ws->Q1); ws->Q1 = NULL; ok = ensure((void **) &ws->Q1, &qc, (size_t) W, 8); }
  if (ok) { size_t qc = 0; free(ws->T); ws->T = NULL; ok = ensure((void **) &ws->T, &qc, (size_t) W, 8); }
  if (!ok) { ws->valid = 0; return res->status = KS_NOMEM; }
  ws->mem = est;
  if (!P->reuse) {
    size_t o = 0;
    for (int32_t i = 0; i < n; ++i) {
      const int64_t wi = P->items[i].w, mm = P->items[i].m < c / wi ? (int64_t) P->items[i].m : c / wi;
      ws->w[i] = wi; ws->m[i] = mm; ws->off[i] = o;
      for (int64_t k = 0; k <= mm; ++k) fill_prefix(ws->mask + o + (size_t) k * (size_t) W, W, c - k * wi);
      o += (size_t) (mm + 1) * (size_t) W;
    }
    ws->n = n; ws->c = c; ws->W = W;
    ws->valid = 1;
  }
  uint64_t *mask = ws->mask;
  res->arcs_full = 0;
  for (int32_t i = 0; i < n; ++i)
    for (int64_t k = 0; k <= ws->m[i]; ++k) res->arcs_full += c - k * ws->w[i] + 1;
  /* ---------------------------------------------------------------- filter */
  if (value) {
    stype *F = ws->F;
    const size_t S = (size_t) c + 1;
    for (int64_t u = 0; u <= c; ++u) F[u] = NEG;
    F[0] = 0;
    for (int32_t i = 0; i < n; ++i) {
      if (deadline && now() > deadline) { res->limit = 1; ws->valid = 0; return res->status = KS_LIMIT; }
      const stype *Fi = F + (size_t) i * S;
      stype *Fn = F + (size_t) (i + 1) * S;
      for (int64_t u = 0; u <= c; ++u) Fn[u] = NEG;
      const int64_t wi = ws->w[i];
      const stype pi = P->items[i].p;
      for (int64_t k = 0; k <= ws->m[i]; ++k) {
        const uint64_t *row = mask + ws->off[i] + (size_t) k * (size_t) W;
        const int64_t sh = k * wi;
        const stype add = (stype) k * pi;
        for (int64_t j = 0; j < W; ++j) {
          uint64_t b = row[j];
          while (b) {
            const int64_t u = j * 64 + __builtin_ctzll(b);
            b &= b - 1;
            if (Fi[u] > NEG && Fi[u] + add > Fn[u + sh]) Fn[u + sh] = Fi[u] + add;
          }
        }
      }
    }
    stype *Bn = ws->B0, *Bi = ws->B1;
    for (int64_t u = 0; u <= c; ++u) Bn[u] = 0;
    for (int64_t u = 0; u <= c; ++u) if (F[(size_t) n * S + (size_t) u] > res->best) res->best = F[(size_t) n * S + (size_t) u];
    for (int32_t i = n - 1; i >= 0; --i) {
      if (deadline && now() > deadline) { res->limit = 1; ws->valid = 0; return res->status = KS_LIMIT; }
      const stype *Fi = F + (size_t) i * S;
      for (int64_t u = 0; u <= c; ++u) Bi[u] = NEG;
      const int64_t wi = ws->w[i];
      const stype pi = P->items[i].p;
      for (int64_t k = 0; k <= ws->m[i]; ++k) {
        uint64_t *row = mask + ws->off[i] + (size_t) k * (size_t) W;
        const int64_t sh = k * wi;
        const stype add = (stype) k * pi;
        for (int64_t j = 0; j < W; ++j) {
          uint64_t b = row[j], keep = row[j];
          while (b) {
            const int t = __builtin_ctzll(b);
            const int64_t u = j * 64 + t;
            b &= b - 1;
            const stype bv = Bn[u + sh];
            if (bv <= NEG) { keep &= ~((uint64_t) 1 << t); continue; }
            const stype v = add + bv;
            if (v > Bi[u]) Bi[u] = v;
            if (Fi[u] <= NEG || Fi[u] + v < P->thr) keep &= ~((uint64_t) 1 << t);
          }
          row[j] = keep;
        }
      }
      stype *sw = Bn; Bn = Bi; Bi = sw;
    }
  } else {
    uint64_t *R = ws->R, *T = ws->T;
    memset(R, 0, (size_t) W * 8);
    R[0] = 1;
    for (int32_t i = 0; i < n; ++i) {
      if (deadline && now() > deadline) { res->limit = 1; ws->valid = 0; return res->status = KS_LIMIT; }
      const uint64_t *Ri = R + (size_t) i * (size_t) W;
      uint64_t *Rn = R + (size_t) (i + 1) * (size_t) W;
      memset(Rn, 0, (size_t) W * 8);
      for (int64_t k = 0; k <= ws->m[i]; ++k) {
        const uint64_t *row = mask + ws->off[i] + (size_t) k * (size_t) W;
        for (int64_t j = 0; j < W; ++j) T[j] = Ri[j] & row[j];
        shl(ws->Q0, T, W, k * ws->w[i]);
        for (int64_t j = 0; j < W; ++j) Rn[j] |= ws->Q0[j];
      }
    }
    for (int64_t u = c; u >= 0; --u)
      if (getbit(R + (size_t) n * (size_t) W, u)) { res->best = u; break; }
    uint64_t *Qn = ws->Q0, *Qi = ws->Q1;
    fill_prefix(Qn, W, c);
    if (P->thr > 0) {   /* clear u < thr */
      for (int64_t j = 0; j < W; ++j) {
        const int64_t lo = j * 64;
        if (P->thr > lo + 63) Qn[j] = 0;
        else if (P->thr > lo) Qn[j] &= (~(uint64_t) 0) << (P->thr - lo);
      }
    }
    for (int32_t i = n - 1; i >= 0; --i) {
      if (deadline && now() > deadline) { res->limit = 1; ws->valid = 0; return res->status = KS_LIMIT; }
      const uint64_t *Ri = R + (size_t) i * (size_t) W;
      memset(Qi, 0, (size_t) W * 8);
      for (int64_t k = 0; k <= ws->m[i]; ++k) {
        uint64_t *row = mask + ws->off[i] + (size_t) k * (size_t) W;
        shr(T, Qn, W, k * ws->w[i]);
        for (int64_t j = 0; j < W; ++j) {
          const uint64_t a = row[j] & T[j];
          Qi[j] |= a;
          row[j] = a & Ri[j];
        }
      }
      uint64_t *sw = Qn; Qn = Qi; Qi = sw;
    }
  }
  for (int32_t i = 0; i < n; ++i)
    for (int64_t k = 0; k <= ws->m[i]; ++k) {
      const int64_t pc = popcount_row(mask + ws->off[i] + (size_t) k * (size_t) W, W);
      if (k == 0) res->skip_arcs += pc; else res->item_arcs += pc;
    }
  /* ---------------------------------------------------------------- compression */
  if (P->compress) {
    if (ws->v_cap < (size_t) c + 1) {
      free(ws->cur); free(ws->nxt); free(ws->last); free(ws->intact);
      ws->cur = malloc(((size_t) c + 1) * sizeof(int32_t));
      ws->nxt = malloc(((size_t) c + 1) * sizeof(int32_t));
      ws->last = malloc(((size_t) c + 1) * sizeof(int32_t));
      ws->intact = malloc((size_t) c + 1);
      ws->v_cap = ws->cur && ws->nxt && ws->last && ws->intact ? (size_t) c + 1 : 0;
      if (!ws->v_cap) { ws->valid = 0; return res->status = KS_NOMEM; }
    }
    int32_t *cur = ws->cur, *nxt = ws->nxt, *last = ws->last;
    uint8_t *intact = ws->intact;
    int fail = 0;
    int64_t nv = 0;
    const int32_t source = (int32_t) nv++;
    for (int64_t u = 0; u <= c; ++u) { cur[u] = -1; last[u] = -1; intact[u] = 0; }
    cur[0] = source;
    last[0] = source;
    intact[0] = 1;
    for (int32_t i = 0; i <= n && !fail; ++i) {
      if (deadline && now() > deadline) { res->limit = 1; ws->valid = 0; return res->status = KS_LIMIT; }
      /* the compressed vertices of layer i: heads of layer i - 1 (cur) and tails of kept item arcs */
      if (i < n)
        for (int64_t k = 1; k <= ws->m[i]; ++k) {
          const uint64_t *row = mask + ws->off[i] + (size_t) k * (size_t) W;
          for (int64_t j = 0; j < W; ++j) {
            uint64_t b = row[j];
            while (b) {
              const int64_t u = j * 64 + __builtin_ctzll(b);
              b &= b - 1;
              if (cur[u] < 0) {
                if (nv >= INT32_MAX - 1) { fail = 1; break; }
                cur[u] = (int32_t) nv++;
              }
            }
          }
        }
      for (int64_t u = 0; u <= c && !fail; ++u) {
        if (cur[u] < 0 || cur[u] == last[u]) continue;
        if (last[u] >= 0 && intact[u]) push_arc(ws, res, last[u], cur[u], -1, 0, memcap, &fail);
        last[u] = cur[u];
        intact[u] = 1;
      }
      if (i == n || fail) break;
      for (int64_t u = 0; u <= c; ++u) nxt[u] = -1;
      for (int64_t k = 1; k <= ws->m[i] && !fail; ++k) {
        const uint64_t *row = mask + ws->off[i] + (size_t) k * (size_t) W;
        const int64_t sh = k * ws->w[i];
        for (int64_t j = 0; j < W && !fail; ++j) {
          uint64_t b = row[j];
          while (b && !fail) {
            const int64_t u = j * 64 + __builtin_ctzll(b);
            b &= b - 1;
            if (nxt[u + sh] < 0) {
              if (nv >= INT32_MAX - 1) { fail = 1; break; }
              nxt[u + sh] = (int32_t) nv++;
            }
            push_arc(ws, res, cur[u], nxt[u + sh], i, (btype) k, memcap, &fail);
          }
        }
      }
      const uint64_t *skip = mask + ws->off[i];
      for (int64_t u = 0; u <= c; ++u)
        if (!getbit(skip, u)) intact[u] = 0;
      int32_t *sw = cur; cur = nxt; nxt = sw;
    }
    if (!fail) {
      const int32_t term = (int32_t) nv++;
      for (int64_t u = 0; u <= c && !fail; ++u)
        if (last[u] >= 0 && intact[u]) push_arc(ws, res, last[u], term, -1, 0, memcap, &fail);
    }
    if (fail) {
      res->carcs = 0;
      if (fail == 1) { res->capped = 1; ws->valid = 0; return res->status = KS_LIMIT; }
      ws->valid = 0;
      return res->status = KS_NOMEM;
    }
    res->vertices = nv;
    res->arc = ws->arcs;
  }
  res->mem = ws->mem;
  return res->status = KS_OK;
}
