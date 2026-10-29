
/* ======================================================================
      	     combo.c,    S.Martello, D.Pisinger, P.Toth     feb 1997
   ====================================================================== */

/* Revised version dec 2002, updated rudidiv() */

/* This is the COMBO algorithm described in 
 *
 *   S.Martello, D.Pisinger, P.Toth
 *   "Dynamic Programming and Strong Bounds for the 0-1 Knapsack Problem",
 *   submitted Management Science (1997)
 *
 * (c) copyright S.Martello, D.Pisinger, P.Toth.
 * The code may only be used for academic or non-commercial purposes.
 *
 * Further details on the project can also be found in
 *
 *   S.Martello, D.Pisinger, P.Toth
 *   "Dynamic programming and tight bounds for the 0-1 knapsack problem",
 *   Report 97/11, DIKU, University of Copenhagen
 *   Universitetsparken 1
 *   DK-2100 Copenhagen
 *
 * The code has been tested on a hp9000/735, and conforms with the
 * ANSI-C standard apart from some of the timing routines (which may
 * be removed).
 *  
 * Errors and questions are refered to:
 *   David Pisinger, associate professor
 *   DIKU, University of Copenhagen,
 *   Universitetsparken 1,
 *   DK-2100 Copenhagen.
 *   e-mail: pisinger@diku.dk
 *   fax: +45 35 32 14 01
 */

/* ======================================================================
   Changelog of this copy (lehmer-bp, 2026): every modification of the original
   combo.c (feb 1997, revised dec 2002):
    1. Types from kstypes.h; internally profits and weights are stype (int64)
       in both configurations, so surrogate weights w+s and capacities
       c+s*card cannot overflow int32 in KS_SMALL.
    2. DET() and every other product use exact __int128 arithmetic instead of
       double ("prod"): the original loses precision when |a1*b2| > 2^53
       (large-coefficient instances), which can mis-order items and mis-prune
       states. findbreak's Dantzig bound and surbin's bounds are exact integer
       floors; surbin's gradient test is the exact sign of
       (card-d)*(w_b+s) - r (the profit factor cancels).
    3. All global and static mutable state removed: debug counters moved to
       combo_stats; sursort's "static item nn" is a field of allinfo; timing
       via clock_gettime only for the limits.
    4. Memory: palloc/pfree replaced by per-recursion-level buffers in the
       workspace (states, interval stack, full-solution copy, surrogate copy),
       grown on demand. MAXSTATES (fixed 1.5e6, "multiply, no space" -> exit)
       is gone: the state array doubles when needed. The interval stack has
       n+4 entries (was SORTSTACK = 200, "interval stack full" -> exit).
    5. error()/exit() replaced: allocation failure -> longjmp -> KS_NOMEM;
       internal invariant violations -> abort() (they indicate a bug).
    6. Entry guards for the recursive calls (sub-problems where every item
       fits read past the item array in findbreak in the original), and
       pre-processing in combo_solve: items with w > c or p <= 0 get x = 0,
       zero-weight items with p > 0 get x = 1, n = 0/1 and "all items fit"
       are solved directly, overflow checks (KS_OVERFLOW).
    7. a.ub = min(Dantzig bound, user ub) instead of the user ub alone.
    8. Limits (ks_limits): node and wall-clock checks in the main loop.
   10. K-best memory budget per workspace
       (default 2 GB, combo_workspace_set_membudget): before a K-best
       multiplication that would exceed it, the search stops with KS_LIMIT,
       nbest = 0 and the best solution found so far in x/z.
   11. the same budget bounds the state arrays in
       plain mode (kbest <= 1): when growing them would exceed it, the search
       is abandoned with KS_LIMIT, xvalid = FALSE, z = 0 and stats.memstop = 1
       (no solution is returned; the driver falls back to the O(n c) integer DP).
    9. K-best mode (kbest >= 2): K-dominance in multiply (a state is dropped
       only if K kept states have weight <= and profit >=), pruning against
       the K-th best known value, exact solution histories by parent pointers
       with garbage collection. Surrogate relaxation, the DP heuristic and
       rudidiv are disabled in this mode. See "K-best" below and docs/kernels/combo.md.
   12. optional incumbent
       callback per workspace (combo_workspace_set_incumbent_cb): at the top
       recursion level of a plain-mode call, every improving incumbent
       (improvesol, and the full solutions saved by solvesur) is reported as
       the list of chosen item indices of the caller's problem (pre-processed
       zero-weight items included) with its value. A partial-vector incumbent
       is reported only when the last MAXV changes explain it completely (the
       case definesolution resolves without a recursive call); the others are
       counted in stats.harvest_skipped. The search itself is unchanged.
   ====================================================================== */

/* ======================================================================
                                  definitions
   ====================================================================== */

#define MINRUDI      1000    /* parameter M1 from paper: 1000 normally */
#define MINSET       2000    /* parameter M2 from paper: 2000 normally */
#define MINHEUR     10000    /* parameter M3 from paper: 10000 normally */

#undef HASCHANCE             /* should strong upper bounds be used? */

#define _POSIX_C_SOURCE 200809L
#include <stdlib.h>
#include <string.h>
#include <setjmp.h>
#include <time.h>

#include "combo.h"

/* ======================================================================
				   macros
   ====================================================================== */

#define SYNC            5      /* when to switch to linear scan in bins */
#define MAXV           64      /* number of bits in a partial vector */
#define INITSTATES  16384      /* initial state-array size per level */
#define MAXLEVELS      64      /* recursion levels (fixed: allinfo keeps pointers) */

#define LEFT  1                /* expansion of core in given direction */
#define RIGHT 2

#define PARTITION 1            /* should sort routine partition or sort */
#define SORTALL   2

typedef __int128 prod;         /* exact product of state, item */
typedef uint64_t vtype;        /* binary (partial) solution vector */
typedef int      ntype;        /* number of states/items */

#define DET(a1, a2, b1, b2)    ((prod)(a1) * (prod)(b2) - (prod)(a2) * (prod)(b1))
#define SWAP(a, b)   { item q_; q_ = *(a); *(a) = *(b); *(b) = q_; }
#define DIFF(a,b)              ((ntype) (((b)+1) - (a)))
#define MIN(a,b)               ((a) < (b) ? (a) : (b))
#define MAX(a,b)               ((a) > (b) ? (a) : (b))


/* ======================================================================
				 type declarations
   ====================================================================== */

/* item record (internal; id = index in the caller's item array) */
typedef struct {
  stype   p;              /* profit                  */
  stype   w;              /* weight                  */
  int32_t x;              /* solution variable       */
  int32_t id;
} item;

/* interval record */
typedef struct {
  item  *f;               /* first item in interval  */
  item  *l;               /* last item in interval   */
} interval;

/* state */
typedef struct {
  stype psum;             /* profit sum of state     */
  stype wsum;             /* weight sum of state     */
  vtype vect;             /* partial solution vector (K-best mode: history node) */
} state;

/* set of partial vectors */
typedef struct pset {
  ntype size;             /* set size                */
  state *fset;            /* first element in set    */
  state *lset;            /* last element in set     */
  state *set1;            /* first element in array  */
  state *setm;            /* last element in array   */

  vtype    vno;           /* current vector number   */
  item     *vitem[MAXV];  /* current last MAXV items */
  item     *ovitem[MAXV]; /* optimal set of items    */
  vtype    ovect;         /* optimal solution vector */
} partset;

/* per recursion level buffers (owned by the workspace) */
typedef struct {
  state    *states;  size_t scap;
  interval *intv;    size_t icap;
  item     *full;    size_t fcap;
  item     *sur;     size_t ucap;
} level;

/* K-best history node: item flipped relative to the break solution, parent */
typedef struct { int32_t id; uint32_t parent; } knode;

/* recorded K-best solution */
typedef struct { stype psum, wsum; uint32_t node; } kentry;

struct combo_workspace {
  int32_t   n_max;
  size_t    initstates;
  item     *items;            /* internal copy of the reduced problem */
  level    *lev;              /* MAXLEVELS recursion levels (never reallocated) */
  /* K-best */
  knode    *nodes; size_t nnodes, nodecap, gcnext;
  uint8_t  *mark;  uint32_t *remap; size_t markcap;
  kentry   *kb;    int32_t kcnt, kcap;
  stype    *topk;  int32_t topkcap;
  int8_t   *basex;
  /* per call */
  jmp_buf   jb;
  uint64_t  statecount;
  uint64_t  max_nodes;
  double    deadline;         /* 0 = none */
  boolean   limit_hit;
  size_t    membudget;        /* K-best state memory budget (bytes) */
  boolean   memstop;          /* K-best: budget reached */
  combo_stats st;
  /* incumbent callback */
  combo_incumbent_cb cb;
  void     *cbctx;
  int8_t   *hx;               /* scratch: chosen flag per item position */
  int32_t  *hids;             /* scratch: chosen ids (fixed items first) */
  int32_t   hfixed;           /* number of pre-processed fixed ids at the front of hids */
  stype     hz0;              /* value of the fixed items */
};

typedef struct { /* all info for solving separated problem */
  item     *fitem;        /* first item in problem */
  item     *litem;        /* last item in problem */
  item     *s;            /* core is [s,t] */
  item     *t;
  item     *b;            /* break item */
  item     *fpart;        /* first element in sorted core */
  item     *lpart;        /* last element in sorted core */
  stype    wfpart;        /* weight sum up to sorted core */
  item     *fsort;
  item     *lsort;
  stype    wfsort;
  stype    c;             /* capacity of problem */
  stype    z;             /* incumbent solution (K-best: pruning threshold) */
  stype    zwsum;         /* weight sum of incumbent solution */
  stype    lb;            /* lower bound */

  /* solutions may be represented in one of two ways: either a complete */
  /* array of items (fullsol = TRUE), or as last changes in dynamic     */
  /* programming enumeration (fullsol = FALSE) See description of partset */

  boolean  fullsol;       /* which representation of solution */
  item     *fsol;         /* first item in opt solution (fullsol=FALSE) */
  item     *lsol;         /* last item in opt solution (fullsol=FALSE) */
  item     *ffull;        /* start of item array (fullsol=TRUE) */
  item     *lfull;        /* end of item array (fullsol=TRUE) */
  partset  d;             /* set of states, including solution */

  stype    dantzig;       /* dantzig upper bound */
  stype    ub;            /* global upper bound */
  stype    psumb;         /* profit sum up to break item */
  stype    wsumb;         /* weight sum up to break item */

  stype    ps, ws, pt, wt;

  interval *intv1, *intv2;
  interval *intv1b, *intv2b;

  boolean relx;
  boolean master;
  int coresize;

  /* LBP */
  combo_workspace *wsp;   /* workspace */
  int      lev;           /* recursion level of this call */
  item     nn;            /* dummy item of sursort (was static) */
  boolean  kmode;         /* K-best mode (top level only) */
  int32_t  K;
  stype    klb;           /* K-best: report only solutions with value > klb */
} allinfo;


static stype combo_rec(combo_workspace *ws, int lev, item *f, item *l, stype c,
                       stype lb, stype ub, boolean def, boolean relx,
                       int32_t K, stype klb);

#define LV(a) (&(a)->wsp->lev[(a)->lev])   /* buffers of this call's level */


/* ======================================================================
			          errors and memory
   ====================================================================== */

static void bug(void) { abort(); }  /* internal invariant violated */

static void *grow(combo_workspace *ws, void *p, size_t *cap, size_t need, size_t sz)
{ /* ensure capacity >= need elements of size sz; longjmp on failure */
  size_t nc;
  void *q;
  if (*cap >= need) return p;
  nc = MAX(need, 2 * *cap);
  q = realloc(p, nc * sz);
  if (q == NULL) longjmp(ws->jb, KS_NOMEM);
  *cap = nc;
  return q;
}

static level *getlevel(combo_workspace *ws, int lev, ntype n)
{
  level *L;
  if (lev >= MAXLEVELS) longjmp(ws->jb, KS_NOMEM);
  L = &ws->lev[lev];
  L->intv  = grow(ws, L->intv,  &L->icap, (size_t) n + 4, sizeof(interval));
  L->full  = grow(ws, L->full,  &L->fcap, (size_t) n + 1, sizeof(item));
  L->sur   = grow(ws, L->sur,   &L->ucap, (size_t) n + 1, sizeof(item));
  L->states = grow(ws, L->states, &L->scap, ws->initstates, sizeof(state));
  if (lev > ws->st.levels) ws->st.levels = lev;
  return L;
}

static double now(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}


/* ======================================================================
				push/pop
   ====================================================================== */

static void push(allinfo *a, int side, item *f, item *l)
{
  interval *pos = NULL;
  switch (side) {
    case LEFT : pos = a->intv1; (a->intv1)++; break;
    case RIGHT: pos = a->intv2; (a->intv2)--; break;
  }
  if (a->intv1 == a->intv2) bug(); /* interval stack full */
  pos->f = f; pos->l = l;
}


static void pop(allinfo *a, int side, item **f, item **l)
{
  interval *pos;
  switch (side) {
    case LEFT : if (a->intv1 == a->intv1b) bug();
                (a->intv1)--; pos = a->intv1;
                *f = pos->f; *l = pos->l;
                break;
    case RIGHT: if (a->intv2 == a->intv2b) bug();
                (a->intv2)++; pos = a->intv2;
                *f = pos->f; *l = pos->l;
                break;
  }
}


/* ======================================================================
				improvesol
   ====================================================================== */

static void harvest_partial(allinfo *a, state *v);

static void improvesol(allinfo *a, state *v)
{
  if (v->wsum  > a->c) bug(); /* wrong improvesol */
  if (v->psum <= a->z) bug(); /* not improved solution */
  if (a->lev == 0 && !a->kmode && a->wsp->cb != NULL) harvest_partial(a, v);

  a->z     = v->psum;
  a->zwsum = v->wsum;
  a->fsol  = a->s;
  a->lsol  = a->t;
  a->d.ovect = v->vect;
  a->fullsol = FALSE;
  memcpy(a->d.ovitem, a->d.vitem, sizeof(item *) * MAXV);
}


/* ======================================================================
			harvesting
   ====================================================================== */

/* report the ids flagged in hx (positions relative to a->fitem) */
static void harvest_report(allinfo *a, stype psum)
{
  combo_workspace *ws = a->wsp;
  item *i;
  int32_t k = ws->hfixed;
  for (i = a->fitem; i <= a->litem; i++) if (ws->hx[i - a->fitem] && i->id >= 0) ws->hids[k++] = i->id;
  ws->cb(ws->cbctx, ws->hids, k, ws->hz0 + psum);
}

/* the incumbent of state v, as definesolution would rebuild it, without the
   recursive call: break solution plus the last MAXV changes */
static void harvest_partial(allinfo *a, state *v)
{
  combo_workspace *ws = a->wsp;
  item *i;
  stype psum = v->psum - a->psumb, wsum = v->wsum - a->wsumb;
  vtype j;
  for (i = a->fitem; i <= a->litem; i++) ws->hx[i - a->fitem] = (int8_t) (i < a->b);
  for (j = 0; j < MAXV; j++) {
    int8_t *x;
    i = a->d.vitem[j]; if (i == NULL) continue;
    if (!(v->vect & ((vtype) 1 << j))) continue;
    x = &ws->hx[i - a->fitem];
    if (*x) { psum += i->p; wsum += i->w; *x = 0; }
    else    { psum -= i->p; wsum -= i->w; *x = 1; }
  }
  if (psum != 0 || wsum != 0) { ws->st.harvest_skipped++; return; }
  ws->st.harvested++;
  harvest_report(a, v->psum);
}

/* a full solution (solvesur's copy f..l of fitem..litem, x set) */
static void harvest_full(allinfo *a, item *f, item *l, stype z)
{
  combo_workspace *ws = a->wsp;
  item *i;
  int32_t k = ws->hfixed;
  for (i = f; i <= l; i++) if (i->x && i->id >= 0) ws->hids[k++] = i->id;
  ws->st.harvested++;
  ws->cb(ws->cbctx, ws->hids, k, ws->hz0 + z);
}


/* ======================================================================
				definesolution
   ====================================================================== */

static void definesolution(allinfo *a)
{
  item *i, *h, *m;
  stype psum, wsum, ws;
  item *f, *l;
  vtype j, k;

  /* full solutions are easy to update */
  if (a->fullsol) {
    for (i = a->fitem, m = a->litem+1, h = a->ffull; i != m; i++,h++) *i = *h;
    return;
  }

  /* partial solutions are more difficult as we only have MAXV last changes */

  /* initialize break solution */
  for (i = a->fitem, m = a->b; i != m; i++) i->x = 1;
  for (i = a->b, m = a->litem+1; i != m; i++) i->x = 0;

  /* backtrack vector */
  psum = a->z - a->psumb;
  wsum = a->zwsum - a->wsumb;
  f    = a->fsol;
  l    = a->lsol;

  /* backtrack */
  for (j = 0; j < MAXV; j++) {
    i = a->d.ovitem[j]; if (i == NULL) continue;
    k = a->d.ovect & ((vtype) 1 << j);
    if (i->x == 1) {
      if (i > f) f = i;
      if (k) { psum += i->p; wsum += i->w; i->x = 0; }
    } else {
      if (i < l) l = i;
      if (k) { psum -= i->p; wsum -= i->w; i->x = 1; }
    }
  }
  if ((psum == 0) && (wsum == 0)) return;

  f++; l--; /* new core */
  psum = a->z; wsum = a->zwsum;
  if (f > l) bug(); /* wrong backtrack */
  for (i=a->fitem, m = f; i != m; i++) if (i->x) { psum-=i->p; wsum-=i->w; }
  for (i=l+1, m=a->litem+1; i != m; i++) if (i->x) { psum-=i->p; wsum-=i->w; }
  for (i = f, m = l+1, ws = 0; i != m; i++) ws += i->w;
  if (ws == wsum) {
    for (i = f, m = l+1; i != m; i++) i->x = 1;
  } else {
    combo_rec(a->wsp, a->lev+1, f, l, wsum, psum-1, psum, TRUE, TRUE, 1, 0);
  }
}


/* ======================================================================
			        rudidiv
   ====================================================================== */

static void rudidiv(allinfo *a)
{
  item *i, *m, *b;
  stype x, y, r;
  prod q;
  stype pb, wb;
  stype ws;

  b = a->b; pb = b->p; wb = b->w;
  q = DET(a->z+1-a->psumb, a->c-a->wsumb, pb, wb);
  x = a->fitem->w; ws = 0;
  for (i = a->fitem, m = a->litem+1; i != m; i++) {
    if ((i < b) && (DET(-i->p, -i->w, pb, wb) < q)) { ws += i->w; continue; }
    if ((i > b) && (DET(i->p, i->w, pb, wb) < q)) { continue; }
    y = x; x = i->w;
    while (y != 0) { r = x % y; x = y; y = r; }
    if (x == 1) return;
  }
  a->c = ws + x * ((a->c-ws) / x);
  a->wsp->st.rudidiv = 1;
}


/* ======================================================================
				partsort
   ====================================================================== */

static void partsort(allinfo *a, item *f, item *l, stype ws, stype c, int what)
{
  stype mp, mw;
  item *i, *j, *m = f;
  stype wi;
  ntype d;

  d = l - f + 1;
  if (d > 1) {
    m = f + d / 2;
    if (DET(f->p, f->w, m->p, m->w) < 0) SWAP(f, m);
    if (d > 2) {
      if (DET(m->p, m->w, l->p, l->w) < 0) {
        SWAP(m, l);
        if (DET(f->p, f->w, m->p, m->w) < 0) SWAP(f, m);
      }
    }
  }

  if (d > 3) {
    mp = m->p; mw = m->w; i = f; j = l; wi = ws;
    for (;;) {
      do { wi += i->w; i++; } while (DET(i->p, i->w, mp, mw) > 0);
      do {             j--; } while (DET(j->p, j->w, mp, mw) < 0);
      if (i > j) break;
      SWAP(i, j);
    }

    if (wi <= c) {
      if (what ==   SORTALL) partsort(a, f, i-1, ws, c, what);
      if (what == PARTITION) push(a, LEFT, f, i-1);
      partsort(a, i, l, wi, c, what);
    } else {
      if (what ==   SORTALL) partsort(a, i, l, wi, c, what);
      if (what == PARTITION) push(a, RIGHT, i,  l);
      partsort(a, f, i-1, ws, c, what);
    }
  }

  if ((d <= 3) || (what == SORTALL)) {
    a->fpart  = f;
    a->lpart  = l;
    a->wfpart = ws;
  }
}


/* ======================================================================
				minweights
   ====================================================================== */

static item *minweights(item *f, item *l, stype c)
{
  stype mw;
  item *i, *j, *m = f;
  stype ws;
  ntype d;

  for (;;) {
    d = l - f + 1;
    if (d > 1) {
      m = f + d / 2;
      if (f->w > m->w) SWAP(f, m);
      if (d > 2) {
        if (m->w > l->w) { SWAP(m, l); if (f->w > m->w) SWAP(f, m); }
      }
    }
    if (d <= 3) break;
    mw = m->w; i = f; j = l; ws = 0;
    for (;;) {
      do { ws += i->w; i++; } while (i->w < mw);
      do {             j--; } while (j->w > mw);
      if (i > j) break;
      SWAP(i, j);
    }
    if (ws <= c) { f = i; c -= ws; } else l = i-1;
  }
  while (f->w <= c) { c -= f->w; f++; }
  return f;
}


/* ======================================================================
				maxprofits
   ====================================================================== */

static item *maxprofits(item *f, item *l, stype z)
{
  stype mp;
  item *i, *j, *m = f;
  stype ps;
  ntype d;

  for (;;) {
    d = l - f + 1;
    if (d > 1) {
      m = f + d / 2;
      if (f->p < m->p) SWAP(f, m);
      if (d > 2) {
        if (m->p < l->p) { SWAP(m, l); if (f->p < m->p) SWAP(f, m); }
      }
    }
    if (d <= 3) break;
    mp = m->p; i = f; j = l; ps = 0;
    for (;;) {
      do { ps += i->p; i++; } while (i->p > mp);
      do {             j--; } while (j->p < mp);
      if (i > j) break;
      SWAP(i, j);
    }
    if (ps <= z) { f = i; z -= ps; } else l = i-1;
  }
  while (f->p <= z) { z -= f->p; f++; }
  return f;
}


/* ======================================================================
				sursort
   ====================================================================== */

static void sursort(item *f, item *l, stype sur, stype c,
             stype *p1, stype *w1, item **b, item *nn)
{
  stype s;
  stype mp, mw;
  item *i, *j, *m = f;
  stype ws, ps;
  item *l1;
  stype psum;
  ntype d;

  psum = 0; s = sur; l1 = l + 1;
  for (;;) {
    d = l - f + 1;
    if (d > 1) {
      m = f + d / 2;
      if (DET(f->p, f->w+s, m->p, m->w+s) < 0) SWAP(f, m);
      if (d > 2) {
        if (DET(m->p, m->w+s, l->p, l->w+s) < 0) {
          SWAP(m, l); if (DET(f->p, f->w+s, m->p, m->w+s) < 0) SWAP(f, m);
        }
      }
    }
    if (d <= 3) break;
    mp = m->p; mw = m->w+s; i = f; j = l; ws = ps = 0;
    for (;;) {
      do { ws+=i->w+s; ps+=i->p; i++; } while (DET(i->p,i->w+s,mp,mw) > 0);
      do {                       j--; } while (DET(j->p,j->w+s,mp,mw) < 0);
      if (i > j) break;
      SWAP(i, j);
    }
    if (ws <= c) { f = i; c -= ws; psum += ps; } else l = i-1;
  }
  for ( ; f != l1; f++) {
    if (f->w+s > c) { *p1 = psum; *w1 = c; *b  = f; return; }
    c -= f->w+s; psum += f->p;
  }
  nn->p = 0; nn->w = 1; *p1 = psum; *w1 = c; *b  = nn;
}


/* ======================================================================
                                  haschance
   ====================================================================== */

static boolean haschance(allinfo *a, item *i, int side)
{
  stype p, w;

  if (a->d.size == 0) return FALSE;

  p = a->b->p; w = a->b->w;
  if (side == LEFT) {
    return (DET(a->psumb - i->p - a->z-1, a->wsumb - i->w - a->c, p, w) >= 0);
  } else {
    return (DET(a->psumb + i->p - a->z-1, a->wsumb + i->w - a->c, p, w) >= 0);
  }
}

/* ======================================================================
				  moveset
   ====================================================================== */

static void moveset(allinfo *a)
{
  state *i, *j, *m;
  partset *d;

  /* move array to end if necessary */
  d = &a->d;
  if (d->lset != d->setm-1) {
    for (i = d->setm, j = d->lset, m = d->fset-1; j != m; j--) {
      i--; *i = *j;
    }
    d->fset = i; d->lset = d->setm-1;
  }
}


/* ======================================================================
				  ensurespace
   ====================================================================== */

/* LBP: replaces MAXSTATES. Before a multiplication the set lies at the
   end of the array ([fset, setm-1]); the merge needs 2*size+2 slots. */
static void ensurespace(allinfo *a)
{
  partset *d = &a->d;
  level *L = LV(a);
  size_t need = 2 * (size_t) d->size + 3;
  size_t off_f, off_l;
  if (L->scap >= need) return;
  if (!a->kmode) {   /* LBP: state budget in plain mode too */
    combo_workspace *ws = a->wsp;
    size_t b = 0;
    int i;
    for (i = 0; i < MAXLEVELS; i++) b += ws->lev[i].scap * sizeof(state);
    b += MAX(need, 2 * L->scap) * sizeof(state);   /* realloc: old + new */
    if (b > ws->membudget) { ws->memstop = TRUE; ws->st.memstop = 1; longjmp(ws->jb, KS_LIMIT); }
  }
  off_f = (size_t) (d->fset - d->set1);
  off_l = (size_t) (d->lset - d->set1);
  L->states = grow(a->wsp, L->states, &L->scap, need, sizeof(state));
  d->set1 = L->states;
  d->setm = d->set1 + L->scap - 1;
  d->fset = d->set1 + off_f;
  d->lset = d->set1 + off_l;
  moveset(a);
}


/* ======================================================================
				  multiply
   ====================================================================== */

static void multiply(allinfo *a, item *h, int side)
{
  state *i, *j, *k, *m;
  stype p, w;
  vtype mask0, mask1;
  state *r1, *rm;
  partset *d;

  d = &a->d; if (d->size == 0) return;
  ensurespace(a);
  if (side == RIGHT) { p = h->p; w = h->w; } else { p = -h->p; w = -h->w; }

  /* keep track on solution vector */
  d->vno++; if (d->vno == MAXV) d->vno = 0;
  mask1 = ((vtype) 1 << d->vno); mask0 = ~mask1;
  d->vitem[d->vno] = h;

  /* initialize limits */
  r1 = d->fset; rm = d->lset; k = d->set1; m = rm + 1;
  k->psum = -1;
  k->wsum = r1->wsum + h->w + 1;
  m->wsum = rm->wsum + h->w + 1;

  for (i = r1, j = r1; (i != m) || (j != m); ) {
    if (i->wsum <= j->wsum + w) {
      if (i->psum > k->psum) {
        if (i->wsum > k->wsum) { k++; if ((k == i) || (k == j)) break; }
        k->psum = i->psum; k->wsum = i->wsum;
        k->vect = i->vect & mask0;
      }
      i++;
    } else {
      if (j->psum + p > k->psum) {
        if (j->wsum + w > k->wsum) { k++; if ((k == i) || (k == j)) break; }
        k->psum = j->psum + p; k->wsum = j->wsum + w;
        k->vect = j->vect | mask1;
      }
      j++;
    }
  }
  if ((k == i) || (k == j)) bug(); /* multiply, no space */

  d->fset = d->set1;
  d->lset = k;
  d->size = DIFF(d->fset,d->lset);

  a->wsp->statecount += (uint64_t) d->size;
  if (a->lev == 0 && (uint64_t) d->size > a->wsp->st.states_max)
    a->wsp->st.states_max = (uint64_t) d->size;
  a->coresize++;
}


/* ======================================================================
			     K-best support
   ====================================================================== */

/* K-best mode keeps every state's complete history: vect holds the index of
   a node (item flipped w.r.t. the break solution, parent node). Node 0 is the
   break solution itself. Unreachable nodes are collected by mark & compact. */

static uint32_t newnode(allinfo *a, int32_t id, uint32_t parent)
{
  combo_workspace *ws = a->wsp;
  if (ws->nnodes >= (size_t) UINT32_MAX) longjmp(ws->jb, KS_NOMEM);
  ws->nodes = grow(ws, ws->nodes, &ws->nodecap, ws->nnodes + 1, sizeof(knode));
  ws->nodes[ws->nnodes].id = id;
  ws->nodes[ws->nnodes].parent = parent;
  return (uint32_t) ws->nnodes++;
}

static void gcmark(combo_workspace *ws, uint32_t v)
{
  while (!ws->mark[v]) { ws->mark[v] = 1; v = ws->nodes[v].parent; }
}

static void gcnodes(allinfo *a)
{
  combo_workspace *ws = a->wsp;
  state *i;
  size_t v, nw = 0;
  int32_t r;
  if (ws->nnodes < ws->gcnext) return;
  ws->mark  = grow(ws, ws->mark,  &ws->markcap, ws->nnodes, sizeof(uint8_t));
  { uint32_t *rp = realloc(ws->remap, ws->nnodes * sizeof(uint32_t));
    if (rp == NULL) longjmp(ws->jb, KS_NOMEM);
    ws->remap = rp; }
  memset(ws->mark, 0, ws->nnodes);
  ws->mark[0] = 1;
  for (i = a->d.fset; i <= a->d.lset; i++) gcmark(ws, (uint32_t) i->vect);
  for (r = 0; r < ws->kcnt; r++) gcmark(ws, ws->kb[r].node);
  for (v = 0; v < ws->nnodes; v++) {     /* parents precede children */
    if (!ws->mark[v]) continue;
    ws->remap[v] = (uint32_t) nw;
    ws->nodes[nw].id = ws->nodes[v].id;
    ws->nodes[nw].parent = v == 0 ? 0 : ws->remap[ws->nodes[v].parent];
    nw++;
  }
  for (i = a->d.fset; i <= a->d.lset; i++) i->vect = ws->remap[i->vect];
  for (r = 0; r < ws->kcnt; r++) ws->kb[r].node = ws->remap[ws->kb[r].node];
  ws->nnodes = nw;
  ws->gcnext = MAX(2 * nw, (size_t) 1 << 20);
}

/* LBP: bytes the K-best mode would hold after the next
   multiplication: state arrays of all levels (with the growth ensurespace
   would do), history nodes (worst case 2*size new ones), and the GC arrays. */
static size_t kmemory(allinfo *a)
{
  combo_workspace *ws = a->wsp;
  size_t b = 0, need = 2 * (size_t) a->d.size + 3, scap = LV(a)->scap, nn;
  int i;
  for (i = 0; i < MAXLEVELS; i++) b += ws->lev[i].scap * sizeof(state);
  if (scap < need) b += MAX(need, 2 * scap) * sizeof(state);  /* realloc: old + new */
  nn = ws->nnodes + 2 * (size_t) a->d.size;
  b += MAX(nn, ws->nodecap) * sizeof(knode) * (nn > ws->nodecap ? 2 : 1);
  b += MAX(nn, ws->markcap) * (sizeof(uint8_t) + sizeof(uint32_t));
  return b;
}

/* insert value v into the descending array t[0..*cnt-1] of capacity K */
static void topk_insert(stype *t, int32_t *cnt, int32_t K, stype v)
{
  int32_t j;
  if (*cnt == K) { if (v <= t[K-1]) return; j = K-1; }
  else j = (*cnt)++;
  while (j > 0 && t[j-1] < v) { t[j] = t[j-1]; j--; }
  t[j] = v;
}

/* offer a complete feasible solution (a removed state) to the K-best list */
static void koffer(allinfo *a, state *s)
{
  combo_workspace *ws = a->wsp;
  int32_t j;
  if (s->psum <= a->klb) return;
  if (ws->kcnt == a->K) {
    if (s->psum <= ws->kb[a->K-1].psum) return;
    j = a->K-1;
  } else j = ws->kcnt++;
  while (j > 0 && ws->kb[j-1].psum < s->psum) { ws->kb[j] = ws->kb[j-1]; j--; }
  ws->kb[j].psum = s->psum; ws->kb[j].wsum = s->wsum; ws->kb[j].node = (uint32_t) s->vect;
}

/* multiplication with K-dominance: a candidate is discarded only if K
   already kept states (all of weight <= its weight) have profit >= its profit */
static void multiply_k(allinfo *a, item *h, int side)
{
  combo_workspace *ws = a->wsp;
  state *i, *j, *k, *m, *r1, *rm;
  stype p, w, P, W;
  uint32_t node;
  boolean changed;
  int32_t cnt = 0, K = a->K;
  stype *topk = ws->topk;
  partset *d;

  d = &a->d; if (d->size == 0 || ws->memstop) return;
  if (kmemory(a) > ws->membudget) { ws->memstop = TRUE; return; }
  ensurespace(a);
  gcnodes(a);
  if (side == RIGHT) { p = h->p; w = h->w; } else { p = -h->p; w = -h->w; }

  r1 = d->fset; rm = d->lset; k = d->set1; m = rm + 1;
  m->wsum = rm->wsum + h->w + 1;            /* sentinel */
  m->psum = 0;

  for (i = r1, j = r1; (i != m) || (j != m); ) {
    if (i->wsum <= j->wsum + w) {
      P = i->psum; W = i->wsum; node = (uint32_t) i->vect; changed = FALSE; i++;
    } else {
      P = j->psum + p; W = j->wsum + w; node = (uint32_t) j->vect; changed = TRUE; j++;
    }
    if (cnt == K && topk[K-1] >= P) continue;  /* K-dominated */
    if ((k >= i) || (k >= j)) bug();
    if (changed) node = newnode(a, h->id, node);
    k->psum = P; k->wsum = W; k->vect = node; k++;
    topk_insert(topk, &cnt, K, P);
  }

  d->fset = d->set1;
  d->lset = k - 1;
  d->size = DIFF(d->fset,d->lset);

  ws->statecount += (uint64_t) d->size;
  if ((uint64_t) d->size > ws->st.states_max) ws->st.states_max = (uint64_t) d->size;
  a->coresize++;
}


/* ======================================================================
			           surbin
   ====================================================================== */

static void surbin(item *f, item *l, stype s1, stype s2, stype c,
                   stype dantzig, ntype card, stype *sur, stype *u, item *nn)
{
  item *b;
  stype csur, r, psum, s, d, suropt;
  prod  unum, uden, onum, oden;   /* LP bounds as exact fractions num/den */
  boolean gr;

  /* iterate surr. multiplier */
  onum = dantzig; oden = 1; suropt = 0;
  for ( ; s1 <= s2; ) {
    s = (s2 + s1) / 2;
    csur = c + s * (stype) card;
    if (csur < 0) csur = 0;
    sursort(f, l, s, csur, &psum, &r, &b, nn);

    /* derive bound and gradient exactly: ua = psum + r*p_b/(w_b+s) (kept as
       a fraction: the original compares the fractional double values, and
       comparing floors changes the chosen multiplier — see docs/kernels/combo.md); the
       slope sign is that of (card-d)*(w_b+s) - r (the profit factor cancels) */
    if (b == nn) {
      unum = psum; uden = 1; gr = FALSE;
    } else {
      d = b - f;
      uden = (prod) (b->w + s);
      unum = (prod) psum * uden + (prod) r * b->p;
      gr = ((prod) (card - d) * (b->w + s) > (prod) r);
    }

    if (unum * oden < onum * uden) { suropt = s; onum = unum; oden = uden; }
    if (gr) s2 = s-1; else s1 = s+1;
  }
  *sur = suropt; *u = (stype) (onum / oden);
}


/* ======================================================================
				solvesur
   ====================================================================== */

static void solvesur(allinfo *a, item *f, item *l, stype minsur, stype maxsur,
              ntype card, stype *ub)
{
  item *i, *k, *m;
  stype ps, csur;
  ntype no;
  stype sur, u, z1;
  boolean feasible;

  /* find optimal surrogate multiplier, and update ub */
  surbin(f, l, minsur, maxsur, a->c, a->dantzig, card, &sur, &u, &a->nn);

  /* if bound <= current solution return */
  if ((u <= a->z) || (sur == 0)) {
    if (u > *ub) *ub = u;
    return;
  }

  /* add sur to weights and remove items with negative weight */
  csur = a->c + sur * (stype) card; ps = 0;
  for (i = f, k = f, m = l+1; i != m; i++) {
    i->w += sur; i->x = 0;
    if (i->w <= 0) { ps += i->p; csur -= i->w; i->x = 1; SWAP(i, k); k++; }
  }

  /* solve problem to optimality */
  z1 = ps + combo_rec(a->wsp, a->lev+1, k, l, csur, a->z-ps, 0, TRUE, TRUE, 1, 0);

  /* subtract weight and check cardinality */
  for (i = f, m = l+1, no = 0; i != m; i++) { i->w -= sur; if (i->x) no++; }

  /* if feasible cardinality and improved, save solution in extra array */
  feasible = (no == card); if (feasible) a->wsp->st.relfeasible++;
  if ((z1 > a->z) && (feasible)) {
    for (i = f, k = a->ffull, m = l+1; i != m; i++, k++) *k = *i;
    a->z = z1; a->fullsol = TRUE;
    if (a->lev == 0 && !a->kmode && a->wsp->cb != NULL) harvest_full(a, f, l, z1);
  }

  /* output: maintain global upper bound */
  if (z1 > *ub) *ub = z1;
}


/* ======================================================================
				surrelax
   ====================================================================== */

static void surrelax(allinfo *a)
{
  item *i, *j, *m;
  item *f, *l, *b;
  ntype n, card1, card2, b1;
  stype u, minsur, maxsur;
  stype maxw;

  /* copy table */
  a->wsp->st.relaxations++;
  n = DIFF(a->fitem, a->litem);
  f = LV(a)->sur;
  l = f + n - 1;
  maxw = 0;
  for (j = f, i = a->fitem, m = l+1; j != m; i++, j++) {
    *j = *i;
    if (i->w > maxw) maxw = i->w;
  }

  /* find cardinality */
  b = a->b; b1 = DIFF(a->fitem, b-1);
  card1 = minweights(f, l, a->c) - f;      /* sum_{j=1}^{n} x_{j} \leq card1 */
  card2 = maxprofits(f, l, a->z) - f+1;    /* sum_{j=1}^{n} x_{j} \geq card2 */

  /* delimiters on sur.multipliers */
  maxsur = maxw;  /* should ideally be: maxp*maxp, but may cause overflow */
  minsur = -maxw; /* should ideally be: -maxp*maxw, but may cause overflow */

  /* choose strategy */
  u = 0;
  for (;;) {
    if (card2 == b1+1) {
      solvesur(a, f, l, minsur, 0, b1+1, &u); /* min card constr */
      if (u < a->z) u = a->z; /* since bound for IMPROVED solution */
      break;
    }
    if (card1 == b1  ) {
      solvesur(a, f, l, 0, maxsur, b1, &u); /* max card constr */
      break;
    }
    if (card1 == b1+1) { /* dichothomy: card <= b1 or card >= b1+1 */
      solvesur(a, f, l, minsur, 0, b1+1, &u);
      solvesur(a, f, l, 0, maxsur, b1, &u);
      break;
    }
    if (card2 == b1  ) { /* dichothomy: card <= b1 or card >= b1+1 */
      solvesur(a, f, l, 0, maxsur, b1, &u);
      solvesur(a, f, l, minsur, 0, b1+1, &u);
      break;
    }
    u = a->dantzig; break;
  }
  if (u < a->ub) a->ub = u;
}


/* =========================================================================
				   simpreduce
   ========================================================================= */

static void simpreduce(int side, item **f, item **l, allinfo *a)
{
  item *i, *j, *k;
  stype pb, wb;
  prod q;
  int red;

  if (a->d.size == 0) { *f = *l+1; return; }
  if (*l < *f) return;

  pb = a->b->p; wb = a->b->w;
  q = DET(a->z+1-a->psumb, a->c-a->wsumb, pb, wb);
  i = *f; j = *l; red = 0;
  if (side == LEFT) {
    k = a->fsort - 1;
    while (i != j+1) {
      if (DET(-j->p, -j->w, pb, wb) < q) {
	SWAP(i, j); i++;       /* not feasible */
	red++;
      } else {
        SWAP(j, k); j--; k--;  /* feasible */
      }
    }
    *l = a->fsort - 1; *f = k + 1;
  } else {
    k = a->lsort + 1;
    while (i != j+1) {
      if (DET(i->p, i->w, pb, wb) < q) {
        SWAP(i, j); j--;       /* not feasible */
	red++;
      } else {
        SWAP(i, k); i++; k++;  /* feasible */
      }
    }
    *f = a->lsort + 1; *l = k - 1;
  }
  if (a->lev == 0) a->wsp->st.simpreduced += red;
}


/* ======================================================================
                                  findvect
   ====================================================================== */

static state *findvect(stype ws, state *f, state *l)
{
  /* find vector i, so that i->wsum <= ws < (i+1)->wsum */
  state *m;

  /* a set should always have at least one vector */
  if (f->wsum >  ws) return NULL;
  if (l->wsum <= ws) return l;
  while (l - f > SYNC) {
    m = f + (l - f) / 2;
    if (m->wsum > ws) l = m-1; else f = m;
  }
  while (l->wsum > ws) l--;
  return l;
}


/* ======================================================================
				  expandcore
   ====================================================================== */

static void expandcore(allinfo *a, boolean *atstart, boolean *atend)
{
  item *f, *l;

  /* expand core */
  *atstart = FALSE;
  if (a->s < a->fsort) {
    if (a->intv1 == a->intv1b) {
      *atstart = TRUE;
    } else {
      pop(a, LEFT, &f, &l); a->ps = f->p; a->ws = f->w;
      simpreduce(LEFT, &f, &l, a);
      if (f != l+1) {
	partsort(a, f, l, 0, 0, SORTALL); a->fsort = f;
	a->ps = a->s->p; a->ws = a->s->w;
      }
    }
  } else { a->ps = a->s->p; a->ws = a->s->w; }

  /* expand core */
  *atend = FALSE;
  if (a->t > a->lsort) {
    if (a->intv2 == a->intv2b) {
      *atend = TRUE;
    } else {
      pop(a, RIGHT, &f, &l); a->pt = l->p; a->wt = l->w;
      simpreduce(RIGHT, &f, &l, a);
      if (f != l+1) {
	partsort(a, f, l, 0, 0, SORTALL); a->lsort = l;
	a->pt = a->t->p; a->wt = a->t->w;
      }
    }
  } else { a->pt = a->t->p; a->wt = a->t->w; }
}


/* ======================================================================
				  reduceset
   ====================================================================== */

static void reduceset(allinfo *a)
{
  state *i, *m, *k;
  stype c, z;
  stype p, w;
  state *v, *r1, *rm;
  boolean atstart, atend;

  if (a->d.size == 0) return;

  /* find break point and improve solution */
  r1 = a->d.fset; rm = a->d.lset;
  v = findvect(a->c, r1, rm);
  if (v == NULL) v = r1 - 1; else if (v->psum > a->z) improvesol(a, v);

  /* expand core, and choose ps, ws, pt, wt */
  expandcore(a, &atstart, &atend);

  /* now do the reduction */
  /* NB! This is the most efficient implementation, no product q is needed */
  c = a->c; z = a->z + 1; k = a->d.setm;
  if (!atstart) {
    p = a->ps; w = a->ws;
    for (i = rm, m = v; i != m; i--) {
      if (DET(i->psum-z, i->wsum-c, p, w) >= 0) { k--; *k = *i; }
    }
  }
  if (!atend) {
    p = a->pt; w = a->wt;
    for (i = v, m = r1 - 1; i != m; i--) {
      if (DET(i->psum-z, i->wsum-c, p, w) >= 0) { k--; *k = *i; }
    }
  }

  /* save limit */
  a->d.fset = k;
  a->d.lset = a->d.setm - 1; /* reserve one record for multiplication */
  a->d.size = DIFF(a->d.fset, a->d.lset);
}

/* K-best version: the threshold a->z is the K-th best value among the
   recorded solutions and the live feasible states (all distinct vectors);
   feasible states are offered to the K-best list when they leave the set,
   and a feasible state whose only possible changes are removals of left
   items is kept while its value exceeds the threshold. */
static void reduceset_k(allinfo *a)
{
  combo_workspace *ws = a->wsp;
  state *i, *k, *r1, *rm;
  stype c, z, P;
  boolean atstart, atend, keep;
  int32_t cnt = 0, K = a->K, ia, ib, n;

  if (a->d.size == 0) return;
  r1 = a->d.fset; rm = a->d.lset; c = a->c;

  /* threshold: K-th largest of (recorded) U (live feasible) */
  for (i = r1; i <= rm && i->wsum <= c; i++) topk_insert(ws->topk, &cnt, K, i->psum);
  ia = 0; ib = 0; n = 0; P = a->klb;
  while (n < K && (ia < ws->kcnt || ib < cnt)) {
    if (ib >= cnt || (ia < ws->kcnt && ws->kb[ia].psum >= ws->topk[ib])) P = ws->kb[ia++].psum;
    else P = ws->topk[ib++];
    n++;
  }
  a->z = (n == K && P > a->klb) ? P : a->klb;

  expandcore(a, &atstart, &atend);

  z = a->z + 1; k = a->d.setm;
  for (i = rm; i != r1 - 1; i--) {
    if (i->wsum > c) {
      keep = !atstart && DET(i->psum-z, i->wsum-c, a->ps, a->ws) >= 0;
    } else {
      if (!atend) keep = DET(i->psum-z, i->wsum-c, a->pt, a->wt) >= 0;
      else        keep = !atstart && i->psum >= z;
      if (!keep) koffer(a, i);
    }
    if (keep) { k--; *k = *i; }
  }
  a->d.fset = k;
  a->d.lset = a->d.setm - 1;
  a->d.size = DIFF(a->d.fset, a->d.lset);
}


/* ======================================================================
				  initfirst
   ====================================================================== */

static void initfirst(allinfo *a, stype pb, stype wb)
{
  partset *d;
  state *k;
  vtype i;

  /* create table */
  d = &(a->d);
  d->set1 = LV(a)->states;
  d->setm = d->set1 + LV(a)->scap - 1;
  d->size = 1;
  d->fset = d->set1;
  d->lset = d->set1;

  /* init first state */
  k = d->fset;
  k->psum = pb;
  k->wsum = wb;
  k->vect = 0;

  /* init solution vector */
  for (i = 0; i < MAXV; i++) d->vitem[i] = NULL;
  d->vno = MAXV-1;

  /* init full solution */
  a->fullsol = FALSE;
  a->ffull = LV(a)->full;
  a->lfull = a->ffull + DIFF(a->fitem,a->litem);
}


/* ======================================================================
                                 swapout
   ====================================================================== */

static void swapout(allinfo *a, item *i, int side)
{
  interval *pos, *k;

  if (side == LEFT) {
    for (pos = a->intv1b; pos != a->intv1; pos++) {
      if ((pos->f <= i) && (i <= pos->l)) {
        SWAP(i, pos->l); pos->l--; pos++; break;
      }
    }
    for (; pos != a->intv1; pos++) {
      SWAP(pos->f-1, pos->l); pos->f--; pos->l--;
    }
    /* remove empty intervals */
    for (pos = k = a->intv1b; pos != a->intv1; pos++) {
      if (pos->f <= pos->l) { *k = *pos; k++; }
    }
    a->intv1 = k;
  } else {
    for (pos = a->intv2b; pos != a->intv2; pos--) {
      if ((pos->f <= i) && (i <= pos->l)) {
        SWAP(i, pos->f); pos->f++; pos--; break;
      }
    }
    for (; pos != a->intv2; pos--) {
      SWAP(pos->f, pos->l+1); pos->f++; pos->l++;
    }
    /* remove empty intervals */
    for (pos = k = a->intv2b; pos != a->intv2; pos--) {
      if (pos->f <= pos->l) { *k = *pos; k--; }
    }
    a->intv2 = k;
  }
}


/* ======================================================================
                                 findcore
   ====================================================================== */

static void findcore(allinfo *a)
{
  item *i, *m;
  stype p, r;
  item *j, *s, *t, *b;

  /* all items apart from b must be in intervals */
  s = t = b = a->b;
  if (a->fpart <= b-1) push(a, LEFT,  a->fpart, b-1);
  if (b+1 <= a->lpart) push(a, RIGHT, b+1, a->lpart);

  /* initial core is b-1, b, b+1 (if these exist) */
  if (b-1 >= a->fitem) { swapout(a, b-1, LEFT); s--; }
  if (b+1 <= a->litem) { swapout(a, b+1, RIGHT); t++; }

  /* forward greedy solution */
  if (b-1 >= a->fitem) {
    p = 0; r = a->c - a->wsumb + (b-1)->w;
    for (i = t+1, m = a->litem+1, j = NULL; i != m; i++) {
      if ((i->w <= r) && (i->p > p)) { p = i->p; j = i; }
    }
    if (j != NULL) { swapout(a, j, RIGHT); t++; }
  }

  /* second forward greedy solution */
  if (TRUE) {
    p = 0; r = a->c - a->wsumb;
    for (i = t+1, m = a->litem+1, j = NULL; i != m; i++) {
      if ((i->w <= r) && (i->p > p)) { p = i->p; j = i; }
    }
    if (j != NULL) { swapout(a, j, RIGHT); t++; }
  }

  /* backward greedy solution */
  if (TRUE) {
    j = NULL; r = a->wsumb - a->c + b->w; p = 0;
    for (i = a->fitem, m = s; i != m; i++) if (i->w >= r) { p = i->p+1; break; }
    for (; i != m; i++) if ((i->w >= r) && (i->p < p)) { p = i->p; j = i; }
    if (j != NULL) { swapout(a, j, LEFT); s--; }
  }

  /* second backward solution */
  if (b+1 <= a->litem) {
    j = NULL; r = a->wsumb - a->c + b->w + (b+1)->w; p = 0;
    for (i = a->fitem, m = s; i != m; i++) if (i->w >= r) { p = i->p+1; break; }
    for (; i != m; i++) if ((i->w >= r) && (i->p < p)) { p = i->p; j = i; }
    if (j != NULL) { swapout(a, j, LEFT); s--; }
  }

  /* add first and last item to ensure some variation in weights */
  if (a->fitem < s) { s--; swapout(a, a->fitem, LEFT); }
  if (a->litem > t) { t++; swapout(a, a->litem, RIGHT); }


  /* enumerate core: reductions are not allowed! */
  initfirst(a, a->psumb, a->wsumb); moveset(a);
  for (i = b, j = b-1; (i <= t) || (j >= s); ) {
    if (a->kmode) {
      if (i <= t) { multiply_k(a, i,  RIGHT); moveset(a); i++; }
      if (j >= s) { multiply_k(a, j,  LEFT);  moveset(a); j--; }
    } else {
      if (i <= t) { multiply(a, i,  RIGHT); moveset(a); i++; }
      if (j >= s) { multiply(a, j,  LEFT);  moveset(a); j--; }
    }
  }
  a->s = s-1; a->fsort = s;
  a->t = t+1; a->lsort = t;
}


/* ======================================================================
				  heuristic
   ====================================================================== */

static void heuristic(allinfo *a)
{
  item *i, *j, *m;
  stype c, z, ub;
  state *v, *r1, *rm;
  item *red, d;

  if (a->d.size == 0) return;

  /* define limits */
  a->wsp->st.heuristics++;
  r1 = a->d.fset; rm = a->d.lset;
  c = a->c; z = a->z; ub = a->ub;

  /* forward solution with dyn prog */
  if (a->intv2 != a->intv2b) {
    red = (a->intv2+1)->f;
    for (i = red, m = a->litem+1, j = NULL; i != m; i++) {
      v = findvect(c - i->w, r1, rm); if (v == NULL) continue;
      if (v->psum+i->p > z) { j = i; z = v->psum+i->p; if (z == ub) break; }
    }
    if (j != NULL) {
      swapout(a, j, RIGHT); d = *red;
      for (i = red, m = a->t; i != m; i--) *i = *(i-1);
      *(a->t) = d; a->lsort++;
      multiply(a, a->t, RIGHT); a->t++;
      reduceset(a);
    }
  }

  /* backward solution with dyn prog */
  r1 = a->d.fset; rm = a->d.lset;   /* LBP: the set may have moved */
  if (a->d.size == 0) return;
  if (a->intv1 != a->intv1b) {
    red = (a->intv1-1)->l;
    for (i = a->fitem, m = red+1, j = NULL; i != m; i++) {
      v = findvect(c + i->w, r1, rm); if (v == NULL) continue;
      if (v->psum-i->p > z) { j = i; z = v->psum-i->p; if (z == ub) break; }
    }
    if (j != NULL) {
      swapout(a, j, LEFT); d = *red;
      for (i = red, m = a->s; i != m; i++) *i = *(i+1);
      *(a->s) = d; a->fsort--;
      multiply(a, a->s, LEFT); a->s--;
      reduceset(a);
    }
  }
}


/* ======================================================================
				findbreak
   ====================================================================== */

static void findbreak(allinfo *a)
{
  item *i;
  stype psum, r;
  stype wsum;

  /* find break item */
  psum = 0; r = a->c;
  for (i = a->fitem; i->w <= r; i++) { psum += i->p; r -= i->w; }
  wsum = a->c - r;

  a->b       = i;
  a->psumb   = psum;
  a->wsumb   = wsum;
  a->dantzig = psum + (stype) (((prod) r * i->p) / i->w);
}


/* ======================================================================
				combo (recursive core)
   ====================================================================== */

/* f,l : first, last item                                               */
/* c   : capacity of knapsack                                           */
/* lb  : lower bound. Solution vector is only updated if better z found */
/* ub  : upper bound. When upper bound is reached terminate immediately */
/* def : should solution vector be defined or just find objective value */
/* relx: relaxed problem is solved (no more relaxations will be made)   */
/* K   : 1 = classical; >= 2 = K-best mode (top level only), klb = report */
/*       only solutions > klb                                           */
/* returns the objective value of the problem                           */
static stype combo_rec(combo_workspace *ws, int lev, item *f, item *l, stype c,
                       stype lb, stype ub, boolean def, boolean relx,
                       int32_t K, stype klb)
{
  allinfo a;
  boolean heur, rudi;
  item *i;
  stype sw, sp;
  ntype n;

  if ((ub != 0) && (lb == ub)) return lb;

  /* LBP guards: empty problem, or every item fits (the original's
     findbreak would read past the array) */
  if (f > l) return lb;
  for (i = f, sw = sp = 0; i <= l; i++) { sw += i->w; sp += i->p; }
  if (sw <= c && K == 1) {
    if (sp > lb) { if (def) for (i = f; i <= l; i++) i->x = 1; return sp; }
    return lb;
  }

  n = DIFF(f, l);
  memset(&a, 0, sizeof(a));
  a.wsp    = ws;
  a.lev    = lev;
  getlevel(ws, lev, n);
  a.kmode  = (K >= 2);
  a.K      = K;
  a.klb    = klb;

  heur     = FALSE;
  rudi     = FALSE;
  a.intv1b = &LV(&a)->intv[0];
  a.intv2b = &LV(&a)->intv[n + 3];
  a.intv1  = a.intv1b;
  a.intv2  = a.intv2b;
  a.fitem  = f;
  a.litem  = l;
  a.c      = c;
  a.z      = a.kmode ? klb : lb;
  a.lb     = lb;
  a.relx   = relx;
  a.master = (def && !relx);
  a.coresize = 0;

  partsort(&a, a.fitem, a.litem, 0, a.c, PARTITION);
  findbreak(&a);
  a.ub = (ub == 0 ? a.dantzig : MIN(ub, a.dantzig));

  if (a.kmode) {   /* break solution = history root */
    for (i = a.fitem; i <= a.litem; i++) if (i->id >= 0) ws->basex[i->id] = (int8_t) (i < a.b);
    ws->nnodes = 0; ws->kcnt = 0; ws->gcnext = (size_t) 1 << 20;
    newnode(&a, -1, 0);
    relx = TRUE; heur = TRUE; rudi = TRUE;   /* not used in K-best mode */
  }

  /* find and enumerate core */
  findcore(&a);
  if (a.kmode) reduceset_k(&a); else reduceset(&a);

  while ((a.d.size > 0) && (a.z < a.ub)) {
    if (lev == 0) {    /* limits (top level only) */
      if ((ws->max_nodes && ws->statecount >= ws->max_nodes) ||
          (ws->deadline > 0 && now() >= ws->deadline) || ws->memstop) { ws->limit_hit = TRUE; break; }
    }
    if (a.kmode) {
      if (a.t <= a.lsort) {
        if (haschance(&a, a.t, RIGHT)) multiply_k(&a, a.t,  RIGHT);
        a.t++;
      }
      reduceset_k(&a);
      if (a.s >= a.fsort) {
        if (haschance(&a, a.s, LEFT)) multiply_k(&a, a.s,  LEFT);
        a.s--;
      }
      reduceset_k(&a);
      continue;
    }
    if (a.t <= a.lsort) {
      if (haschance(&a, a.t, RIGHT)) multiply(&a, a.t,  RIGHT);
       a.t++;
    }
    reduceset(&a);
    if (a.s >= a.fsort) {
      if (haschance(&a, a.s, LEFT)) multiply(&a, a.s,  LEFT);
      a.s--;
    }
    reduceset(&a);

    /* find better lower bound when needed */
    if ((!heur) && (a.d.size > MINHEUR)) { heuristic(&a); heur = TRUE; }

    /* find tight bound when needed */
    if ((!relx) && (a.d.size > MINSET)) { surrelax(&a); relx = TRUE; }

    /* use rudimentary divisibility to decrease c */
    if ((!rudi) && (a.d.size > MINRUDI)) { rudidiv(&a); rudi = TRUE; }
  }
  if (lev == 0) ws->st.coresize = a.coresize;

  if (a.kmode) {   /* live feasible states are complete solutions too */
    state *s;
    for (s = a.d.fset; a.d.size > 0 && s <= a.d.lset; s++)
      if (s->wsum <= a.c) koffer(&a, s);
    return ws->kcnt > 0 ? ws->kb[0].psum : klb;
  }

  if ((def) && (a.z > a.lb)) definesolution(&a);
  return a.z;
}


/* ======================================================================
				public API
   ====================================================================== */

combo_workspace *KS_SYM(combo_workspace_alloc)(int32_t n_max, itype c_max)
{
  combo_workspace *ws;
  if (n_max < 0) return NULL;
  ws = calloc(1, sizeof(combo_workspace));
  if (ws == NULL) return NULL;
  ws->n_max = n_max;
  ws->initstates = INITSTATES;
  ws->membudget = COMBO_DEFAULT_MEMBUDGET;
  if (c_max > 0 && (size_t) c_max + 3 < ws->initstates) ws->initstates = (size_t) c_max + 3;
  if (ws->initstates < 64) ws->initstates = 64;
  ws->items = malloc(((size_t) n_max + 2) * sizeof(item));
  ws->basex = malloc((size_t) n_max + 1);
  ws->lev   = calloc(MAXLEVELS, sizeof(level));
  ws->hx    = malloc((size_t) n_max + 2);
  ws->hids  = malloc(((size_t) n_max + 2) * sizeof(int32_t));
  if (!ws->items || !ws->basex || !ws->lev || !ws->hx || !ws->hids) { KS_SYM(combo_workspace_free)(ws); return NULL; }
  return ws;
}

void KS_SYM(combo_workspace_set_membudget)(combo_workspace *ws, size_t bytes)
{
  if (ws) ws->membudget = bytes > 0 ? bytes : COMBO_DEFAULT_MEMBUDGET;
}

void KS_SYM(combo_workspace_set_incumbent_cb)(combo_workspace *ws, combo_incumbent_cb cb, void *ctx)
{
  if (ws) { ws->cb = cb; ws->cbctx = ctx; }
}

void KS_SYM(combo_workspace_free)(combo_workspace *ws)
{
  int i;
  if (ws == NULL) return;
  for (i = 0; ws->lev != NULL && i < MAXLEVELS; i++) {
    free(ws->lev[i].states); free(ws->lev[i].intv);
    free(ws->lev[i].full);   free(ws->lev[i].sur);
  }
  free(ws->lev); free(ws->items); free(ws->basex);
  free(ws->nodes); free(ws->mark); free(ws->remap);
  free(ws->kb); free(ws->topk);
  free(ws->hx); free(ws->hids);
  free(ws);
}

static void finish(combo_result *res, ks_status st)
{
  res->status = st;
}

ks_status KS_SYM(combo_solve)(const combo_problem *P, combo_workspace *ws,
                              stype lb, stype ub, boolean relx,
                              int32_t kbest, btype *kb_x, stype *kb_z,
                              const ks_limits *lim, combo_result *res)
{
  int32_t n, j, r;
  combo_item *it;
  stype c, z0, z, lbi, ubi;
  prod sumw = 0, sump = 0, maxw = 0, maxp = 0;
  item *f;
  int32_t m;
  volatile int jmpst;

  if (res == NULL) return KS_BADINPUT;
  memset(res, 0, sizeof(*res));
  if (P == NULL || ws == NULL || P->n < 0 || P->n > ws->n_max || P->c < 0 ||
      (P->n > 0 && P->items == NULL) || kbest < 0 ||
      (kbest > 0 && (kb_x == NULL || kb_z == NULL)) || lb < 0 || ub < 0) {
    finish(res, KS_BADINPUT); return KS_BADINPUT;
  }
  n = P->n; it = P->items; c = (stype) P->c;

  /* validate and check ranges (KS_OVERFLOW -> caller uses the LARGE library) */
  for (j = 0; j < n; j++) {
    if (it[j].w < 0) { finish(res, KS_BADINPUT); return KS_BADINPUT; }
    if (it[j].p > 0 && (stype) it[j].w <= c) {
      sumw += it[j].w; sump += it[j].p;
      if (it[j].w > maxw) maxw = it[j].w;
      if (it[j].p > maxp) maxp = it[j].p;
    }
  }
  if (sump > ((prod) 1 << 62) || sumw + (prod) (n + 1) * maxw > ((prod) 1 << 62) ||
      maxp * maxw > (prod) KS_STYPE_MAX) {
    finish(res, KS_OVERFLOW); return KS_OVERFLOW;
  }

  memset(&ws->st, 0, sizeof(ws->st));
  ws->statecount = 0;
  ws->limit_hit = FALSE;
  ws->memstop = FALSE;
  ws->max_nodes = lim ? lim->max_nodes : 0;
  ws->deadline = (lim && lim->max_seconds > 0) ? now() + lim->max_seconds : 0;

  /* pre-processing: x = 0 for w > c or p <= 0; x = 1 for w = 0 < p */
  z0 = 0; m = 0; f = ws->items;
  for (j = 0; j < n; j++) {
    it[j].x = 0;
    if (it[j].p <= 0 || (stype) it[j].w > c) continue;
    if (it[j].w == 0) { it[j].x = 1; z0 += it[j].p; continue; }
    f[m].p = it[j].p; f[m].w = it[j].w; f[m].x = 0; f[m].id = j; m++;
  }

  if (kbest >= 2) {   /* K-best buffers */
    if (ws->kcap < kbest) {
      kentry *kb = realloc(ws->kb, (size_t) kbest * sizeof(kentry));
      if (kb == NULL) { finish(res, KS_NOMEM); return KS_NOMEM; }
      ws->kb = kb; ws->kcap = kbest;
    }
    if (ws->topkcap < kbest) {
      stype *t = realloc(ws->topk, (size_t) kbest * sizeof(stype));
      if (t == NULL) { finish(res, KS_NOMEM); return KS_NOMEM; }
      ws->topk = t; ws->topkcap = kbest;
    }
  }

  jmpst = setjmp(ws->jb);
  if (jmpst != 0) {
    for (j = 0; j < n; j++) it[j].x = 0;
    res->nodes = ws->statecount; res->stats = ws->st;
    finish(res, (ks_status) jmpst); return (ks_status) jmpst;
  }

  if (kbest <= 1) {
    if (ws->cb != NULL) {   /* harvesting: the fixed (zero-weight) items lead every report */
      ws->hfixed = 0; ws->hz0 = z0;
      for (j = 0; j < n; j++) if (it[j].x) ws->hids[ws->hfixed++] = j;
    }
    lbi = lb > z0 ? lb - z0 : 0;
    ubi = ub > 0 ? MAX(ub - z0, 1) : 0;
    if (m == 0) z = 0;
    else z = combo_rec(ws, 0, f, f + m - 1, c, lbi, ubi, TRUE, relx, 1, 0);
    res->xvalid = (m == 0 || z > lbi) && (z0 + z > lb || lb == 0);
    if (res->xvalid) {
      for (j = 0; j < m; j++) it[f[j].id].x = (btype) f[j].x;
      res->z = z0 + z;
    } else {
      for (j = 0; j < n; j++) it[j].x = 0;
      res->z = MAX(lb, z0 + z);
    }
    if (res->xvalid && kbest == 1) {
      for (j = 0; j < n; j++) kb_x[j] = it[j].x;
      kb_z[0] = res->z; res->nbest = 1;
    }
  } else {
    /* K-best mode: lb <= 0 means none (value-0 vectors count) */
    stype klb = lb > 0 ? MAX(lb - z0, -1) : -1;
    int32_t mt = m;
    ws->kcnt = 0;
    if (m > 0) {
      stype sw = 0;
      for (j = 0; j < m; j++) sw += f[j].w;
      if (sw <= c) {  /* every subset fits: add a dummy break item that never fits */
        f[m].p = 0; f[m].w = c + 1; f[m].x = 0; f[m].id = -1; mt = m + 1;
      }
      ubi = ub > 0 ? MAX(ub - z0, 1) : 0;
      combo_rec(ws, 0, f, f + mt - 1, c, klb, ubi, TRUE, TRUE, kbest, klb);
    } else if (0 > klb) {   /* only the vector of the fixed items */
      ws->kb[0].psum = 0; ws->kb[0].wsum = 0; ws->kb[0].node = 0; ws->kcnt = 1;
    }
    /* reconstruct the vectors (original order) */
    for (r = 0; r < ws->kcnt; r++) {
      uint32_t v = ws->kb[r].node;
      btype *row = kb_x + (size_t) r * (size_t) n;
      for (j = 0; j < n; j++) row[j] = (btype) it[j].x;      /* fixed items */
      for (j = 0; j < mt; j++) if (f[j].id >= 0) row[f[j].id] = (btype) ws->basex[f[j].id];
      if (m == 0) { kb_z[r] = z0; continue; }
      while (v != 0) { int32_t id = ws->nodes[v].id; row[id] = !row[id]; v = ws->nodes[v].parent; }
      kb_z[r] = z0 + ws->kb[r].psum;
    }
    res->nbest = ws->memstop ? 0 : ws->kcnt;
    ws->st.memstop = ws->memstop;
    res->stats.knodes = ws->nnodes;
    if (ws->kcnt > 0) {
      for (j = 0; j < n; j++) it[j].x = kb_x[j];
      res->z = kb_z[0]; res->xvalid = TRUE;
    } else {
      res->z = MAX(lb, z0); res->xvalid = FALSE;
      for (j = 0; j < n; j++) it[j].x = 0;
    }
  }
  res->nodes = ws->statecount;
  { uint64_t kn = res->stats.knodes; res->stats = ws->st; res->stats.knodes = kn; }
  finish(res, ws->limit_hit ? KS_LIMIT : KS_OK);
  return res->status;
}
