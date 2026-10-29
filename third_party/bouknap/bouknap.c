
/* ======================================================================
          BOUKNAP.c, David Pisinger  1993, 1994, revised 1999
   ====================================================================== */

/* This is the C-code corresponding to the paper:
 *
 *   D. Pisinger
 *   A minimal algorithm for the bounded knapsack problem
 *   In: E. Balas, J. Clausen (eds.): Integer Programming and
 *   Combinatorial Optimization, Fourth IPCO conference. 
 *   Lecture Notes in Computer Science, Springer, Berlin, 920, 95-109 (1995). 
 *
 * Further details on the project can also be found in
 *
 *   D. Pisinger
 *   Algorithms for Knapsack Problems
 *   Report 95/1, DIKU, University of Copenhagen
 *   Universitetsparken 1
 *   DK-2100 Copenhagen
 *
 * The algorithm may be used for academic, non-commercial purposes
 * only.
 * -------------------------------------------------------------------
 * The present code is a callable routine which solves a bounded 
 * Knapsack Problem on the form:
 *
 *           maximize   \sum_{j=1}^{n} p_{j} x_{j}
 *           subject to \sum_{j=1}^{n} w_{j} x_{j} \leq c
 *                      x_{j} \in \{0,...,m_{j}\}, j = 1,\ldots,n
 *
 * The bouknap algorithm is called as
 *
 *          z = bouknap(n, p, w, m, x, c)
 *
 * where p[], w[], m[], x[] are arrays of integers. The optimal objective
 * value is returned in z, and x[] gives the solution vector.
 * If you need a different interface for your algorithm, bouknap
 * may easily be adapted to your own datastructures since all tables
 * are copied to the internal representation.
 *
 * Different types should be defined as follows:
 *
 *    itype     should be sufficiently large to hold a profit or weight
 *    stype     should be sufficient to hold sum of profits/weights
 *    ptype     should hold the product of an stype and itype
 *
 * The code has been tested on a hp9000/735, and conforms with the
 * ANSI-C standard.
 *
 * Errors and questions are refered to:
 *
 *   David Pisinger, associate professor
 *   DIKU, University of Copenhagen,
 *   Universitetsparken 1,
 *   DK-2100 Copenhagen.
 *   e-mail: pisinger@diku.dk
 *   fax: +45 35 32 14 01
 */

/* ======================================================================
   Changelog of this copy (lehmer-bp, 2026): every modification of the original
   bouknap.c (1993, 1994, revised 1999):
    1. Types from kstypes.h: profits, weights, bounds and
       counts are stype (int64) internally in both configurations (the original
       used short for p, w, m: values <= 32767); the original's "ptype" (double,
       product type) is replaced by exact __int128 ("prod") in DET, tighten,
       findbreak's Dantzig bound and every other product.
    2. No global/static mutable state: median()'s "static item r" is a field of
       allinfo; the debug counters are in bouknap_stats.
    3. Memory: merge() no longer mallocs/frees a state array per call; two
       workspace buffers alternate (grown on demand). The interval stack has
       n+4 entries (was SORTSTACK = 200 -> "interval stack full" -> exit).
    4. error()/exit() replaced: allocation failure -> longjmp -> KS_NOMEM,
       invariant violations -> abort().
    5. The caller's x array (int *x per item) is replaced by a count x inside
       the item; items carry their original index (id).
    6. merge(): abs() on a long (stype) argument replaced by an int64
       absolute value (abs truncates to int; latent with the original's short
       profits, wrong for |no * p| >= 2^31).
    7. multiply(): the chunk counter k is stype (was mtype = short: k += k
       overflows for bounds > 16384).
   13. definesol(): the next round's sorted range [fsort, lsort] is clamped
       to the item array (the original could set fitem-1 / litem+1 and then
       read one item outside the array), and the bounds of the item types in
       that range are reduced to the copies that can still change (a boundary
       type split into binary chunks can be partly recorded; see definesol).
    8. tighten(): exact integer floor division of __int128 determinants; a
       negative result is clamped to 0 (defensive; not observed).
    9. Pre-processing in bouknap_solve: m_i capped at floor(c/w_i); items with
       p <= 0, m <= 0 or w > c get x = 0; w = 0 < p gets x = m; "everything
       fits" and n = 0 are solved directly (the original's findbreak loop
       "for (i = fitem; wsum <= c; i++)" reads past the array then); overflow
       checks (KS_OVERFLOW).
   10. lb / ub / limits as in combo; a.ub = min(Dantzig, ub); the stop rule is
       z >= ub (the original tests z != ub). On a limit the incumbent (or the
       greedy solution of findbreak, now stored per item) is returned.
   11. K-best mode (kbest >= 2): each item type is merged as one group of all
       counts 0..d (no binary chunks, which would create duplicate count
       vectors), K-dominance, threshold = K-th best known value, exact
       histories (item, count delta, parent) with garbage collection, memory
       budget (default 2 GiB). See docs/kernels/bouknap.md.
   14. the memory budget also bounds the two
       state buffers in plain mode (kbest <= 1): when growing them would exceed
       it, the search is abandoned with KS_LIMIT, xvalid = FALSE, z = 0 and
       stats.memstop = 1; bouknap_solve_split passes the budget to combo.
       The driver falls back to the O(n c) integer DP.
   12. bouknap_solve_split: binary splitting + combo_solve.
   15. optional incumbent
       callback (bouknap_workspace_set_incumbent_cb), used by
       bouknap_solve_split only: combo's improving incumbents of the split
       0/1 instance are mapped back to count vectors over the item types
       (fixed zero-weight items included) and reported with their value.
   ====================================================================== */

/* ======================================================================
                                  definitions
   ====================================================================== */

#define _POSIX_C_SOURCE 200809L
#include <stdlib.h>
#include <string.h>
#include <setjmp.h>
#include <time.h>
#include <math.h>

#include "bouknap.h"
#include "combo.h"


/* ======================================================================
				   macros
   ====================================================================== */

#define SYNC            5      /* when to switch to linear scan in bins */
#define MINMED        100      /* find exact median in qsort if larger size */

#define LEFT  1
#define RIGHT 2

#define PARTIATE 1
#define SORTALL  2

#define MAXV 64                /* number of bits in a partial vector */
#define PMAX 1                 /* profit of worlds most efficient item  */
#define WMAX 0                 /* weight of worlds most efficient item  */
#define PMIN 0                 /* profit of worlds least efficient item */
#define WMIN 1                 /* weight of worlds least efficient item */

typedef __int128 prod;         /* exact product type (was double) */
typedef uint64_t vtype;        /* representation of vector */
typedef int      ntype;        /* number of states or items */

#define DET(a1, a2, b1, b2)    ((prod) (a1) * (prod) (b2) - (prod) (a2) * (prod) (b1))
#define SWAP(a, b)   { item t_; t_ = *(a); *(a) = *(b); *(b) = t_; }
#define SIZE(a)                ((ntype) (((a)->lset+1)-(a)->fset))
#define MAX(a,b)               ((a) > (b) ? (a) : (b))
#define MIN(a,b)               ((a) < (b) ? (a) : (b))
#define SABS(a)                ((a) < 0 ? -(a) : (a))


/* ======================================================================
				 type declarations
   ====================================================================== */

/* item record */
typedef struct irec {
  stype   p;     /* profit */
  stype   w;     /* weight */
  stype   m;     /* number of choices */
  stype   x;     /* solution variable (was int *x into the caller's array) */
  stype   g;     /* LBP: count in the greedy solution of findbreak */
  int32_t id;    /* LBP: index in the caller's array */
} item;

/* i-stack */
typedef struct {
  item  *f;
  item  *l;
} interval;

/* state in dynamic programming */
typedef struct pv {
  stype psum;
  stype wsum;
  vtype vect;    /* K-best mode: history node */
} state;

/* set of states */
typedef struct pset {
  ntype       size;  /* set size                 */
  state       *fset; /* first element in set     */
  state       *lset; /* last element in set      */
} stateset;

/* reference structure */
typedef struct {
  item  *i;          /* item type changed        */
  stype no;          /* + or - number of items   */
} reftype;

/* solution structure */
typedef struct {
  reftype  list[MAXV];
  ntype    pos;      /* current position in list */
  stype    psum;     /* profit sum of solution   */
  stype    wsum;     /* weight sum of solution   */
  vtype    vect;     /* optimal solution vector  */
  item     *a;       /* start of optimal core    */
  item     *b;       /* end of optimal core      */
} solstrct;

/* K-best history node: count delta of one item type, parent node */
typedef struct { int32_t id; uint32_t parent; stype delta; } knode;
typedef struct { stype psum, wsum; uint32_t node; } kentry;
typedef struct { stype key; stype j; size_t idx; } hentry;

struct bouknap_workspace {
  int32_t   n_max;
  item     *items;
  interval *intv;   size_t icap;
  state    *buf[2]; size_t bcap[2]; int cur;
  /* K-best */
  knode    *nodes;  size_t nnodes, nodecap, gcnext;
  uint8_t  *mark;   uint32_t *remap; size_t markcap;
  kentry   *kb;     int32_t kcnt, kcap;
  stype    *topk;   int32_t topkcap;
  stype    *basex;
  hentry   *heap;   size_t hcap;
  size_t    membudget;
  boolean   memstop;
  boolean   kmode_call;   /* this call runs in K-best mode */
  /* split */
  combo_workspace *cws; int32_t cws_n;
  combo_item *sitems; int32_t *sown; stype *smult; size_t scap;
  btype    *skbx;
  /* incumbent callback */
  bouknap_incumbent_cb cb; void *cbctx;
  btype    *hx;   const bouknap_problem *hP;
  /* per call */
  jmp_buf   jb;
  uint64_t  statecount, max_nodes;
  double    deadline;
  boolean   limit_hit;
  bouknap_stats st;
};

typedef struct { /* all problem information */
  ntype    n;               /* number of items         */
  item     *fitem;          /* first item in problem   */
  item     *litem;          /* last item in problem    */
  item     *ftouch;         /* first item considered for reduction */
  item     *ltouch;         /* last item considered for reduction */
  item     *s;              /* current core is [s,t]   */
  item     *t;              /*                         */
  item     *b;              /* break item              */
  item     *fpart;          /* first item returned by partial sort */
  item     *lpart;          /* last item returned by partial sort */
  stype    wfpart;          /* weight sum up to fpart  */
  item     *fsort;          /* first sorted item       */
  item     *lsort;          /* last sorted item        */
  stype    wfsort;          /* weight sum up to fsort  */
  stype    c;               /* current capacity        */
  stype    cstar;           /* origianl capacity       */
  stype    z;               /* current solution        */
  stype    zstar;           /* optimal solution        */
  stype    zwsum;           /* weight sum of zstar     */
  stype    ps, ws, pt, wt;  /* items for deriving bounds */

  solstrct sol;             /* current solution        */
  solstrct optsol;          /* optimal solution        */

  stype    dantzig;         /* dantzig upper bound     */
  stype    ub;              /* global upper bound      */
  stype    psumb;           /* profit sum up to b      */
  stype    wsumb;           /* weight sum up to b      */
  boolean  firsttime;       /* used for restoring x    */
  boolean  welldef;         /* is x welldefined        */
  stateset  d;              /* set of partial vectors  */
  interval *intv1, *intv2;
  interval *intv1b, *intv2b;

  /* LBP */
  bouknap_workspace *wsp;
  item     medr;            /* median()'s result (was static) */
  boolean  kmode;
  int32_t  K;
  stype    klb;             /* K-best: report only solutions with value > klb (relative) */
  boolean  atstart, atend;  /* K-best: no left / right item types remain */
  boolean  improved;        /* an improving solution was recorded in this round */
} allinfo;


/* ======================================================================
                                  errors, memory, time
   ====================================================================== */

static void bug(void) { abort(); }

static void *grow(bouknap_workspace *ws, void *p, size_t *cap, size_t need, size_t sz)
{
  size_t nc;
  void *q;
  if (*cap >= need) return p;
  nc = MAX(need, 2 * *cap);
  q = realloc(p, nc * sz);
  if (q == NULL) longjmp(ws->jb, KS_NOMEM);
  *cap = nc;
  return q;
}

/* LBP: state buffers of the plain mode under the memory budget */
static state *growstates(bouknap_workspace *ws, int o, size_t need)
{
  if (ws->bcap[o] < need && !ws->kmode_call) {
    size_t nb = MAX(need, 2 * ws->bcap[o]);
    size_t b = (ws->bcap[0] + ws->bcap[1] + nb) * sizeof(state);   /* realloc: old + new */
    if (b > ws->membudget) { ws->memstop = TRUE; ws->st.memstop = 1; longjmp(ws->jb, KS_LIMIT); }
  }
  return grow(ws, ws->buf[o], &ws->bcap[o], need, sizeof(state));
}

static double now(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}


/* ======================================================================
				  findvect
   ====================================================================== */

static state * findvect(stype ws, state *f, state *l)
{
  /* find vector i, so that i->wsum <= ws < (i+1)->wsum */
  state *m;

  /* a set should always have at least one vector */
  if (f > l) bug(); /* findvect: empty set */
  if (f->wsum >  ws) return NULL;
  if (l->wsum <= ws) return l;

  while (l - f > SYNC) {
    m = f + (l - f) / 2;
    if (m->wsum > ws) { l = m-1; } else { f = m; }
  }
  while (l->wsum > ws) l--;
  return l;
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
  interval *pos = NULL;
  switch (side) {
    case LEFT : if (a->intv1 == a->intv1b) bug();
		(a->intv1)--; pos = a->intv1; break;
    case RIGHT: if (a->intv2 == a->intv2b) bug();
		(a->intv2)++; pos = a->intv2; break;
  }
  *f = pos->f; *l = pos->l;
}


/* ======================================================================
				improvesolution
   ====================================================================== */

static void improvesolution(allinfo *a, state *v)
{
  if (v->wsum  > a->c) bug(); /* wrong improvesoluton */
  if (v->psum <= a->z) bug(); /* not improved solution */

  a->z      = v->psum;
  a->zwsum  = v->wsum;
  a->optsol = a->sol;

  a->optsol.psum = v->psum;
  a->optsol.wsum = v->wsum;
  a->optsol.vect = v->vect;
  a->optsol.a    = a->s;
  a->optsol.b    = a->t;
  a->improved    = TRUE;
}


/* ======================================================================
				  definesol
   ====================================================================== */

static void definesol(allinfo *a)
{
  item *f, *l, *i;
  stype m;
  vtype j;
  stype psum, wsum;
  int k;


  if (a->firsttime) {
    a->zstar = a->z + a->psumb;
    a->firsttime = FALSE;
  }

  psum = a->optsol.psum;
  wsum = a->optsol.wsum;
  f    = a->optsol.a;
  l    = a->optsol.b;
  if (a->optsol.a > a->optsol.b) bug(); /* no solution found */

  /* find solution vector */
  for (k = 0; k != MAXV; k++) {
    j = a->optsol.vect & ((vtype) 1 << k);
    i = a->optsol.list[k].i;
    m = a->optsol.list[k].no;
    if (i == NULL) continue;
    if (i < a->b) { if (i > f) f = i; } else { if (i < l) l = i; }
    if (j) {
      psum -= i->p * m;
      wsum -= i->w * m;
      i->x += m;
    }
  }
  a->welldef = (psum == 0) && (wsum == 0);

  /* prepare for next round */
  if (!a->welldef) {
    /* LBP: f = optsol.a / l = optsol.b are the core bounds at the time
       of the improvement, i.e. the next items to be processed; they can be
       fitem-1 / litem+1, and the next round would then read outside the
       item array (expandcore: a->s->p). Clamp to the array. */
    if (f < a->fitem) f = a->fitem;
    if (l > a->litem) l = a->litem;
    a->fsort = f; /* We cannot add/subtract one, since */
    a->lsort = l; /* fractions of item f may be neded  */

    /* LBP: an item type is merged as several binary chunks; a boundary
       item (f or l) may have some chunks among the 64 recorded changes
       (already applied to x above) and others among the older ones that the
       next round must recover. The next round must not change it by more
       copies than remain: left of b (baseline m) at most x copies can be
       removed, from b on (baseline 0) at most m - x added. Without this the
       next round can find a different combination with the same profit and
       weight sums and produce x < 0 or x > m (observed: knapPI_5_10000_10^5 #1
       with bounds m in [1,10], x = -3, sum p x = z + 75). */
    for (i = f; i <= l; i++) i->m = (i < a->b) ? i->x : i->m - i->x;
    a->intv1 = a->intv1b;
    a->intv2 = a->intv2b;

    a->c  = wsum;
    a->z  = psum - 1;
    a->ub = psum;

    /* make empty solution, if not found (should not occur) */
    a->optsol.vect = 0;
    a->optsol.a    = a->b;
    a->optsol.b    = a->b-1;
  }
}


/* ======================================================================
				median
   ====================================================================== */

static item *median(allinfo *a, item *f1, item *l1, ntype s)
{
  /* Find median r of items [f1, f1+s, f1+2s, ... l1], */
  /* and ensure the ordering f1 >= r >= l1.            */
  stype mp, mw;
  item *i, *j;
  item *f, *l, *k, *m, *q;
  ntype n, d;
  item *r = &a->medr;

  n = (l1 - f1) / s;              /* number of values      */
  f = f1;                         /* calculated first item */
  l = f1 + s * n;                 /* calculated last item  */
  k = l;                          /* saved last item       */
  q = f + s * (n / 2);            /* middle value          */

  for (;;) {
    d = (l - f + s) / s;
    m = f + s * (d / 2);

    if (d > 1) {
      if (DET(f->p, f->w, m->p, m->w) < 0) SWAP(f, m);
      if (d > 2) {
	if (DET(m->p, m->w, l->p, l->w) < 0) {
	  SWAP(m, l);
	  if (DET(f->p, f->w, m->p, m->w) < 0) SWAP(f, m);
	}
      }
    }
    if (d <= 3) { *r = *q; break; }

    r->p = mp = m->p; r->w = mw = m->w; i = f; j = l;
    for (;;) {
      do { i += s; } while (DET(i->p, i->w, mp, mw) > 0);
      do { j -= s; } while (DET(j->p, j->w, mp, mw) < 0);
      if (i > j) break;
      SWAP(i, j);
    }

    if ((j <= q) && (q <= i)) break;
    if (i > q) l = j; else f = i;
  }
  SWAP(k, l1);
  return r;
}


/* ======================================================================
				partsort
   ====================================================================== */

static void partsort(allinfo *a, item *f, item *l, stype ws, int what)
{
  stype mp, mw;
  item *i, *j, *m = f;
  stype wi;
  int d;

  d = l - f + 1;
  if (d < 1) bug(); /* negative interval in partsort */
  if (d > MINMED) {
    m = median(a, f, l, (int) sqrt((double) d));
  } else {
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
  }

  if (d > 3) {
    mp = m->p; mw = m->w; i = f; j = l; wi = ws;
    for (;;) {
      do { wi += i->m * i->w; i++; } while (DET(i->p,i->w,mp,mw) > 0);
      do {                    j--; } while (DET(j->p,j->w,mp,mw) < 0);
      if (i > j) break;
      SWAP(i, j);
    }

    if (wi <= a->cstar) {
      if (what ==  SORTALL) partsort(a, f, i-1, ws, what);
      if (what == PARTIATE) push(a, LEFT, f, i-1);
      partsort(a, i, l, wi, what);
    } else {
      if (what ==  SORTALL) partsort(a, i, l, wi, what);
      if (what == PARTIATE) push(a, RIGHT, i,  l);
      partsort(a, f, i-1, ws, what);
    }
  }

  if ((d <= 3) || (what == SORTALL)) {
    a->fpart  = f;
    a->lpart  = l;
    a->wfpart = ws;
  }
}


/* ======================================================================
				   merge
   ====================================================================== */

/* LBP: the output goes into the other workspace buffer (was palloc'ed
   per call); the input buffer must have room for the sentinel at lset+1. */
static void swapbuffers(allinfo *a, state *k)
{
  bouknap_workspace *ws = a->wsp;
  ws->cur = 1 - ws->cur;
  a->d.fset = ws->buf[ws->cur];
  a->d.lset = k;
  a->d.size = SIZE(&a->d);
  ws->statecount += (uint64_t) a->d.size;
  if ((uint64_t) a->d.size > ws->st.states_max) ws->st.states_max = (uint64_t) a->d.size;
}

static void merge(allinfo *a, item *h, stype no)
{
  bouknap_workspace *ws = a->wsp;
  state *i, *j, *k, *m;
  stype p, w;
  vtype mask0, mask1;
  state *r1, *rm, *d;
  int o;

  if (a->d.size == 0) return;
  p = no * h->p; w = no * h->w;

  /* keep track on solution vector */
  a->sol.pos++;
  if (a->sol.pos == MAXV) a->sol.pos = 0;
  mask1 = ((vtype) 1 << a->sol.pos);
  mask0 = ~mask1;
  a->sol.list[a->sol.pos].i  = h;
  a->sol.list[a->sol.pos].no = no;

  /* initialize limits */
  o = 1 - ws->cur;
  ws->buf[o] = growstates(ws, o, 2 * (size_t) a->d.size + 2);
  d = ws->buf[o];
  r1 = a->d.fset; rm = a->d.lset; k = d; m = rm + 1;
  k->psum = r1->psum - SABS(p) - 1;
  k->wsum = r1->wsum + SABS(p) + 1;
  m->wsum = rm->wsum + SABS(w) + 1;

  for (i = r1, j = r1; (i != m) || (j != m); ) {
    if (i->wsum <= j->wsum + w) {
      if (i->psum > k->psum) {
	if (i->wsum > k->wsum) k++;
	k->psum = i->psum; k->wsum = i->wsum;
	k->vect = i->vect & mask0;
      }
      i++;
    } else {
      if (j->psum + p > k->psum) {
	if (j->wsum + w > k->wsum) k++;
	k->psum = j->psum + p; k->wsum = j->wsum + w;
	k->vect = j->vect | mask1;
      }
      j++;
    }
  }

  swapbuffers(a, k);
  /* the next merge writes its sentinel at lset+1 of this buffer */
  ws->buf[ws->cur] = growstates(ws, ws->cur, (size_t) a->d.size + 1);
  a->d.fset = ws->buf[ws->cur]; a->d.lset = a->d.fset + a->d.size - 1;
}


/* ======================================================================
				  multiply
   ====================================================================== */

static void multiply(allinfo *a, item *h, stype x, int side)
{
  stype k;

  if (a->d.size == 0) return;
  for (k = 1; x != 0; k += k) {
    if (k > x) k = x;
    merge(a, h, (side == LEFT ? -k : k));
    x -= k;
  }
  a->wsp->st.coresize++;
}


/* ======================================================================
			     K-best support
   ====================================================================== */

static uint32_t newnode(allinfo *a, int32_t id, stype delta, uint32_t parent)
{
  bouknap_workspace *ws = a->wsp;
  if (ws->nnodes >= (size_t) UINT32_MAX) longjmp(ws->jb, KS_NOMEM);
  ws->nodes = grow(ws, ws->nodes, &ws->nodecap, ws->nnodes + 1, sizeof(knode));
  ws->nodes[ws->nnodes].id = id;
  ws->nodes[ws->nnodes].delta = delta;
  ws->nodes[ws->nnodes].parent = parent;
  return (uint32_t) ws->nnodes++;
}

static void gcmark(bouknap_workspace *ws, uint32_t v)
{
  while (!ws->mark[v]) { ws->mark[v] = 1; v = ws->nodes[v].parent; }
}

static void gcnodes(allinfo *a)
{
  bouknap_workspace *ws = a->wsp;
  state *i;
  size_t v, nw = 0;
  int32_t r;
  uint32_t *rp;
  if (ws->nnodes < ws->gcnext) return;
  ws->mark = grow(ws, ws->mark, &ws->markcap, ws->nnodes, sizeof(uint8_t));
  rp = realloc(ws->remap, ws->nnodes * sizeof(uint32_t));
  if (rp == NULL) longjmp(ws->jb, KS_NOMEM);
  ws->remap = rp;
  memset(ws->mark, 0, ws->nnodes);
  ws->mark[0] = 1;
  for (i = a->d.fset; a->d.size > 0 && i <= a->d.lset; i++) gcmark(ws, (uint32_t) i->vect);
  for (r = 0; r < ws->kcnt; r++) gcmark(ws, ws->kb[r].node);
  for (v = 0; v < ws->nnodes; v++) {
    if (!ws->mark[v]) continue;
    ws->remap[v] = (uint32_t) nw;
    ws->nodes[nw] = ws->nodes[v];
    ws->nodes[nw].parent = v == 0 ? 0 : ws->remap[ws->nodes[v].parent];
    nw++;
  }
  for (i = a->d.fset; a->d.size > 0 && i <= a->d.lset; i++) i->vect = ws->remap[i->vect];
  for (r = 0; r < ws->kcnt; r++) ws->kb[r].node = ws->remap[ws->kb[r].node];
  ws->nnodes = nw;
  ws->gcnext = MAX(2 * nw, (size_t) 1 << 20);
}

static void topk_insert(stype *t, int32_t *cnt, int32_t K, stype v)
{
  int32_t j;
  if (*cnt == K) { if (v <= t[K-1]) return; j = K-1; }
  else j = (*cnt)++;
  while (j > 0 && t[j-1] < v) { t[j] = t[j-1]; j--; }
  t[j] = v;
}

static void koffer(allinfo *a, state *s)
{
  bouknap_workspace *ws = a->wsp;
  int32_t j;
  if (s->psum <= a->klb) return;
  if (ws->kcnt == a->K) {
    if (s->psum <= ws->kb[a->K-1].psum) return;
    j = a->K-1;
  } else j = ws->kcnt++;
  while (j > 0 && ws->kb[j-1].psum < s->psum) { ws->kb[j] = ws->kb[j-1]; j--; }
  ws->kb[j].psum = s->psum; ws->kb[j].wsum = s->wsum; ws->kb[j].node = (uint32_t) s->vect;
}

/* bytes the K-best mode would hold after a group merge producing up to
   'out' states (both buffers, history nodes, GC arrays, heap) */
static size_t kmemory(allinfo *a, size_t out, size_t x)
{
  bouknap_workspace *ws = a->wsp;
  size_t b = 0, nn = ws->nnodes + out;
  b += ws->bcap[ws->cur] * sizeof(state);
  b += MAX(out + 1, ws->bcap[1 - ws->cur]) * sizeof(state);
  b += MAX(nn, ws->nodecap) * sizeof(knode);
  b += MAX(nn, ws->markcap) * (sizeof(uint8_t) + sizeof(uint32_t));
  b += (x + 1) * sizeof(hentry);
  return b;
}

static void heap_down(hentry *h, size_t n, size_t i)
{
  for (;;) {
    size_t l = 2 * i + 1, r = l + 1, s = i;
    if (l < n && (h[l].key < h[s].key || (h[l].key == h[s].key && h[l].j < h[s].j))) s = l;
    if (r < n && (h[r].key < h[s].key || (h[r].key == h[s].key && h[r].j < h[s].j))) s = r;
    if (s == i) return;
    { hentry t = h[i]; h[i] = h[s]; h[s] = t; }
    i = s;
  }
}

/* group merge: every state combined with j = 0..x copies of item type h
   (side RIGHT: +j copies, LEFT: -j copies), in non-decreasing weight; a
   candidate is dropped only if K kept states of weight <= its weight have
   profit >= its profit (K-dominance) */
static void multiply_k(allinfo *a, item *h, stype x, int side)
{
  bouknap_workspace *ws = a->wsp;
  stype sp, sw, P, W;
  size_t n = (size_t) a->d.size, hn, k = 0, j;
  int32_t cnt = 0, K = a->K;
  state *in;
  int o;

  if (n == 0 || x <= 0 || ws->memstop) return;
  if (kmemory(a, n * ((size_t) x + 1), (size_t) x) > ws->membudget) { ws->memstop = TRUE; return; }
  gcnodes(a);
  sp = side == RIGHT ? h->p : -h->p;
  sw = side == RIGHT ? h->w : -h->w;
  ws->heap = grow(ws, ws->heap, &ws->hcap, (size_t) x + 1, sizeof(hentry));
  in = a->d.fset;
  /* stream j starts at state 0 */
  for (j = 0; j <= (size_t) x; j++) {
    ws->heap[j].j = (stype) j; ws->heap[j].idx = 0;
    ws->heap[j].key = in[0].wsum + (stype) j * sw;
  }
  hn = (size_t) x + 1;
  for (j = hn / 2; j-- > 0; ) heap_down(ws->heap, hn, j);
  o = 1 - ws->cur;
  while (hn > 0) {
    hentry *t = &ws->heap[0];
    state *s = &in[t->idx];
    uint32_t node;
    W = s->wsum + t->j * sw;
    P = s->psum + t->j * sp;
    if (!(cnt == K && ws->topk[K-1] >= P)) {
      node = (uint32_t) s->vect;
      if (t->j != 0) node = newnode(a, h->id, side == RIGHT ? t->j : -t->j, node);
      ws->buf[o] = growstates(ws, o, k + 2);
      ws->buf[o][k].psum = P; ws->buf[o][k].wsum = W; ws->buf[o][k].vect = node; k++;
      topk_insert(ws->topk, &cnt, K, P);
    }
    if (++t->idx < n) { t->key = in[t->idx].wsum + t->j * sw; }
    else { ws->heap[0] = ws->heap[--hn]; }
    if (hn > 0) heap_down(ws->heap, hn, 0);
  }
  if (k == 0) bug();
  swapbuffers(a, ws->buf[o] + k - 1);
  ws->buf[ws->cur] = growstates(ws, ws->cur, (size_t) a->d.size + 1);
  a->d.fset = ws->buf[ws->cur]; a->d.lset = a->d.fset + a->d.size - 1;
  ws->st.coresize++;
}


/* =========================================================================
				   simpreduce
   ========================================================================= */

static void simpreduce(int side, item **f, item **l, allinfo *a)
{
  item *i, *j, *k;
  stype pb, wb;
  prod q, r;

  if (a->d.size == 0) { *f = *l+1; return; }
  if (*l < *f) return;

  pb = a->b->p; wb = a->b->w;
  q = DET(a->z+1, a->c, pb, wb);
  r = -DET(a->z+1-a->psumb, a->c-a->wsumb, pb, wb);
  i = *f; j = *l;
  if (side == LEFT) {
    k = a->fsort - 1;
    while (i != j+1) {
      if (DET(j->p, j->w, pb, wb) > r) {
	SWAP(i, j); i++;       /* not feasible */
	a->wsp->st.simpreduced++;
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
	a->wsp->st.simpreduced++;
      } else {
        SWAP(i, k); i++; k++;  /* feasible */
      }
    }
    *f = a->lsort + 1; *l = k - 1;
  }
}


/* ======================================================================
				  tighten
   ====================================================================== */

static stype tighten(allinfo *a, item *i, int side)
{
  state *j, *m;
  stype p, w, z, c;
  prod d, h, mx;

  a->wsp->st.pitested += i->m;
  if (a->d.size == 0) {
    mx = 0;
  } else {
    if (side == RIGHT) {
      p = a->ps; w = a->ws;
      d = -DET(i->p, i->w, p, w); if (d == 0) return i->m;
      z = a->z + 1; c = a->c; mx = (c - a->d.fset->wsum) / i->w;
      if (mx >= i->m) return i->m;
      for (j = a->d.fset, m = a->d.lset + 1; j != m; j++) {
        h = DET(j->psum - z, j->wsum - c, p, w) / d;
        if (h > mx) { mx = h; if (mx >= i->m) return i->m; }
      }
    } else {
      p = a->pt; w = a->wt;
      d = DET(i->p, i->w, p, w); if (d == 0) return i->m;
      z = a->z + 1; c = a->c; mx = (a->d.lset->wsum - c) / i->w;
      if (mx >= i->m) return i->m;
      for (j = a->d.lset, m = a->d.fset - 1; j != m; j--) {
        h = DET(j->psum - z, j->wsum - c, p, w) / d;
        if (h > mx) { mx = h; if (mx >= i->m) return i->m; }
      }
    }
  }
  if (mx < 0) mx = 0;
  a->wsp->st.pikill += i->m - (stype) mx;
  if (mx == 0) a->wsp->st.pireduced++;
  return (stype) mx;
}


/* ======================================================================
				  reduceset
   ====================================================================== */

/* LBP: core expansion factored out of reduceset (unchanged logic) */
static void expandcore(allinfo *a, stype *ps, stype *ws, stype *pt, stype *wt)
{
  item *f, *l;

  a->atstart = FALSE; a->atend = FALSE;
  /* expand core, and choose ps, ws */
  if (a->s < a->fsort) {
    if (a->intv1 == a->intv1b) {
      *ps = PMAX; *ws = WMAX; a->atstart = TRUE;
    } else {
      pop(a, LEFT, &f, &l);
      if (f < a->ftouch) a->ftouch = f;
      *ps = f->p; *ws = f->w; /* default: choose item at random */
      simpreduce(LEFT, &f, &l, a);
      if (f != l+1) {
	partsort(a, f, l, 0, SORTALL); a->fsort = f;
	*ps = a->s->p; *ws = a->s->w;
      }
    }
  } else {
    *ps = a->s->p; *ws = a->s->w;
  }

  /* expand core, and choose pt, wt */
  if (a->t > a->lsort) {
    if (a->intv2 == a->intv2b) {
      *pt = PMIN; *wt = WMIN; a->atend = TRUE;
    } else {
      pop(a, RIGHT, &f, &l);
      if (l > a->ltouch) a->ltouch = l;
      *pt = l->p; *wt = l->w; /* default: choose item at random */
      simpreduce(RIGHT, &f, &l, a);
      if (f <= l) {
	partsort(a, f, l, 0, SORTALL); a->lsort = l;
	*pt = a->t->p; *wt = a->t->w;
      }
    }
  } else {
    *pt = a->t->p; *wt = a->t->w;
  }
}

static void reduceset(allinfo *a)
{
  state *i, *m, *k;
  stype ps, ws, pt, wt;
  prod r;
  stype z, c;
  state *r1, *rm, *v;

  if (a->d.size == 0) return;

  /* initialize limits */
  r1 = a->d.fset; rm = a->d.lset;
  v  = findvect(a->c, r1, rm);
  if (v == NULL) v = r1 - 1; /* all states infeasible */
  else { if (v->psum > a->z) improvesolution(a, v); }

  c  = a->c; z  = a->z + 1; k  = a->d.fset - 1;

  expandcore(a, &ps, &ws, &pt, &wt);

  /* now do the reduction */
  r = DET(z, c, pt, wt);
  for (i = r1, m = v+1; i != m; i++) {
    if (DET(i->psum, i->wsum, pt, wt) >= r) { k++; *k = *i; }
  }

  r = DET(z, c, ps, ws);
  for (i = v+1, m = rm+1; i != m; i++) {
    if (DET(i->psum, i->wsum, ps, ws) >= r) { k++; *k = *i; }
  }

  a->ps = ps; a->ws = ws;
  a->pt = pt; a->wt = wt;
  a->d.lset = k;
  a->d.size = SIZE(&a->d);
}

/* K-best version (see combo.c reduceset_k): threshold z = K-th best value of
   (recorded) U (live feasible); feasible states are offered to the K-best
   list when they leave the set; with no right item types left, a feasible
   state is kept while its value exceeds z and left item types remain. */
static void reduceset_k(allinfo *a)
{
  bouknap_workspace *ws = a->wsp;
  state *i, *k, *r1, *rm;
  stype ps, wsv, pt, wt, c, z, P;
  prod rl, rr;
  boolean keep;
  int32_t cnt = 0, K = a->K, ia, ib, n;

  if (a->d.size == 0) return;
  r1 = a->d.fset; rm = a->d.lset; c = a->c;
  for (i = r1; i <= rm && i->wsum <= c; i++) topk_insert(ws->topk, &cnt, K, i->psum);
  ia = 0; ib = 0; n = 0; P = a->klb;
  while (n < K && (ia < ws->kcnt || ib < cnt)) {
    if (ib >= cnt || (ia < ws->kcnt && ws->kb[ia].psum >= ws->topk[ib])) P = ws->kb[ia++].psum;
    else P = ws->topk[ib++];
    n++;
  }
  a->z = (n == K && P > a->klb) ? P : a->klb;

  expandcore(a, &ps, &wsv, &pt, &wt);

  z = a->z + 1; k = r1 - 1;
  rl = DET(z, c, ps, wsv); rr = DET(z, c, pt, wt);
  for (i = r1; i <= rm; i++) {
    if (i->wsum > c) {
      keep = !a->atstart && DET(i->psum, i->wsum, ps, wsv) >= rl;
    } else {
      if (!a->atend) keep = DET(i->psum, i->wsum, pt, wt) >= rr;
      else           keep = !a->atstart && i->psum >= z;
      if (!keep) koffer(a, i);
    }
    if (keep) { k++; *k = *i; }
  }
  a->ps = ps; a->ws = wsv; a->pt = pt; a->wt = wt;
  a->d.lset = k;
  a->d.size = SIZE(&a->d);
}


/* ======================================================================
				  initfirst
   ====================================================================== */

static void initfirst(allinfo *a, stype ps, stype ws)
{
  bouknap_workspace *wsp = a->wsp;
  vtype i;
  state *k;

  wsp->buf[wsp->cur] = growstates(wsp, wsp->cur, 2);
  a->d.size  = 1;
  a->d.fset  = wsp->buf[wsp->cur]; /* reserve one at end */
  a->d.lset  = a->d.fset;

  /* profit and weight is calculated relatively to psumb, wsumb */
  k = a->d.fset;
  k->psum   = ps;
  k->wsum   = ws;
  k->vect   = 0;

  /* initialize emty solution structure */
  for (i = 0; i != MAXV; i++) a->sol.list[i].i = NULL;
  a->sol.pos = MAXV-1;
  a->optsol.a = a->b;
  a->optsol.b = a->b-1;
  a->improved = FALSE;
}


/* ======================================================================
				findbreak
   ====================================================================== */

static void findbreak(allinfo *a)
{
  item *i, *m;
  stype psum, wsum, c;
  stype x;

  psum = 0; wsum = 0; c = a->cstar;
  for (i = a->fitem; wsum <= c; i++) {
    i->x   = i->m;
    psum   += i->p * i->m;
    wsum   += i->w * i->m;
  }
  i--; /* we went one step too far */
  psum -= i->p * i->m;
  wsum -= i->w * i->m;

  a->fsort   = a->fpart;
  a->lsort   = a->lpart;
  a->ftouch  = a->fpart;
  a->ltouch  = a->lpart;
  a->b       = i;
  a->psumb   = psum;
  a->wsumb   = wsum;
  a->dantzig = (stype) (((prod) (c - wsum) * i->p) / i->w);

  /* find greedy lower bound */
  for (i = a->fitem; i < a->b; i++) i->g = i->m;
  for (i = a->b, m = a->litem; i <= m; i++) {
    i->x = 0; i->g = 0;
    if (wsum + i->w <= c) {
      x = (c - wsum) / i->w;
      if (x > i->m) x = i->m;
      psum += i->p * x;
      wsum += i->w * x;
      i->g = x;
    }
  }

  a->z       = psum - 1 - a->psumb;
  a->zstar   = -1;
  a->c       = a->cstar - a->wsumb;
}


/* ======================================================================
				bouknap (core)
   ====================================================================== */

static boolean limit_reached(bouknap_workspace *ws)
{
  if ((ws->max_nodes && ws->statecount >= ws->max_nodes) ||
      (ws->deadline > 0 && now() >= ws->deadline) || ws->memstop) {
    ws->limit_hit = TRUE;
    return TRUE;
  }
  return FALSE;
}

/* Solves the reduced problem [f, l] (every item fits alone, m capped,
   Σ m w > c). lb, ub relative to 0 (absolute values of this sub-problem).
   Classical mode: x counts in the items; returns z (>= lb) and *improved.
   K-best mode: fills ws->kb (values relative to psumb, stored in *psumb). */
static stype bouknap_core(bouknap_workspace *ws, item *f, item *l, stype c,
                          stype lb, stype ub, int32_t K, stype klb,
                          boolean *improved, stype *psumb_out)
{
  allinfo a;
  stype y;
  ntype n = (ntype) (l - f + 1);
  item *i;

  memset(&a, 0, sizeof(a));
  a.wsp = ws;
  a.kmode = (K >= 2);
  a.K = K;
  ws->intv = grow(ws, ws->intv, &ws->icap, (size_t) n + 4, sizeof(interval));
  a.fitem = f; a.litem = l;
  a.n = n;
  a.cstar = c;
  a.intv1 = a.intv1b = &ws->intv[0];
  a.intv2 = a.intv2b = &ws->intv[n + 3];
  a.fsort = a.litem; a.lsort = a.fitem;
  partsort(&a, a.fitem, a.litem, 0, PARTIATE);
  findbreak(&a);

  a.ub = a.dantzig;
  if (ub > 0) a.ub = MIN(a.ub, MAX(ub - a.psumb, 0));
  if (lb > 0 && lb - a.psumb > a.z) a.z = lb - a.psumb;
  a.firsttime = TRUE;
  *psumb_out = a.psumb;

  if (a.kmode) {
    a.klb = klb - a.psumb;
    for (i = a.fitem; i <= a.litem; i++) if (i->id >= 0) ws->basex[i->id] = (i < a.b) ? i->m : 0;
    ws->nnodes = 0; ws->kcnt = 0; ws->gcnext = (size_t) 1 << 20;
    newnode(&a, -1, 0, 0);
    a.s = a.b-1; a.t = a.b;
    initfirst(&a, 0, 0);
    a.z = a.klb;
    reduceset_k(&a);
    while ((a.d.size > 0) && (a.z < a.ub)) {
      if (limit_reached(ws)) break;
      if (a.t <= a.lsort) {
	y = tighten(&a, a.t, RIGHT);
	if (y != 0) multiply_k(&a, a.t, y, RIGHT);
	(a.t)++;
      }
      reduceset_k(&a);
      if (a.s >= a.fsort) {
	y = tighten(&a, a.s, LEFT);
	if (y != 0) multiply_k(&a, a.s, y, LEFT);
	(a.s)--;
      }
      reduceset_k(&a);
    }
    { state *s;
      for (s = a.d.fset; a.d.size > 0 && s <= a.d.lset; s++) if (s->wsum <= a.c) koffer(&a, s); }
    *improved = ws->kcnt > 0;
    return 0;
  }

  for (;;) {
    ws->st.rounds++;

    a.s = a.b-1;
    a.t = a.b;
    initfirst(&a, 0, 0);
    reduceset(&a);

    while ((a.d.size > 0) && (a.z < a.ub)) {
      if (limit_reached(ws)) break;
      if (a.t <= a.lsort) {
	y = tighten(&a, a.t, RIGHT);
	if (y != 0) multiply(&a, a.t, y, RIGHT);
	(a.t)++;
      }
      reduceset(&a);
      if (a.s >= a.fsort) {
	y = tighten(&a, a.s, LEFT);
	if (y != 0) multiply(&a, a.s, y, LEFT);
	(a.s)--;
      }
      reduceset(&a);
    }

    if (!a.improved) {
      /* no state improved z: in the first round there is no solution better
         than max(lb, greedy - 1) unless a limit stopped the search */
      if (a.firsttime && !ws->limit_hit) { *improved = FALSE; return a.z + a.psumb; }
      if (ws->limit_hit) break;
      bug(); /* a reconstruction round must find the solution */
    }
    definesol(&a);
    if (a.welldef) { *improved = TRUE; return a.zstar; }
    if (ws->limit_hit) break;
  }
  /* limit reached: return the greedy solution (a valid lower bound) */
  { stype z = 0;
    for (i = a.fitem; i <= a.litem; i++) { i->x = i->g; z += i->p * i->g; }
    *improved = TRUE;
    return z; }
}


/* ======================================================================
				public API
   ====================================================================== */

bouknap_workspace *KS_SYM(bouknap_workspace_alloc)(int32_t n_max, itype c_max)
{
  bouknap_workspace *ws;
  (void) c_max;
  if (n_max < 0) return NULL;
  ws = calloc(1, sizeof(*ws));
  if (ws == NULL) return NULL;
  ws->n_max = n_max;
  ws->membudget = BOUKNAP_DEFAULT_MEMBUDGET;
  ws->items = malloc(((size_t) n_max + 2) * sizeof(item));
  ws->basex = malloc(((size_t) n_max + 1) * sizeof(stype));
  if (!ws->items || !ws->basex) { KS_SYM(bouknap_workspace_free)(ws); return NULL; }
  return ws;
}

void KS_SYM(bouknap_workspace_set_membudget)(bouknap_workspace *ws, size_t bytes)
{
  if (ws) ws->membudget = bytes > 0 ? bytes : BOUKNAP_DEFAULT_MEMBUDGET;
}

void KS_SYM(bouknap_workspace_free)(bouknap_workspace *ws)
{
  if (ws == NULL) return;
  free(ws->items); free(ws->intv); free(ws->buf[0]); free(ws->buf[1]);
  free(ws->nodes); free(ws->mark); free(ws->remap); free(ws->kb); free(ws->topk);
  free(ws->basex); free(ws->heap);
  if (ws->cws) KS_SYM(combo_workspace_free)(ws->cws);
  free(ws->sitems); free(ws->sown); free(ws->smult); free(ws->skbx);
  free(ws->hx);
  free(ws);
}

void KS_SYM(bouknap_workspace_set_incumbent_cb)(bouknap_workspace *ws, bouknap_incumbent_cb cb, void *ctx)
{
  if (ws) { ws->cb = cb; ws->cbctx = ctx; }
}

/* combo incumbent of the split instance -> count vector over the types */
static void split_harvest(void *ctx, const int32_t *ids, int32_t nids, stype z)
{
  bouknap_workspace *ws = (bouknap_workspace *) ctx;
  const bouknap_problem *P = ws->hP;
  int32_t j;
  for (j = 0; j < P->n; j++) ws->hx[j] = P->items[j].x;    /* fixed items (prepare) */
  for (j = 0; j < nids; j++) ws->hx[ws->sown[ids[j]]] = (btype) (ws->hx[ws->sown[ids[j]]] + ws->smult[ids[j]]);
  ws->cb(ws->cbctx, ws->hx, z);
}

/* shared entry checks and pre-processing; returns KS_OK or an error status.
   Fills ws->items[0..*m-1] with the reduced items, *z0 with the value of the
   fixed (zero-weight) items, and sets x of fixed / excluded items. */
static ks_status prepare(const bouknap_problem *P, bouknap_workspace *ws, stype lb, stype ub,
                         int32_t kbest, btype *kb_x, stype *kb_z, int32_t *mcount, stype *z0,
                         prod *sumw)
{
  int32_t n, j, m = 0;
  bouknap_item *it;
  stype c;
  prod sw = 0, sp = 0, maxw = 0, maxp = 0, zz = 0;
  if (P == NULL || ws == NULL || P->n < 0 || P->n > ws->n_max || P->c < 0 ||
      (P->n > 0 && P->items == NULL) || kbest < 0 ||
      (kbest > 0 && (kb_x == NULL || kb_z == NULL)) || lb < 0 || ub < 0) return KS_BADINPUT;
  n = P->n; it = P->items; c = (stype) P->c;
  for (j = 0; j < n; j++) if (it[j].w < 0) return KS_BADINPUT;
  for (j = 0; j < n; j++) {
    stype mm = it[j].m;
    it[j].x = 0;
    if (it[j].p <= 0 || mm <= 0 || (stype) it[j].w > c) continue;
    if (it[j].w == 0) { it[j].x = (btype) mm; zz += (prod) it[j].p * mm; continue; }
    if (mm > c / (stype) it[j].w) mm = c / (stype) it[j].w;
    sw += (prod) mm * it[j].w; sp += (prod) mm * it[j].p;
    if (it[j].w > maxw) maxw = it[j].w;
    if (it[j].p > maxp) maxp = it[j].p;
    ws->items[m].p = it[j].p; ws->items[m].w = it[j].w; ws->items[m].m = mm;
    ws->items[m].x = 0; ws->items[m].g = 0; ws->items[m].id = j; m++;
  }
  if (sp + zz > ((prod) 1 << 62) || sw > ((prod) 1 << 62) || maxp * maxw > (prod) KS_STYPE_MAX)
    return KS_OVERFLOW;
  *mcount = m; *z0 = (stype) zz; *sumw = sw;
  return KS_OK;
}

static ks_status finish(bouknap_result *res, ks_status st) { res->status = st; return st; }

ks_status KS_SYM(bouknap_solve)(const bouknap_problem *P, bouknap_workspace *ws,
                                stype lb, stype ub, boolean relx,
                                int32_t kbest, btype *kb_x, stype *kb_z,
                                const ks_limits *lim, bouknap_result *res)
{
  int32_t n, j, r, m = 0, mt;
  bouknap_item *it;
  stype c, z0 = 0, z, psumb = 0;
  prod sumw = 0;
  item *f;
  boolean improved = FALSE;
  ks_status st;
  volatile int jmpst;

  (void) relx;
  if (res == NULL) return KS_BADINPUT;
  memset(res, 0, sizeof(*res));
  st = prepare(P, ws, lb, ub, kbest, kb_x, kb_z, &m, &z0, &sumw);
  if (st != KS_OK) return finish(res, st);
  n = P->n; it = P->items; c = (stype) P->c; f = ws->items;

  memset(&ws->st, 0, sizeof(ws->st));
  ws->statecount = 0; ws->limit_hit = FALSE; ws->memstop = FALSE; ws->cur = 0;
  ws->kmode_call = kbest >= 2;
  ws->max_nodes = lim ? lim->max_nodes : 0;
  ws->deadline = (lim && lim->max_seconds > 0) ? now() + lim->max_seconds : 0;
  if (kbest >= 2) {
    if (ws->kcap < kbest) {
      kentry *kb = realloc(ws->kb, (size_t) kbest * sizeof(kentry));
      if (kb == NULL) return finish(res, KS_NOMEM);
      ws->kb = kb; ws->kcap = kbest;
    }
    if (ws->topkcap < kbest) {
      stype *t = realloc(ws->topk, (size_t) kbest * sizeof(stype));
      if (t == NULL) return finish(res, KS_NOMEM);
      ws->topk = t; ws->topkcap = kbest;
    }
  }

  jmpst = setjmp(ws->jb);
  if (jmpst != 0) {
    for (j = 0; j < n; j++) it[j].x = 0;
    res->nodes = ws->statecount; res->stats = ws->st;
    return finish(res, (ks_status) jmpst);
  }

  if (kbest <= 1) {
    stype lbi = lb > z0 ? lb - z0 : 0;
    stype ubi = ub > 0 ? MAX(ub - z0, 1) : 0;
    if (m == 0) { z = 0; improved = TRUE; }
    else if (sumw <= c) {   /* everything fits */
      z = 0;
      for (j = 0; j < m; j++) { f[j].x = f[j].m; z += f[j].p * f[j].m; }
      improved = TRUE;
    } else {
      z = bouknap_core(ws, f, f + m - 1, c, lbi, ubi, 1, 0, &improved, &psumb);
    }
    res->xvalid = improved && (z > lbi || (lbi == 0 && lb == 0)) && (z0 + z > lb || lb == 0);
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
    stype klb = lb > 0 ? MAX(lb - z0, -1) : -1;
    stype ubi = ub > 0 ? MAX(ub - z0, 1) : 0;
    mt = m;
    ws->kcnt = 0;
    if (m > 0) {
      if (sumw <= c) {   /* dummy break item that never fits */
        f[m].p = 0; f[m].w = c + 1; f[m].m = 1; f[m].x = 0; f[m].g = 0; f[m].id = -1; mt = m + 1;
      }
      bouknap_core(ws, f, f + mt - 1, c, 0, ubi, kbest, klb, &improved, &psumb);
    } else if (0 > klb) {
      ws->kb[0].psum = 0; ws->kb[0].wsum = 0; ws->kb[0].node = 0; ws->kcnt = 1; psumb = 0;
    }
    for (r = 0; r < ws->kcnt; r++) {
      uint32_t v = ws->kb[r].node;
      btype *row = kb_x + (size_t) r * (size_t) n;
      for (j = 0; j < n; j++) row[j] = it[j].x;
      for (j = 0; j < mt; j++) if (f[j].id >= 0) row[f[j].id] = (btype) ws->basex[f[j].id];
      if (m == 0) { kb_z[r] = z0; continue; }
      while (v != 0) { row[ws->nodes[v].id] = (btype) (row[ws->nodes[v].id] + ws->nodes[v].delta); v = ws->nodes[v].parent; }
      kb_z[r] = z0 + psumb + ws->kb[r].psum;
    }
    res->nbest = ws->memstop ? 0 : ws->kcnt;
    res->stats.knodes = ws->nnodes;
    if (ws->kcnt > 0) {
      for (j = 0; j < n; j++) it[j].x = kb_x[j];
      res->z = kb_z[0]; res->xvalid = TRUE;
    } else {
      for (j = 0; j < n; j++) it[j].x = 0;
      res->z = MAX(lb, z0); res->xvalid = FALSE;
    }
  }
  res->nodes = ws->statecount;
  { uint64_t kn = res->stats.knodes; res->stats = ws->st; res->stats.knodes = kn; }
  res->stats.memstop = ws->memstop;
  return finish(res, ws->limit_hit ? KS_LIMIT : KS_OK);
}

ks_status KS_SYM(bouknap_solve_split)(const bouknap_problem *P, bouknap_workspace *ws,
                                      stype lb, stype ub, boolean relx,
                                      int32_t kbest, btype *kb_x, stype *kb_z,
                                      const ks_limits *lim, bouknap_result *res)
{
  int32_t n, j, m = 0, ns = 0, i;
  stype z0 = 0;
  prod sumw = 0;
  ks_status st;
  combo_problem cp;
  combo_result cr;
  stype lbi, ubi;

  if (res == NULL) return KS_BADINPUT;
  memset(res, 0, sizeof(*res));
  if (kbest >= 2) return finish(res, KS_BADINPUT);
  st = prepare(P, ws, lb, ub, kbest, kb_x, kb_z, &m, &z0, &sumw);
  if (st != KS_OK) return finish(res, st);
  n = P->n;

  /* binary splitting: chunks 1, 2, 4,..., remainder */
  for (j = 0; j < m; j++) {
    stype mm = ws->items[j].m, k = 1;
    while (mm > 0) {
      stype t = k < mm ? k : mm;
      size_t need = (size_t) ns + 1;
      if (need > ws->scap) {
        size_t nc = MAX(need, 2 * ws->scap + 16);
        combo_item *si = realloc(ws->sitems, nc * sizeof(combo_item));
        int32_t *so = realloc(ws->sown, nc * sizeof(int32_t));
        stype *sm = realloc(ws->smult, nc * sizeof(stype));
        if (si) ws->sitems = si;
        if (so) ws->sown = so;
        if (sm) ws->smult = sm;
        if (!si || !so || !sm) return finish(res, KS_NOMEM);
        ws->scap = nc;
      }
      if ((prod) t * ws->items[j].w > (prod) KS_ITYPE_MAX) return finish(res, KS_OVERFLOW);
      ws->sitems[ns].p = (ptype) (t * ws->items[j].p);
      ws->sitems[ns].w = (itype) (t * ws->items[j].w);
      ws->sitems[ns].x = 0; ws->sitems[ns].id = ns;
      ws->sown[ns] = ws->items[j].id; ws->smult[ns] = t; ns++;
      mm -= t; k += k;
    }
  }
  if (ws->cws == NULL || ws->cws_n < ns) {
    if (ws->cws) KS_SYM(combo_workspace_free)(ws->cws);
    ws->cws = KS_SYM(combo_workspace_alloc)(ns, P->c);
    if (ws->cws == NULL) { ws->cws_n = 0; return finish(res, KS_NOMEM); }
    ws->cws_n = ns;
  }
  KS_SYM(combo_workspace_set_membudget)(ws->cws, ws->membudget);
  if (ws->cb != NULL) {
    if (ws->hx == NULL) ws->hx = malloc(((size_t) ws->n_max + 1) * sizeof(btype));
    if (ws->hx == NULL) return finish(res, KS_NOMEM);
    ws->hP = P;
    KS_SYM(combo_workspace_set_incumbent_cb)(ws->cws, split_harvest, ws);
  } else {
    KS_SYM(combo_workspace_set_incumbent_cb)(ws->cws, NULL, NULL);
  }
  lbi = lb > z0 ? lb - z0 : 0;
  ubi = ub > 0 ? MAX(ub - z0, 1) : 0;
  cp.n = ns; cp.c = P->c; cp.items = ws->sitems;
  KS_SYM(combo_solve)(&cp, ws->cws, lbi, ubi, relx, 0, NULL, NULL, lim, &cr);
  if (cr.status != KS_OK && cr.status != KS_LIMIT) {
    for (j = 0; j < n; j++) P->items[j].x = 0;
    return finish(res, cr.status);
  }
  res->xvalid = cr.xvalid && (z0 + cr.z > lb || lb == 0);
  if (res->xvalid) {
    for (i = 0; i < ns; i++) if (ws->sitems[i].x) P->items[ws->sown[i]].x = (btype) (P->items[ws->sown[i]].x + ws->smult[i]);
    res->z = z0 + cr.z;
  } else {
    for (j = 0; j < n; j++) P->items[j].x = 0;
    res->z = MAX(lb, z0 + cr.z);
  }
  if (res->xvalid && kbest == 1) {
    for (j = 0; j < n; j++) kb_x[j] = P->items[j].x;
    kb_z[0] = res->z; res->nbest = 1;
  }
  res->nodes = cr.nodes;
  res->stats.split_items = ns;
  res->stats.memstop = cr.stats.memstop;
  res->stats.states_max = cr.stats.states_max;
  res->stats.coresize = cr.stats.coresize;
  return finish(res, cr.status);
}
