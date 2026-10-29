/* test_gibbsknap.c — kernel tests (both configurations).
 * 1. forward sums vs enumeration (n <= 8, m <= 3; 2000 random (instance, pi, s)):
 * logPhi, logPhiCost, nuBar, entropy, E[v], Var[v]; and the binary-splitting
 * counterexample (splitting the multiplicities double-counts vectors);
 * 2. marginals vs enumeration (1e-9); samples: chi-square of the top-20 patterns
 * (+ "other") on 10^5 samples, n <= 6;
 * 6. checkpointed table (forced spacing 3) vs full table: forward statistics,
 * marginals and samples bit-for-bit. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gibbsknap.h"
#include "ref_knap.h"

static gibbs_workspace *ws, *ws2;
static long fails, checks;
#define FAIL(...) do { fprintf(stderr, "FAIL[" KS_CFG_NAME "] " __VA_ARGS__); fputc('\n', stderr); fails++; } while (0)

#define NE 8
#define MAXP 70000

typedef struct { int8_t x[NE]; double v; } epat;
static epat P_[MAXP];
static int np;

static void enumerate(int n, int64_t c, const int64_t *w, const int64_t *m, const double *p)
{
  int8_t x[NE] = {0};
  int i;
  np = 0;
  for (;;) {
    int64_t ws_ = 0, nz = 0;
    double v = 0;
    for (i = 0; i < n; i++) { ws_ += x[i] * w[i]; v += x[i] * p[i]; nz += x[i]; }
    if (ws_ <= c && nz > 0) { memcpy(P_[np].x, x, sizeof x); P_[np].v = v; np++; }
    for (i = 0; i < n; i++) { if (++x[i] <= m[i]) break; x[i] = 0; }
    if (i == n) break;
  }
}

static int close_(double a, double b, double tol)
{
  if (isinf(a) || isinf(b)) return a == b;
  return fabs(a - b) <= tol * (1 + fabs(b));
}

static void forward_and_marginals(int count, uint64_t seed)
{
  static const double S[] = {0, 0.5, 1, 3, 20, 200, -2};
  ref_rng r = {seed};
  long f0 = fails, splitdiff = 0, splitcases = 0;
  int k, i, j;
  for (k = 0; k < count; k++) {
    int n = (int) ref_uniform(&r, 1, NE);
    int64_t w[NE], m[NE], c;
    double p[NE], s = S[k % 7], Ea[NE], Ec[NE];
    gibbs_item it[NE];
    gibbs_problem G;
    gibbs_stats st;
    for (i = 0; i < n; i++) {
      w[i] = ref_uniform(&r, k % 17 == 0 && i == 0 ? 0 : 1, 25);
      m[i] = ref_uniform(&r, 1, 3);
      p[i] = (double) ref_uniform(&r, 0, 1000000) / 1e6 * (k % 5 == 0 ? 0.2 : 1.0);
      it[i].w = (itype) w[i]; it[i].m = (btype) m[i]; it[i].p = p[i]; it[i].id = i;
    }
    c = ref_uniform(&r, 0, 50);
    G.n = n; G.c = (itype) c; G.items = it;
    enumerate(n, c, w, m, p);
    checks++;
    if (KS_SYM(gibbs_forward)(&G, s, ws, &st) != KS_OK) { FAIL("k=%d forward status", k); continue; }
    {
      double mx = -HUGE_VAL, sum = 0, lphi, mean = 0, var = 0, H = 0, num[NE] = {0}, a, lcost;
      for (j = 0; j < np; j++) if (s * P_[j].v > mx) mx = s * P_[j].v;
      for (j = 0; j < np; j++) sum += exp(s * P_[j].v - mx);
      lphi = np ? mx + log(sum) : -HUGE_VAL;
      for (j = 0; j < np; j++) {
        double q = exp(s * P_[j].v - lphi);
        mean += q * P_[j].v;
        if (q > 0) H -= q * log(q);
        for (i = 0; i < n; i++) num[i] += q * P_[j].x[i];
      }
      for (j = 0; j < np; j++) { double q = exp(s * P_[j].v - lphi); var += q * (P_[j].v - mean) * (P_[j].v - mean); }
      a = lphi - s;
      lcost = a > 0 ? a + log1p(exp(-a)) : log1p(exp(a));
      if (!close_(st.logPhi, lphi, 1e-10)) FAIL("k=%d s=%g logPhi %.15g enum %.15g", k, s, st.logPhi, lphi);
      if (!close_(st.logPhiCost, lcost, 1e-10)) FAIL("k=%d logPhiCost %.15g enum %.15g", k, st.logPhiCost, lcost);
      if (np && s != 0 && !close_(st.nuBar, lphi / s - 1, 1e-10)) FAIL("k=%d nuBar", k);
      if (np && !close_(st.meanValue, mean, 1e-9)) FAIL("k=%d mean %.15g enum %.15g", k, st.meanValue, mean);
      if (np && fabs(st.varValue - var) > 1e-9 * (1 + mean * mean)) FAIL("k=%d var %.15g enum %.15g", k, st.varValue, var);
      if (np && fabs(st.entropy - H) > 1e-9 * (1 + fabs(lphi))) FAIL("k=%d entropy %.15g enum %.15g (s=%g)", k, st.entropy, H, s);
      if (s == 0 && np && !close_(st.logPhi, log((double) np), 1e-12)) FAIL("k=%d log|A|", k);
      /* marginals */
      checks++;
      if (KS_SYM(gibbs_marginals)(ws, Ea, Ec) != KS_OK) { FAIL("k=%d marginals status", k); continue; }
      for (i = 0; i < n; i++) {
        double sig = np ? exp(a - lcost) : 0;
        if (fabs(Ea[i] - num[i]) > 1e-9 * (1 + num[i])) { FAIL("k=%d Ea[%d] %.15g enum %.15g", k, i, Ea[i], num[i]); break; }
        if (fabs(Ec[i] - num[i] * sig) > 1e-9 * (1 + num[i])) { FAIL("k=%d EaCost[%d]", k, i); break; }
      }
    }
    /* binary splitting of the multiplicities as separate 0/1 items: wrong in (+,x) when some m >= 3 */
    {
      gibbs_item sp[3 * NE];
      gibbs_problem GS;
      gibbs_stats ss;
      int q = 0, big = 0;
      for (i = 0; i < n; i++) {
        int64_t mm = m[i], t = 1;
        if (m[i] >= 3) big = 1;
        while (mm > 0) { int64_t u = t < mm ? t : mm; sp[q].w = (itype) (u * w[i]); sp[q].m = 1; sp[q].p = (double) u * p[i]; sp[q].id = q; q++; mm -= u; t += t; }
      }
      GS.n = q; GS.c = (itype) c; GS.items = sp;
      if (big && s == 1 && np > 0) {
        splitcases++;
        KS_SYM(gibbs_forward)(&GS, s, ws2, &ss);
        if (!close_(ss.logPhi, st.logPhi, 1e-12)) splitdiff++;
      }
    }
  }
  if (splitdiff == 0) FAIL("binary splitting never differed (expected double counting with m >= 3)");
  printf("[%s] forward + marginals vs enumeration: %d instances, failures %ld; binary splitting differs on %ld of %ld cases with some m >= 3 (s = 1)\n",
         KS_CFG_NAME, count, fails - f0, splitdiff, splitcases);
}

static int cmp_desc(const void *a, const void *b)
{
  double x = ((const epat *) a)->v, y = ((const epat *) b)->v;
  return x > y ? -1 : x < y;
}

static void sampling(int count, uint64_t seed)
{
  ref_rng r = {seed};
  long f0 = fails;
  int k, i, j;
  const int NS = 100000;
  static btype X[100000 * NE];
  double worst = 0;
  for (k = 0; k < count; k++) {
    int n = (int) ref_uniform(&r, 2, 6), cnt[21] = {0};
    int64_t w[NE], m[NE], c;
    double p[NE], s = k % 2 ? 2.0 : 6.0, chi = 0, lphi = -HUGE_VAL;
    gibbs_item it[NE];
    gibbs_problem G;
    gibbs_stats st;
    for (i = 0; i < n; i++) {
      w[i] = ref_uniform(&r, 1, 20); m[i] = ref_uniform(&r, 1, 3);
      p[i] = (double) ref_uniform(&r, 0, 1000) / 1000.0;
      it[i].w = (itype) w[i]; it[i].m = (btype) m[i]; it[i].p = p[i]; it[i].id = i;
    }
    c = ref_uniform(&r, 10, 40);
    G.n = n; G.c = (itype) c; G.items = it;
    enumerate(n, c, w, m, p);
    if (np < 21) continue;
    for (j = 0; j < np; j++) { double t = s * P_[j].v; lphi = lphi > t ? lphi + log1p(exp(t - lphi)) : t + log1p(exp(lphi - t)); }
    qsort(P_, (size_t) np, sizeof(epat), cmp_desc);
    if (KS_SYM(gibbs_forward)(&G, s, ws, &st) != KS_OK || KS_SYM(gibbs_sample)(ws, NS, 1234 + (uint64_t) k, X) != KS_OK) { FAIL("sample status"); continue; }
    for (j = 0; j < NS; j++) {
      int q, hit = 20, nz = 0;
      int64_t ld = 0;
      for (i = 0; i < n; i++) { ld += X[(size_t) j * n + i] * w[i]; nz += X[(size_t) j * n + i] != 0; if (X[(size_t) j * n + i] > m[i]) FAIL("sample count > m"); }
      if (ld > c || nz == 0) { FAIL("sample infeasible or empty"); break; }
      for (q = 0; q < 20; q++) {
        for (i = 0; i < n; i++) if (X[(size_t) j * n + i] != P_[q].x[i]) break;
        if (i == n) { hit = q; break; }
      }
      cnt[hit]++;
    }
    {
      double other = 1;
      int q;
      for (q = 0; q < 20; q++) {
        double e = exp(s * P_[q].v - lphi) * NS;
        other -= e / NS;
        chi += (cnt[q] - e) * (cnt[q] - e) / e;
      }
      if (other * NS > 1e-9) chi += (cnt[20] - other * NS) * (cnt[20] - other * NS) / (other * NS);
    }
    checks++;
    if (chi > worst) worst = chi;
    if (chi > 63.0) FAIL("k=%d chi-square %.1f > 63 (df 20, p ~ 1e-6)", k, chi);
  }
  printf("[%s] sampling: chi-square (df 20) over %d instances, max %.1f, failures %ld\n", KS_CFG_NAME, count, worst, fails - f0);
}

static void checkpoint(int count, uint64_t seed)
{
  ref_rng r = {seed};
  long f0 = fails;
  int k, i;
  static btype X1[2000 * 64], X2[2000 * 64];
  for (k = 0; k < count; k++) {
    int n = (int) ref_uniform(&r, 1, 60);
    double Ea1[64], Ea2[64], Ec1[64], Ec2[64], s = (double) ref_uniform(&r, 1, 400) / 10;
    gibbs_item it[64];
    gibbs_problem G;
    gibbs_stats a, b;
    for (i = 0; i < n; i++) {
      it[i].w = (itype) ref_uniform(&r, 1, 300); it[i].m = (btype) ref_uniform(&r, 1, 6);
      it[i].p = (double) ref_uniform(&r, 0, 1000) / 1000.0; it[i].id = i;
    }
    G.n = n; G.c = (itype) ref_uniform(&r, 50, 1500); G.items = it;
    KS_SYM(gibbs_set_table)(ws, 0, 0, 0);
    KS_SYM(gibbs_set_table)(ws2, 0, 0, 1 + (int32_t) (k % 5) + 2);   /* forced spacing 3..7 */
    checks++;
    if (KS_SYM(gibbs_forward)(&G, s, ws, &a) != KS_OK || KS_SYM(gibbs_forward)(&G, s, ws2, &b) != KS_OK) { FAIL("checkpoint status"); continue; }
    if (a.checkpoint != 1 || b.checkpoint < 3) FAIL("checkpoint spacing %d %d", a.checkpoint, b.checkpoint);
    if (memcmp(&a.logPhi, &b.logPhi, sizeof(double)) || memcmp(&a.varValue, &b.varValue, sizeof(double))) FAIL("k=%d forward differs", k);
    KS_SYM(gibbs_marginals)(ws, Ea1, Ec1);
    KS_SYM(gibbs_marginals)(ws2, Ea2, Ec2);
    if (memcmp(Ea1, Ea2, (size_t) n * sizeof(double)) || memcmp(Ec1, Ec2, (size_t) n * sizeof(double))) FAIL("k=%d marginals differ", k);
    KS_SYM(gibbs_sample)(ws, 2000, 99 + (uint64_t) k, X1);
    KS_SYM(gibbs_sample)(ws2, 2000, 99 + (uint64_t) k, X2);
    if (memcmp(X1, X2, (size_t) 2000 * (size_t) n * sizeof(btype))) FAIL("k=%d samples differ", k);
  }
  KS_SYM(gibbs_set_table)(ws2, 0, 0, 0);
  printf("[%s] checkpointed (spacing 3..7) vs full table: %d instances bit-for-bit, failures %ld\n", KS_CFG_NAME, count, fails - f0);
}

static void api(void)
{
  gibbs_item it[2] = {{3, 1, 0.5, 0}, {4, 100, 0.2, 1}};
  gibbs_problem G = {2, 10, it};
  gibbs_stats st;
  btype x[2];
  it[0].w = 0; it[1].w = 0;
  if (KS_SYM(gibbs_forward)(&G, 1, ws, &st) != KS_BADINPUT) FAIL("w = 0 with m > 64 accepted");
  it[0].w = 3; it[1].w = 4; it[1].p = NAN;
  if (KS_SYM(gibbs_forward)(&G, 1, ws, &st) != KS_BADINPUT) FAIL("NaN accepted");
  it[1].p = 0.2; G.c = 2;   /* nothing fits: no nonzero pattern */
  if (KS_SYM(gibbs_forward)(&G, 1, ws, &st) != KS_OK || !isinf(st.logPhi) || KS_SYM(gibbs_sample)(ws, 1, 1, x) != KS_INFEASIBLE) FAIL("empty ensemble");
  checks += 3;
}

int main(void)
{
  int nr = getenv("LBP_TEST_N") ? atoi(getenv("LBP_TEST_N")) : 2000;
  ws = KS_SYM(gibbs_workspace_alloc)(64, 0);
  ws2 = KS_SYM(gibbs_workspace_alloc)(64, 0);
  api();
  forward_and_marginals(nr, 8008);
  sampling(nr / 100 > 2 ? nr / 100 : 2, 8009);
  checkpoint(nr / 20 > 2 ? nr / 20 : 2, 8010);
  KS_SYM(gibbs_workspace_free)(ws);
  KS_SYM(gibbs_workspace_free)(ws2);
  printf("[%s] %ld checks, %ld failures\n", KS_CFG_NAME, checks, fails);
  return fails ? 1 : 0;
}
