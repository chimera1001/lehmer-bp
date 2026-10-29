// KernelCheck.cpp — see KernelCheck.h.
#include "lbp/KernelCheck.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace lbp::check {
namespace {

__extension__ typedef __int128 i128;   // exact sums (GCC extension)

int mode() {   // 0 off, 1 sample, 2 all
  static const int m = [] {
    const char *e = std::getenv("LBP_KERNEL_CHECK");
    if (e && !std::strcmp(e, "all")) return 2;
    if (e && !std::strcmp(e, "off")) return 0;
#ifdef NDEBUG
    return 1;
#else
    return 2;
#endif
  }();
  return m;
}

[[noreturn]] void fatal(const char *kernel, const char *what, int i, long long a, long long b) {
  std::fprintf(stderr, "FATAL kernel result check (%s): %s (index %d: %lld vs %lld)\n", kernel, what, i, a, b);
  std::abort();
}

}  // namespace

bool sample() {
  thread_local uint64_t counter = 0;
  int m = mode();
  if (m == 0) return false;
  if (m == 2) return true;
  return (counter++ % 100) == 0;
}

void pattern(const char *kernel, int n, int64_t c, const int64_t *w, const int64_t *ub,
             const int8_t *x8, const int64_t *x64, const int64_t *p, int64_t reported) {
  i128 ws = 0, ps = 0;
  for (int i = 0; i < n; ++i) {
    int64_t x = x8 ? x8[i] : x64[i], hi = ub ? ub[i] : 1;
    if (x < 0 || x > hi) fatal(kernel, "count out of bounds", i, x, hi);
    ws += (i128) x * w[i];
    if (p) ps += (i128) x * p[i];
  }
  if (ws > c) fatal(kernel, "weight exceeds capacity", -1, (long long) ws, c);
  if (p && ps != reported) fatal(kernel, "profit differs from the reported value", -1, (long long) ps, reported);
}

void patternD(const char *kernel, int n, int64_t c, const int64_t *w, const int64_t *ub,
              const int64_t *x, const double *p, double reported) {
  i128 ws = 0;
  long double ps = 0;
  for (int i = 0; i < n; ++i) {
    int64_t hi = ub ? ub[i] : 1;
    if (x[i] < 0 || x[i] > hi) fatal(kernel, "count out of bounds", i, x[i], hi);
    ws += (i128) x[i] * w[i];
    ps += (long double) x[i] * p[i];
  }
  if (ws > c) fatal(kernel, "weight exceeds capacity", -1, (long long) ws, c);
  if (std::fabs((double) ps - reported) > 1e-9 * (1.0 + std::fabs(reported))) {
    std::fprintf(stderr, "FATAL kernel result check (%s): profit %.17g differs from the reported %.17g\n", kernel, (double) ps, reported);
    std::abort();
  }
}

}  // namespace lbp::check
