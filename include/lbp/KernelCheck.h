// KernelCheck.h — validation of kernel results consumed by the driver
// (decision 2026-10-06).
//
// Checks: every count within its bounds (0 <= x_i <= ub_i), w·x <= c, and p·x
// equal to the reported value (exact for integer profits, relative 1e-9 for
// double profits). Debug builds (NDEBUG undefined) check every call; release
// builds check one call in 100 per thread (deterministic call counter).
// LBP_KERNEL_CHECK=all forces every call, =off disables (benchmark timing
// only). A violation is a fatal error: message on stderr, then abort().
#pragma once

#include <cstdint>

namespace lbp::check {

// true if this call should be validated (advances the per-thread counter)
bool sample();

// integer profits; ub == nullptr means 0/1; p == nullptr skips the value check
void pattern(const char *kernel, int n, int64_t c, const int64_t *w, const int64_t *ub,
             const int8_t *x8, const int64_t *x64, const int64_t *p, int64_t reported);
// double profits (ssknap)
void patternD(const char *kernel, int n, int64_t c, const int64_t *w, const int64_t *ub,
              const int64_t *x, const double *p, double reported);

}  // namespace lbp::check
