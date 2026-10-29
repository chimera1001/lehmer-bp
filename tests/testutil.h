// testutil.h — minimal assertion helpers for the ctest executables.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

namespace testutil {
inline int &failures() {
  static int f = 0;
  return f;
}
}  // namespace testutil

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      ++testutil::failures();                                                    \
    }                                                                            \
  } while (0)

#define CHECK_EQ(a, b)                                                           \
  do {                                                                           \
    auto va_ = (a);                                                              \
    auto vb_ = (b);                                                              \
    if (!(va_ == vb_)) {                                                         \
      std::fprintf(stderr, "%s:%d: CHECK_EQ failed: %s == %s (%s vs %s)\n", __FILE__, \
                   __LINE__, #a, #b, std::to_string(va_).c_str(),                \
                   std::to_string(vb_).c_str());                                 \
      ++testutil::failures();                                                    \
    }                                                                            \
  } while (0)

#define TEST_MAIN_END()                                                          \
  do {                                                                           \
    if (testutil::failures()) {                                                  \
      std::fprintf(stderr, "%d check(s) failed\n", testutil::failures());        \
      return 1;                                                                  \
    }                                                                            \
    std::printf("all checks passed\n");                                          \
    return 0;                                                                    \
  } while (0)
