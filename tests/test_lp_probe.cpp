// test_lp_probe.cpp — every LP backend built into this binary starts and
// solves a one-variable LP.
#include <cstring>

#include "lbp/LpProbe.h"
#include "testutil.h"

using namespace lbp::lp;

int main(int argc, char **argv) {
  const char *which = argc > 1 ? argv[1] : "all";
  if (!std::strcmp(which, "highs") || !std::strcmp(which, "all")) {
    ProbeResult h = probeHighs();
    std::printf("highs compiled=%d usable=%d version=%s %s\n", h.compiled, h.usable,
                h.version.c_str(), h.detail.c_str());
#ifdef LBP_HAVE_HIGHS
    CHECK(h.compiled && h.usable);
#endif
  }
  TEST_MAIN_END();
}
