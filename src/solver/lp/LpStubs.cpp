// LpStubs.cpp — probes / factories for backends not built into this binary, and
// the backend factory.
#include "lbp/LpBackend.h"
#include "lbp/LpProbe.h"

namespace lbp::lp {

#ifndef LBP_HAVE_HIGHS
ProbeResult probeHighs() { return {false, false, "", "not built (LBP_WITH_HIGHS=OFF)"}; }
std::unique_ptr<LpBackend> makeHighsBackend(const LpOptions &) { return nullptr; }
#else
std::unique_ptr<LpBackend> makeHighsBackend(const LpOptions &);
#endif

std::unique_ptr<LpBackend> makeBackend(const std::string &name, const LpOptions &o) {
  if (name == "highs") return makeHighsBackend(o);
  return nullptr;
}

const char *toString(Status s) {
  switch (s) {
    case Status::Optimal: return "optimal";
    case Status::Infeasible: return "infeasible";
    case Status::Unbounded: return "unbounded";
    case Status::Limit: return "limit";
    default: return "error";
  }
}

}  // namespace lbp::lp
