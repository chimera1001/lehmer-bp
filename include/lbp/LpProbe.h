// LpProbe.h — availability checks for the LP backends (used by `lbp --info`
// and the backend tests). The LpBackend interface itself arrives in.
#pragma once

#include <string>

namespace lbp::lp {

struct ProbeResult {
  bool compiled = false;  // backend built into this binary
  bool usable = false;    // the backend could be started
  std::string version;
  std::string detail;     // licence path / error message
};

ProbeResult probeHighs();   // defined in HighsBackend.cpp (or a stub)

}  // namespace lbp::lp
