// test_io_csp.cpp — CSP reader: synthetic edge cases and BPPLIB sample files.
#include <string>

#include "lbp/Instance.h"
#include "lbp/Readers.h"
#include "testutil.h"

using namespace lbp;

static const std::string B = LBP_BENCH_DIR;

static void synthetic() {
  Instance a, b, c, d;
  std::string err;
  // whitespace, CRLF + tabs, commas, trailing blank lines: all equal
  CHECK(parseCsp("3\n10\n7 1\n5 2\n2 4\n", a, &err));
  CHECK(parseCsp("3\r\n10\r\n7\t1\r\n5\t2\r\n2\t4\r\n\r\n\r\n", b, &err));
  CHECK(parseCsp("3\n10\n7,1\n5,2\n2,4\n\n  \n", c, &err));
  CHECK(parseCsp("\xEF\xBB\xBF" "3 10 7 1 5 2 2 4", d, &err));
  for (const Instance *x : {&a, &b, &c, &d}) {
    CHECK_EQ(x->n(), size_t{3});
    CHECK_EQ(x->c, int64_t{10});
    CHECK(x->w == (std::vector<int64_t>{7, 5, 2}));
    CHECK(x->d == (std::vector<int64_t>{1, 2, 4}));
  }
  CHECK_EQ(a.totalDemand(), int64_t{7});
  CHECK_EQ(a.totalWeight(), int64_t{25});
  CHECK_EQ(a.nMax(), int64_t{4});  // four 2s (load 8); a 5 no longer fits
  // malformed inputs are rejected with a message
  Instance e;
  CHECK(!parseCsp("", e, &err));
  CHECK(!parseCsp("2\n10\n7 1\n", e, &err));          // missing line
  CHECK(!parseCsp("1\n10\n7 1\n3 1\n", e, &err));     // extra numbers
  CHECK(!parseCsp("1\n10\n11 1\n", e, &err));         // w > c
  CHECK(!parseCsp("1\n10\n0 1\n", e, &err));          // w = 0
  CHECK(!parseCsp("1\n10\n5 0\n", e, &err));          // d = 0
  CHECK(!parseCsp("1\n10\n5 x\n", e, &err));          // not an integer
  CHECK(!parseCsp("1\n10\n5.5 1\n", e, &err));        // not an integer
  CHECK(!err.empty());
}

struct Expect {
  const char *path;
  size_t n;
  int64_t c, w0, d0, wl, dl, D, W;
};

static void samples() {
  const Expect ex[] = {
      {"/BPP_Benchmarks/Falkenauer_CSP/Falkenauer_U/Falkenauer_u120_00.txt", 58, 150, 98, 3, 20, 1, 120, 7078},
      {"/BPP_Benchmarks/Hard28_CSP/Hard28_BPP13.txt", 161, 1000, 698, 1, 1, 1, 180, 66961},
      {"/BPP_Benchmarks/Irnich CSP/csAA125_10.txt", 125, 500000, 323366, 19, 68232, 16, 1240, 254990375},
      {"/BPP_Benchmarks/Scholl_CSP/Scholl_3/HARD0.txt", 199, 100000, 34978, 1, 20114, 1, 200, 5440282},
  };
  for (const auto &e : ex) {
    Instance in;
    std::string err;
    bool ok = readCsp(B + e.path, in, &err);
    if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(ok);
    if (!ok) continue;
    CHECK_EQ(in.n(), e.n);
    CHECK_EQ(in.c, e.c);
    CHECK_EQ(in.w.front(), e.w0);
    CHECK_EQ(in.d.front(), e.d0);
    CHECK_EQ(in.w.back(), e.wl);
    CHECK_EQ(in.d.back(), e.dl);
    CHECK_EQ(in.totalDemand(), e.D);
    CHECK_EQ(in.totalWeight(), e.W);
    CHECK(requiredKsConfig(in) == KsConfig::Small);
  }
  Instance u;
  std::string err;
  CHECK(readCsp(B + "/BPP_Benchmarks/Falkenauer_CSP/Falkenauer_U/Falkenauer_u120_00.txt", u, &err));
  CHECK(u.name == "Falkenauer_u120_00");
  CHECK(!readCsp(B + "/does/not/exist.txt", u, &err));
}

int main() {
  synthetic();
  samples();
  TEST_MAIN_END();
}
