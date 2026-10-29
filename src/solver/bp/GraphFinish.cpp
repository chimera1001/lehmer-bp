// GraphFinish.cpp — see GraphFinish.h.
#include "lbp/GraphFinish.h"

#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "lbp/Kernels.h"
#include "lbp/LpBackend.h"

namespace lbp::bp {
namespace {

__extension__ typedef __int128 i128;

double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool writeAll(int fd, const void *p, size_t n) {
  const char *c = static_cast<const char *>(p);
  while (n > 0) {
    const ssize_t w = ::write(fd, c, n);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return false;
    c += w;
    n -= static_cast<size_t>(w);
  }
  return true;
}

// the arc-flow model, handed to the child process
struct IpModel {
  int nrows = 0;
  std::vector<char> sense;
  std::vector<double> rhs;
  std::vector<lp::SparseCol> cols;
  std::vector<double> cost, ubs;
};

// The MIP in a forked child: HiGHS checks its time limit only between phases of a long root LP
// (40 s spent at a 29.5 s limit on 1.3e6 arcs), so the child is killed (SIGKILL) at the deadline + 1 s. Protocol on the
// pipe: int32 status (lp::Status), int64 k, then k pairs (int64 column, double value), the nonzero primal values.
// Returns the status; Error with killed = true when the child was killed.
lp::Status solveForked(const IpModel &M, const std::string &backend, bool presolve, double limit, std::vector<double> &x, bool &killed) {
  killed = false;
  int fd[2];
  if (::pipe(fd) != 0) return lp::Status::Error;
  std::fflush(stdout);
  std::fflush(stderr);
  const pid_t pid = ::fork();
  if (pid < 0) { ::close(fd[0]); ::close(fd[1]); return lp::Status::Error; }
  if (pid == 0) {   // child: build, solve, report, _exit (no destructors, no stdio flush)
    ::close(fd[0]);
    lp::LpOptions lo;
    lo.mip_presolve = presolve;
    auto B = lp::makeBackend(backend, lo);
    int32_t st = static_cast<int32_t>(lp::Status::Error);
    std::vector<std::pair<int64_t, double>> nz;
    if (B) {
      for (int r = 0; r < M.nrows; ++r) B->addRow({}, M.sense[static_cast<size_t>(r)], M.rhs[static_cast<size_t>(r)]);
      const int first = B->addColumns(M.cols, M.cost, M.ubs);
      std::vector<int> ic(M.cols.size());
      for (size_t e = 0; e < M.cols.size(); ++e) ic[e] = first + static_cast<int>(e);
      const lp::Status s = B->solveInteger(ic, 0, limit);
      st = static_cast<int32_t>(s);
      if (s == lp::Status::Optimal || s == lp::Status::Limit) {
        const auto &xx = B->primal();
        for (size_t e = 0; e < M.cols.size(); ++e)
          if (std::fabs(xx[static_cast<size_t>(ic[e])]) > 1e-9) nz.emplace_back(static_cast<int64_t>(e), xx[static_cast<size_t>(ic[e])]);
      }
    }
    const int64_t k = static_cast<int64_t>(nz.size());
    bool ok = writeAll(fd[1], &st, sizeof st) && writeAll(fd[1], &k, sizeof k);
    for (const auto &p : nz) ok = ok && writeAll(fd[1], &p.first, sizeof p.first) && writeAll(fd[1], &p.second, sizeof p.second);
    ::close(fd[1]);
    ::_exit(ok ? 0 : 1);
  }
  ::close(fd[1]);
  const double deadline = nowSec() + limit + 1.0;
  std::vector<char> buf;
  std::vector<char> chunk(1 << 16);
  bool eof = false;
  while (!eof) {
    const double left = deadline - nowSec();
    if (left <= 0) break;
    pollfd p{fd[0], POLLIN, 0};
    const int r = ::poll(&p, 1, static_cast<int>(std::min(left, 1.0) * 1000) + 1);
    if (r <= 0) continue;   // timeout or EINTR: re-check the deadline
    const ssize_t got = ::read(fd[0], chunk.data(), chunk.size());
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) { eof = true; break; }
    buf.insert(buf.end(), chunk.begin(), chunk.begin() + got);
  }
  ::close(fd[0]);
  if (!eof) {
    ::kill(pid, SIGKILL);
    killed = true;
  }
  int wst = 0;
  while (::waitpid(pid, &wst, 0) < 0 && errno == EINTR) {
  }
  if (killed || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0) return lp::Status::Error;
  int32_t st;
  int64_t k;
  if (buf.size() < sizeof st + sizeof k) return lp::Status::Error;
  std::memcpy(&st, buf.data(), sizeof st);
  std::memcpy(&k, buf.data() + sizeof st, sizeof k);
  if (k < 0 || buf.size() != sizeof st + sizeof k + static_cast<size_t>(k) * (sizeof(int64_t) + sizeof(double))) return lp::Status::Error;
  x.assign(M.cols.size(), 0.0);
  const char *q = buf.data() + sizeof st + sizeof k;
  for (int64_t t = 0; t < k; ++t) {
    int64_t e;
    double v;
    std::memcpy(&e, q, sizeof e);
    std::memcpy(&v, q + sizeof e, sizeof v);
    q += sizeof e + sizeof v;
    if (e >= 0 && static_cast<size_t>(e) < x.size()) x[static_cast<size_t>(e)] = v;
  }
  return static_cast<lp::Status>(st);
}

}  // namespace

lp::Status forkedMip(int nrows, const std::vector<char> &sense, const std::vector<double> &rhs, const std::vector<lp::SparseCol> &cols,
                     const std::vector<double> &cost, const std::vector<double> &ubs, bool presolve, double limit, std::vector<double> &x,
                     bool &killed) {
  IpModel M;
  M.nrows = nrows;
  M.sense = sense;
  M.rhs = rhs;
  M.cols = cols;
  M.cost = cost;
  M.ubs = ubs;
  return solveForked(M, "highs", presolve, limit, x, killed);
}

std::string GfResult::sizes() const {
  std::string s = "full:" + std::to_string(arcs_full);
  for (const auto &m : stats) s += ";" + m.name + ":" + (m.status == "ok" ? std::to_string(m.item_arcs) : m.status);
  return s;
}

void solveArcFlow(const Instance &in, const GfInput &I, const std::vector<kern::GraphArc> &arcs, int64_t nverts, bool lpStage, GfResult &R);

GfResult graphFinish(const Instance &in, const GfInput &I) {
  GfResult R;
  const size_t n = in.n();
  if (I.rhs.size() != n || I.cap.size() != n) return R;
  const bool small = kern::fitsSmall(static_cast<int>(n), in.c, in.w.data());
  const double t0 = nowSec();
  std::vector<kern::GraphItem> items(n);
  for (size_t i = 0; i < n; ++i) {
    items[i].w = in.w[i];
    items[i].m = std::max<int64_t>(0, std::min(I.cap[i], in.c / in.w[i]));
  }
  const double S = std::ldexp(1.0, 30);
  kern::GraphOut G;
  bool have = I.reuse_graph;   // continue on this thread's current graph (the members of an earlier call)
  if (have) { G.status = kern::kOk; G.item_arcs = I.reuse_item_arcs; R.arcs_full = I.reuse_arcs_full; }
  R.status = "ok";
  for (size_t q = 0; q < I.members.size(); ++q) {
    const GfMember &M = I.members[q];
    GfMemberStat st;
    st.name = M.name;
    if (have && G.item_arcs <= I.target && !I.force_members) { st.status = "skipped"; R.stats.push_back(st); continue; }
    const double left = I.time - (nowSec() - t0);
    if (left <= 0) { st.status = "limit"; R.stats.push_back(st); R.status = "limit"; break; }
    int mode = kern::kGraphLoad;
    int64_t thr = 0;
    if (M.load) {
      thr = M.m1 - M.sigma;
      for (auto &it : items) it.p = 0;
    } else if (!M.p_int.empty()) {   // exact integer member
      mode = kern::kGraphValue;
      if (M.p_int.size() != n) { st.status = "error"; R.stats.push_back(st); continue; }
      for (size_t i = 0; i < n; ++i) items[i].p = std::max<int64_t>(0, M.p_int[i]);
      thr = M.thr_int;
    } else {
      mode = kern::kGraphValue;
      // scale 2^30 / 2^ceil(log2 max pi) (duals of equality rows can exceed 1; the test of holds for any scale)
      double vmax = 1;
      for (size_t i = 0; i < n && i < M.pi.size(); ++i) vmax = std::max(vmax, M.pi[i]);
      if (!std::isfinite(vmax)) { st.status = "error"; R.stats.push_back(st); continue; }
      const double Sm = std::ldexp(S, -static_cast<int>(std::ceil(std::log2(vmax))));
      for (size_t i = 0; i < n; ++i) items[i].p = static_cast<int64_t>(std::floor(Sm * (i < M.pi.size() ? std::max(0.0, M.pi[i]) : 0.0)));
      thr = static_cast<int64_t>(std::floor(Sm * (1.0 - std::max(0.0, M.beta) - std::max(0.0, M.rowPlus)) - Sm * 1e-9)) - in.nMax();
    }
    kern::Limits lim;
    lim.max_seconds = left;
    const double tm = nowSec();
    (small ? kern::graphknapSolveSmall : kern::graphknapSolveLarge)(static_cast<int>(n), in.c, items.data(), mode, thr, have, false, I.mem_bytes, lim, G);
    st.t = nowSec() - tm;
    st.status = G.status == kern::kOk ? "ok" : G.capped ? "cap" : G.limit ? "limit" : "error" + std::to_string(G.status);
    st.item_arcs = G.status == kern::kOk ? G.item_arcs : -1;
    R.stats.push_back(st);
    if (G.status != kern::kOk) { R.status = st.status; break; }
    if (!have) R.arcs_full = G.arcs_full;
    have = true;
  }
  if (R.status != "ok" || !have) {
    if (!have && R.status == "ok") R.status = "error";
    R.t_graph = nowSec() - t0;
    return R;
  }
  R.item_arcs = G.item_arcs;
  if (G.item_arcs == 0) {   // no pattern with an item passes: no improving solution (the residual is not empty)
    R.verdict = "empty";
    R.t_graph = nowSec() - t0;
    return R;
  }
  if (!I.run_ip || I.stage == "none") { R.t_graph = nowSec() - t0; return R; }
  const bool lpStage = I.stage == "lp";
  if (!lpStage) {
    // the IP only on a graph of at most `target` kept item arcs
    if (I.ip_only_at_target && G.item_arcs > I.target) { R.verdict = "skip-target"; R.t_graph = nowSec() - t0; return R; }
    // the compressed graph has at least as many arcs as kept item arcs: no IP without compressing
    if (G.item_arcs > I.ip_max_arcs) { R.verdict = "ip-size"; R.t_graph = nowSec() - t0; return R; }
  }
  // compress (a load-mode pass with threshold 0 keeps the current graph)
  {
    kern::Limits lim;
    lim.max_seconds = std::max(0.01, I.time - (nowSec() - t0));
    for (auto &it : items) it.p = 0;
    (small ? kern::graphknapSolveSmall : kern::graphknapSolveLarge)(static_cast<int>(n), in.c, items.data(), kern::kGraphLoad, 0, true, true, I.mem_bytes, lim, G);
    if (G.status != kern::kOk) {
      R.status = G.capped ? "cap" : G.limit ? "limit" : "error";
      R.t_graph = nowSec() - t0;
      return R;
    }
  }
  R.vertices = G.vertices;
  R.carcs = static_cast<int64_t>(G.arcs.size());
  R.t_graph = nowSec() - t0;
  solveArcFlow(in, I, G.arcs, G.vertices, lpStage, R);
  return R;
}

// the arc-flow model over compressed arcs, shared by graphFinish and
// arcFlowGraph
void solveArcFlow(const Instance &in, const GfInput &I, const std::vector<kern::GraphArc> &arcs, int64_t nverts, bool lpStage, GfResult &R) {
  const size_t n = in.n();
  struct GV { const std::vector<kern::GraphArc> &arcs; int64_t vertices; } G{arcs, nverts};
  // coverage: a type with d̄ > 0 needs a kept arc, and T bins carry at most T k_max copies (with exact
  // coverage only arcs with k <= d̄ count); otherwise no improving solution uses only kept arcs
  {
    std::vector<int64_t> kmax(n, 0);
    for (const auto &a : G.arcs)
      if (a.type >= 0 && (!I.equality || a.k <= I.rhs[static_cast<size_t>(a.type)]))
        kmax[static_cast<size_t>(a.type)] = std::max<int64_t>(kmax[static_cast<size_t>(a.type)], a.k);
    bool cov = I.T > 0;
    for (size_t i = 0; i < n; ++i) cov &= I.rhs[i] <= 0 || (kmax[i] > 0 && (i128) kmax[i] * I.T >= I.rhs[i]);
    if (!cov) { R.verdict = "coverage"; return; }
  }
  if (lpStage && R.carcs > I.lp_max_arcs) { R.verdict = "lp-size"; return; }
  if (!lpStage && R.carcs > I.ip_max_arcs) { R.verdict = "ip-size"; return; }   // safety net
  // ---------------------------------------------------------------- arc-flow model (IP, or its LP relaxation)
  const double t1 = nowSec();
  const int64_t nv = G.vertices, src = 0, term = nv - 1;
  IpModel M;
  // rows: conservation of the internal vertices 1..nv-2, coverage of the types with d̄ > 0, source flow <= T
  for (int64_t v = 1; v < nv - 1; ++v) { M.sense.push_back('E'); M.rhs.push_back(0.0); }
  std::vector<int> cov(n, -1);
  int nr = static_cast<int>(std::max<int64_t>(0, nv - 2));
  for (size_t i = 0; i < n; ++i)
    if (I.rhs[i] > 0) { cov[i] = nr++; M.sense.push_back(I.equality ? 'E' : 'G'); M.rhs.push_back(static_cast<double>(I.rhs[i])); }
  const int srcRow = nr++;
  M.sense.push_back('L');
  M.rhs.push_back(static_cast<double>(I.T));
  M.nrows = nr;
  M.cols.resize(G.arcs.size());
  M.cost.assign(G.arcs.size(), 0.0);
  M.ubs.assign(G.arcs.size(), static_cast<double>(std::max<int64_t>(0, I.T)));
  for (size_t e = 0; e < G.arcs.size(); ++e) {
    const kern::GraphArc &a = G.arcs[e];
    lp::SparseCol &c = M.cols[e];
    if (a.tail != src) { c.idx.push_back(static_cast<int>(a.tail - 1)); c.val.push_back(-1.0); }
    if (a.head != term) { c.idx.push_back(static_cast<int>(a.head - 1)); c.val.push_back(1.0); }
    if (a.type >= 0 && cov[static_cast<size_t>(a.type)] >= 0) {
      c.idx.push_back(cov[static_cast<size_t>(a.type)]);
      c.val.push_back(static_cast<double>(a.k));
      if (I.equality) M.ubs[e] = std::min(M.ubs[e], std::floor(static_cast<double>(I.rhs[static_cast<size_t>(a.type)]) / static_cast<double>(a.k)));
    } else if (a.type >= 0 && I.equality) {
      M.ubs[e] = 0;   // a type with d̄ = 0 cannot be used with exact coverage
    }
    if (a.tail == src) { c.idx.push_back(srcRow); c.val.push_back(1.0); M.cost[e] = 1.0; }
  }
  if (lpStage) {   // the LP over the kept graph, its flow as the next support S
    lp::LpOptions lo;
    lo.time_limit = std::max(0.05, I.lp_time);
    auto B = lp::makeBackend("highs", lo);
    if (!B) { R.verdict = "lp-limit"; R.t_lp = nowSec() - t1; return; }
    for (int r = 0; r < M.nrows; ++r) B->addRow({}, M.sense[static_cast<size_t>(r)], M.rhs[static_cast<size_t>(r)]);
    B->addColumns(M.cols, M.cost, M.ubs);
    const lp::Status st = B->solve(false);
    R.t_lp = nowSec() - t1;
    if (st == lp::Status::Infeasible) { R.verdict = "lp-infeasible"; return; }
    if (st != lp::Status::Optimal) { R.verdict = "lp-limit"; return; }
    R.lp_obj = B->objective();
    const std::vector<double> &xx = B->primal();
    std::vector<double> fl(G.arcs.size());
    std::vector<std::vector<size_t>> out(static_cast<size_t>(nv));
    for (size_t e = 0; e < G.arcs.size(); ++e) {
      fl[e] = xx[e];
      if (fl[e] > 1e-9) out[static_cast<size_t>(G.arcs[e].tail)].push_back(e);
    }
    // fractional flow decomposition: from the source along arcs with flow > 1e-9, bottleneck subtracted
    std::vector<size_t> path;
    while (static_cast<long>(R.paths.size()) < I.lp_max_paths) {
      path.clear();
      int64_t v = src;
      double bot = 1e300;
      while (v != term) {
        size_t best = SIZE_MAX;
        for (size_t e : out[static_cast<size_t>(v)])
          if (fl[e] > 1e-9 && (best == SIZE_MAX || fl[e] > fl[best])) best = e;
        if (best == SIZE_MAX) break;
        path.push_back(best);
        bot = std::min(bot, fl[best]);
        v = G.arcs[best].head;
      }
      if (v != term || path.empty()) break;
      std::vector<int32_t> a(n, 0);
      for (size_t e : path) {
        fl[e] -= bot;
        if (G.arcs[e].type >= 0) a[static_cast<size_t>(G.arcs[e].type)] += static_cast<int32_t>(G.arcs[e].k);
      }
      bool nz = false;
      for (int32_t c : a) nz |= c != 0;
      if (nz) { R.paths.push_back(std::move(a)); R.path_w.push_back(bot); }
    }
    R.verdict = "lp-ok";
    return;
  }
  if (I.T <= 0) { R.verdict = "infeasible"; R.t_ip = nowSec() - t1; return; }
  std::vector<double> x;
  bool killed = false;
  const double limit = std::max(0.05, I.ip_time - (nowSec() - t1));
  const lp::Status st = solveForked(M, I.ip_lp, I.presolve_max_arcs >= 0 && R.carcs <= I.presolve_max_arcs, limit, x, killed);
  R.t_ip = nowSec() - t1;
  R.killed = killed;
  if (st == lp::Status::Infeasible) { R.verdict = "infeasible"; return; }
  if (st != lp::Status::Optimal && st != lp::Status::Limit) { R.verdict = "limit"; return; }
  // flow decomposition (vertex ids are topological: every walk from the source reaches the terminal)
  std::vector<int64_t> flow(G.arcs.size());
  std::vector<std::vector<size_t>> out(static_cast<size_t>(nv));
  for (size_t e = 0; e < G.arcs.size(); ++e) {
    flow[e] = std::llround(x[e]);
    if (flow[e] > 0) out[static_cast<size_t>(G.arcs[e].tail)].push_back(e);
  }
  std::vector<size_t> pos(static_cast<size_t>(nv), 0);
  bool ok = true;
  while (ok) {
    size_t &p0 = pos[0];
    while (p0 < out[0].size() && flow[out[0][p0]] == 0) ++p0;
    if (p0 >= out[0].size()) break;
    std::vector<int32_t> a(n, 0);
    int64_t v = src;
    while (v != term) {
      size_t &p = pos[static_cast<size_t>(v)];
      while (p < out[static_cast<size_t>(v)].size() && flow[out[static_cast<size_t>(v)][p]] == 0) ++p;
      if (p >= out[static_cast<size_t>(v)].size()) { ok = false; break; }   // conservation broken (cannot happen with an exact solution)
      const size_t e = out[static_cast<size_t>(v)][p];
      --flow[e];
      if (G.arcs[e].type >= 0) a[static_cast<size_t>(G.arcs[e].type)] += static_cast<int32_t>(G.arcs[e].k);
      v = G.arcs[e].head;
    }
    if (!ok) break;
    bool nz = false;
    for (int32_t c : a) nz |= c != 0;
    if (nz) R.bins.push_back(std::move(a));
  }
  std::vector<int64_t> covd(n, 0);
  for (const auto &b : R.bins)
    for (size_t i = 0; i < n; ++i) covd[i] += b[i];
  bool covered = ok && static_cast<int64_t>(R.bins.size()) <= I.T;
  for (size_t i = 0; i < n; ++i) covered &= covd[i] >= I.rhs[i];
  if (!covered) {
    std::fprintf(stderr, "graph finish: the IP's flow does not decompose into a cover (%zu bins, T %lld)\n", R.bins.size(), (long long) I.T);
    R.bins.clear();
    R.verdict = "limit";
    return;
  }
  R.obj = static_cast<double>(R.bins.size());
  // HiGHS stops at a relative gap of 1e-4: below 5000 bins that is less than one bin (as coverIp)
  R.verdict = st == lp::Status::Optimal && R.bins.size() < 5000 ? "optimal" : "limit-inc";
}

GfResult graphArcFlow(const Instance &in, const GfInput &I, const std::vector<cg::KeptGraph::Arc> &arcs, int64_t nv, bool lpStage) {
  GfResult R;
  R.status = "ok";
  std::vector<kern::GraphArc> A(arcs.size());
  for (size_t e = 0; e < arcs.size(); ++e) A[e] = {arcs[e].tail, arcs[e].head, arcs[e].type, arcs[e].k};
  int64_t items = 0;
  for (const auto &a : arcs) items += a.type >= 0;
  R.item_arcs = items;
  R.vertices = nv;
  R.carcs = static_cast<int64_t>(A.size());
  if (items == 0) { R.verdict = "empty"; return R; }
  solveArcFlow(in, I, A, nv, lpStage, R);
  return R;
}

bool extractGraph(const Instance &in, const std::vector<int64_t> &cap, int64_t memBytes, double time, cg::KeptGraph &K) {
  const size_t n = in.n();
  if (cap.size() != n) return false;
  const bool small = kern::fitsSmall(static_cast<int>(n), in.c, in.w.data());
  std::vector<kern::GraphItem> items(n);
  for (size_t i = 0; i < n; ++i) {
    items[i].w = in.w[i];
    items[i].m = std::max<int64_t>(0, std::min(cap[i], in.c / in.w[i]));
    items[i].p = 0;
  }
  kern::Limits lim;
  lim.max_seconds = std::max(0.01, time);
  kern::GraphOut G;
  (small ? kern::graphknapSolveSmall : kern::graphknapSolveLarge)(static_cast<int>(n), in.c, items.data(), kern::kGraphLoad, 0, true, true, memBytes, lim, G);
  if (G.status != kern::kOk) return false;
  std::vector<cg::KeptGraph::Arc> A(G.arcs.size());
  for (size_t e = 0; e < G.arcs.size(); ++e) A[e] = {G.arcs[e].tail, G.arcs[e].head, G.arcs[e].type, static_cast<int32_t>(G.arcs[e].k)};
  return K.build(in, std::move(A), static_cast<int32_t>(G.vertices));
}

bool graphKept(const Instance &in, int i, int64_t u, int64_t k) {
  return kern::fitsSmall(static_cast<int>(in.n()), in.c, in.w.data()) ? kern::graphknapKeptSmall(i, u, k) : kern::graphknapKeptLarge(i, u, k);
}

}  // namespace lbp::bp
