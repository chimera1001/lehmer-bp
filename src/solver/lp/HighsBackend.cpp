// HighsBackend.cpp — HiGHS implementation of LpBackend (dual simplex, presolve
// off, one thread) and the availability probe.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "Highs.h"

#include "lbp/LpBackend.h"
#include "lbp/LpProbe.h"

namespace lbp::lp {
namespace {
// wall-clock interrupt of the MIP: HiGHS checks its time limit too rarely inside a long root LP (the arc-flow
// IP of the graph finish, 1.3e6 columns: 40 s spent with a 29.5 s limit); the simplex / IPM / MIP interrupt callbacks
// stop it at the deadline
double wallNow() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void interruptAtDeadline(int, const char *, const HighsCallbackDataOut *, HighsCallbackDataIn *in, void *user) {
  if (in && user && wallNow() > *static_cast<const double *>(user)) in->user_interrupt = 1;
}
}  // namespace

ProbeResult probeHighs() {
  ProbeResult r;
  r.compiled = true;
  r.version = std::to_string(highsVersionMajor()) + "." + std::to_string(highsVersionMinor()) +
              "." + std::to_string(highsVersionPatch());
  Highs h;
  h.setOptionValue("output_flag", false);
  h.setOptionValue("threads", 1);
  // Smoke LP: min x  s.t.  x >= 1.5  ->  1.5
  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 1;
  lp.col_cost_ = {1.0};
  lp.col_lower_ = {0.0};
  lp.col_upper_ = {kHighsInf};
  lp.row_lower_ = {1.5};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1.0};
  if (h.passModel(lp) == HighsStatus::kOk && h.run() == HighsStatus::kOk &&
      h.getModelStatus() == HighsModelStatus::kOptimal) {
    double z = h.getInfo().objective_function_value;
    r.usable = z > 1.5 - 1e-9 && z < 1.5 + 1e-9;
  }
  r.detail = r.usable ? "smoke LP ok" : "smoke LP failed";
  return r;
}

namespace {

class HighsBackend : public LpBackend {
 public:
  explicit HighsBackend(const LpOptions &o) : opt_(o) { configure(); }
  HighsBackend(const HighsBackend &o) : LpBackend(), opt_(o.opt_), K_(o.K_) {
    configure();
    h_.passModel(o.h_.getLp());
    if (o.h_.getBasis().valid) h_.setBasis(o.h_.getBasis());
  }
  std::string name() const override { return "highs"; }
  void setTimeLimit(double seconds) override {   // the remaining time of a proof unit's slice
    opt_.time_limit = seconds > 0 ? seconds : 0;
    h_.setOptionValue("time_limit", seconds > 0 ? seconds : kHighsInf);
  }

  bool setPrecision(double tol, double scale) override {
    opt_.feas_tol = opt_.opt_tol = tol;
    h_.setOptionValue("primal_feasibility_tolerance", tol);
    h_.setOptionValue("dual_feasibility_tolerance", tol);
    if (scale > 0 && scale != K_ && h_.getNumCol() > 0) {
      std::vector<double> c = h_.getLp().col_cost_;
      for (double &v : c) v = v / K_ * scale;
      h_.changeColsCost(0, h_.getNumCol() - 1, c.data());
    }
    if (scale > 0) K_ = scale;
    return true;
  }

  int addColumn(const SparseCol &c, double cost, double ub) override {
    std::vector<HighsInt> idx(c.idx.begin(), c.idx.end());
    cost *= K_;
    h_.addCol(cost, 0.0, ub, static_cast<HighsInt>(idx.size()), idx.data(), c.val.data());
    return static_cast<int>(h_.getNumCol()) - 1;
  }
  int addColumns(const std::vector<SparseCol> &cols, const std::vector<double> &cost, const std::vector<double> &ub) override {
    const int first = static_cast<int>(h_.getNumCol());
    std::vector<HighsInt> start, idx;
    std::vector<double> val, lo(cols.size(), 0.0), cs(cost);
    for (double &v : cs) v *= K_;
    for (const auto &c : cols) {
      start.push_back(static_cast<HighsInt>(idx.size()));
      for (size_t q = 0; q < c.idx.size(); ++q) { idx.push_back(c.idx[q]); val.push_back(c.val[q]); }
    }
    h_.addCols(static_cast<HighsInt>(cols.size()), cs.data(), lo.data(), ub.data(), static_cast<HighsInt>(idx.size()), start.data(), idx.data(),
               val.data());
    return first;
  }
  int addRow(const SparseRow &r, char sense, double rhs) override {
    std::vector<HighsInt> idx(r.idx.begin(), r.idx.end());
    double lo = sense == 'L' ? -kHighsInf : rhs, hi = sense == 'G' ? kHighsInf : rhs;
    dualNext_ = true;
    h_.addRow(lo, hi, static_cast<HighsInt>(idx.size()), idx.data(), r.val.data());
    return static_cast<int>(h_.getNumRow()) - 1;
  }
  void setColUb(int j, double ub) override { dualNext_ = true; h_.changeColBounds(j, 0.0, ub); }
  void setColCost(int j, double cost) override { h_.changeColCost(j, cost * K_); }
  void setRhs(int i, double rhs) override {
    const HighsLp &lp = h_.getLp();
    double lo = lp.row_lower_[i], hi = lp.row_upper_[i];
    dualNext_ = true;
    if (lo > -kHighsInf) lo = rhs;
    if (hi < kHighsInf) hi = rhs;
    h_.changeRowBounds(i, lo, hi);
  }
  Status solve(bool warmStart) override {
    if (!warmStart) h_.clearSolver();
    const bool primal = opt_.method == 0 || (opt_.method < 0 && !dualNext_ && warmStart);
    if (opt_.method < 0) h_.setOptionValue("simplex_strategy", primal ? 4 : 1);
    ++(primal ? nPrimal_ : nDual_);
    dualNext_ = false;
    HighsStatus st = h_.run();
    iters_ = h_.getInfo().simplex_iteration_count;
    HighsModelStatus ms = h_.getModelStatus();
    // numerical trouble (model status Unknown, observed after ~2 000 warm-started solves on
    // 1 002-item AI/ANI RMPs): retry cold, then cold with HiGHS's default tolerances 1e-7
    for (int attempt = 0; attempt < 2 && ms == HighsModelStatus::kUnknown; ++attempt) {
      ++retries_;
      std::fprintf(stderr, "highs: model status Unknown, retry %d (%s)\n", attempt + 1, attempt ? "cold, tolerances 1e-7" : "cold");
      if (attempt == 1) {
        h_.setOptionValue("primal_feasibility_tolerance", 1e-7);
        h_.setOptionValue("dual_feasibility_tolerance", 1e-7);
      }
      h_.clearSolver();
      st = h_.run();
      iters_ += h_.getInfo().simplex_iteration_count;
      ms = h_.getModelStatus();
      if (attempt == 1) {
        h_.setOptionValue("primal_feasibility_tolerance", opt_.feas_tol);
        h_.setOptionValue("dual_feasibility_tolerance", opt_.opt_tol);
      }
    }
    obj_ = 0;
    if (st == HighsStatus::kError) return Status::Error;
    if (ms == HighsModelStatus::kInfeasible) return Status::Infeasible;
    if (ms == HighsModelStatus::kUnbounded || ms == HighsModelStatus::kUnboundedOrInfeasible) return Status::Unbounded;
    if (ms == HighsModelStatus::kTimeLimit || ms == HighsModelStatus::kIterationLimit) return Status::Limit;
    if (ms != HighsModelStatus::kOptimal) {
      std::fprintf(stderr, "highs: run status %d, model status %s (%d columns, %d rows)\n", static_cast<int>(st),
                   h_.modelStatusToString(ms).c_str(), static_cast<int>(h_.getNumCol()), static_cast<int>(h_.getNumRow()));
      return Status::Error;
    }
    const HighsSolution &s = h_.getSolution();
    obj_ = h_.getInfo().objective_function_value;
    x_ = s.col_value;
    y_ = s.row_dual;
    rc_ = s.col_dual;
    unscale();
    return Status::Optimal;
  }
  double objective() const override { return obj_; }
  const std::vector<double> &duals() const override { return y_; }
  const std::vector<double> &primal() const override { return x_; }
  const std::vector<double> &reducedCosts() const override { return rc_; }
  void removeColumns(const std::vector<int> &cols) override {
    if (cols.empty()) return;
    std::vector<HighsInt> mask(static_cast<size_t>(h_.getNumCol()), 0);
    for (int j : cols) mask[static_cast<size_t>(j)] = 1;
    h_.deleteCols(mask.data());
  }
  bool getBasis(std::vector<int> &cols, std::vector<int> &rows) const override {
    const HighsBasis &b = h_.getBasis();
    if (!b.valid) return false;
    auto code = [](HighsBasisStatus s) { return s == HighsBasisStatus::kBasic ? 0 : s == HighsBasisStatus::kUpper ? 2 : 1; };
    cols.resize(b.col_status.size());
    rows.resize(b.row_status.size());
    for (size_t j = 0; j < cols.size(); ++j) cols[j] = code(b.col_status[j]);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = code(b.row_status[i]);
    return true;
  }
  bool setBasis(const std::vector<int> &cols, const std::vector<int> &rows) override {
    if (static_cast<HighsInt>(cols.size()) != h_.getNumCol() || static_cast<HighsInt>(rows.size()) != h_.getNumRow()) return false;
    const HighsLp &lp = h_.getLp();
    HighsBasis b;
    b.valid = true;
    b.alien = true;   // let HiGHS repair a basis that is not square / singular
    b.col_status.resize(cols.size());
    b.row_status.resize(rows.size());
    for (size_t j = 0; j < cols.size(); ++j)
      b.col_status[j] = cols[j] == 0 ? HighsBasisStatus::kBasic
                        : (cols[j] == 2 && lp.col_upper_[j] < kHighsInf) ? HighsBasisStatus::kUpper : HighsBasisStatus::kLower;
    for (size_t i = 0; i < rows.size(); ++i) {
      if (rows[i] == 0) { b.row_status[i] = HighsBasisStatus::kBasic; continue; }
      const bool hasLo = lp.row_lower_[i] > -kHighsInf, hasUp = lp.row_upper_[i] < kHighsInf;
      b.row_status[i] = (rows[i] == 2 && hasUp) || !hasLo ? HighsBasisStatus::kUpper : HighsBasisStatus::kLower;
    }
    dualNext_ = true;
    return h_.setBasis(b) == HighsStatus::kOk;
  }
  Status solveInterior() override {
    h_.setOptionValue("solver", "ipm");
    h_.setOptionValue("run_crossover", "off");
    h_.clearSolver();
    h_.run();
    const HighsModelStatus ms = h_.getModelStatus();
    Status r = ms == HighsModelStatus::kOptimal ? Status::Optimal : ms == HighsModelStatus::kInfeasible ? Status::Infeasible : Status::Error;
    if (r == Status::Optimal) {
      const HighsSolution &s = h_.getSolution();
      obj_ = h_.getInfo().objective_function_value;
      x_ = s.col_value;
      y_ = s.row_dual;
      rc_ = s.col_dual;
      unscale();
    }
    h_.setOptionValue("solver", "simplex");
    h_.setOptionValue("run_crossover", "on");
    h_.clearSolver();
    dualNext_ = true;
    return r;
  }
  Status solveInteger(const std::vector<int> &intCols, long nodeLimit, double timeLimit) override {
    const HighsInt nc = h_.getNumCol();
    std::vector<HighsVarType> vt(static_cast<size_t>(nc), HighsVarType::kContinuous);
    for (int j : intCols) vt[static_cast<size_t>(j)] = HighsVarType::kInteger;
    const HighsBasis keep = h_.getBasis();
    h_.changeColsIntegrality(0, nc - 1, vt.data());
    // solver = "simplex" (the LP setting) makes HiGHS ignore the integrality of a MIP and return the LP
    // relaxation; the MIP solver needs "choose"
    h_.setOptionValue("solver", "choose");
    h_.setOptionValue("presolve", opt_.mip_presolve ? "on" : "off");
    h_.setOptionValue("mip_max_nodes", nodeLimit > 0 ? static_cast<HighsInt>(nodeLimit) : kHighsIInf);
    h_.setOptionValue("time_limit", timeLimit > 0 ? timeLimit : kHighsInf);
    if (const char *e = std::getenv("LBP_HIGHS_MIP_OPTS")) {   // debugging: "name=value,..." passed to HiGHS before the MIP
      std::string s = e, kv;
      for (char ch : s + ",") {
        if (ch != ',') { kv += ch; continue; }
        const size_t eq = kv.find('=');
        if (eq != std::string::npos) h_.setOptionValue(kv.substr(0, eq), kv.substr(eq + 1));
        kv.clear();
      }
    }
    double deadline = timeLimit > 0 ? wallNow() + timeLimit : 1e300;
    h_.setCallback(interruptAtDeadline, &deadline);
    h_.startCallback(kCallbackSimplexInterrupt);
    h_.startCallback(kCallbackIpmInterrupt);
    h_.startCallback(kCallbackMipInterrupt);
    h_.run();
    h_.stopCallback(kCallbackSimplexInterrupt);
    h_.stopCallback(kCallbackIpmInterrupt);
    h_.stopCallback(kCallbackMipInterrupt);
    h_.setCallback(static_cast<HighsCCallbackType>(nullptr), nullptr);
    const HighsModelStatus ms = h_.getModelStatus();
    if (std::getenv("LBP_DEBUG_MIP")) std::fprintf(stderr, "highs mip: model status %d (%s)\n", static_cast<int>(ms), h_.modelStatusToString(ms).c_str());
    Status r = Status::Error;
    const HighsSolution &s = h_.getSolution();
    if (ms == HighsModelStatus::kInfeasible) r = Status::Infeasible;
    else if (s.value_valid && h_.getInfo().primal_solution_status == kSolutionStatusFeasible) {
      r = ms == HighsModelStatus::kOptimal ? Status::Optimal : Status::Limit;
      obj_ = h_.getInfo().objective_function_value / K_;
      x_ = s.col_value;
    }
    std::fill(vt.begin(), vt.end(), HighsVarType::kContinuous);
    h_.changeColsIntegrality(0, nc - 1, vt.data());
    h_.setOptionValue("presolve", "off");
    h_.setOptionValue("solver", "simplex");
    h_.setOptionValue("time_limit", opt_.time_limit > 0 ? opt_.time_limit : kHighsInf);
    h_.clearSolver();
    if (keep.valid) h_.setBasis(keep);
    dualNext_ = true;
    return r;
  }
  std::unique_ptr<LpBackend> clone() const override { return std::make_unique<HighsBackend>(*this); }
  int numCols() const override { return static_cast<int>(h_.getNumCol()); }
  int numRows() const override { return static_cast<int>(h_.getNumRow()); }
  long long iterations() const override { return iters_; }
  long long retries() const override { return retries_; }
  long long primalSolves() const override { return nPrimal_; }
  long long dualSolves() const override { return nDual_; }

 private:
  void unscale() {   // the solver's objective is K_ times the caller's
    if (K_ == 1.0) return;
    obj_ /= K_;
    for (double &v : y_) v /= K_;
    for (double &v : rc_) v /= K_;
  }
  void configure() {
    h_.setOptionValue("output_flag", false);
    h_.setOptionValue("threads", 1);
    h_.setOptionValue("presolve", "off");
    h_.setOptionValue("solver", "simplex");
    h_.setOptionValue("simplex_strategy", opt_.method == 0 ? 4 : 1);   // 1 dual, 4 primal
    h_.setOptionValue("primal_feasibility_tolerance", opt_.feas_tol);
    h_.setOptionValue("dual_feasibility_tolerance", opt_.opt_tol);
    if (opt_.time_limit > 0) h_.setOptionValue("time_limit", opt_.time_limit);
  }
  LpOptions opt_;
  double K_ = 1.0;   // objective scale inside the solver
  Highs h_;
  double obj_ = 0;
  long long iters_ = 0, retries_ = 0, nPrimal_ = 0, nDual_ = 0;
  bool dualNext_ = true;   // first solve: dual simplex
  std::vector<double> x_, y_, rc_;
};

}  // namespace

std::unique_ptr<LpBackend> makeHighsBackend(const LpOptions &o) { return std::make_unique<HighsBackend>(o); }

}  // namespace lbp::lp
