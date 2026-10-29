// LpBackend.h — the LP interface of the restricted master (
// implemented early in, whose tests need explicit LPs).
//
// Minimization LP  min c·λ  s.t.  rows (A λ  sense  rhs),  0 <= λ_j <= ub_j.
// Rows are usually created first (one per item type, sense 'G', rhs d_i), then
// columns are added with their row coefficients; rows may also be added later
// with coefficients on existing columns (branching rows). Duals follow the
// convention reduced cost = c_j − Σ_i π_i A_ij, so π_i >= 0 on a binding 'G' row
// of a minimization problem. The only backend is HiGHS (HighsBackend.cpp).
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace lbp::lp {

struct SparseVec {
  std::vector<int> idx;
  std::vector<double> val;
};
using SparseCol = SparseVec;   // row indices, coefficients
using SparseRow = SparseVec;   // column indices, coefficients

enum class Status { Optimal, Infeasible, Unbounded, Limit, Error };
const char *toString(Status);

struct LpOptions {
  double feas_tol = 1e-9;   // primal feasibility tolerance
  double opt_tol = 1e-9;    // dual feasibility (optimality) tolerance
  double time_limit = 0;    // seconds per solve, 0 = none
  // 1 = dual simplex, 0 = primal simplex, -1 = auto: primal simplex for a
  // re-solve after column additions / removals / cost changes only (the basis stays primal
  // feasible), dual simplex for the first solve and after a bound, rhs or row change
  int method = 1;
  // MIP presolve in solveInteger (HiGHS: its dominated-columns rule ignores the time limit on models with
  // ~1e5 columns; the enumeration finish turns it off above 20 000 columns)
  bool mip_presolve = true;
};

class LpBackend {
 public:
  virtual ~LpBackend() = default;
  virtual std::string name() const = 0;
  virtual int addColumn(const SparseCol &, double cost, double ub) = 0;   // returns its index
  // many columns at once (the enumeration finish's IP has up to 2e5 columns); returns the first index
  virtual int addColumns(const std::vector<SparseCol> &cols, const std::vector<double> &cost, const std::vector<double> &ub) {
    int first = numCols();
    for (size_t j = 0; j < cols.size(); ++j) addColumn(cols[j], cost[j], ub[j]);
    return first;
  }
  virtual int addRow(const SparseRow &, char sense, double rhs) = 0;      // sense 'G' | 'L' | 'E'
  virtual void setColUb(int j, double ub) = 0;                            // forbidding = ub 0
  virtual void setRhs(int i, double rhs) = 0;                             // residual demands
  virtual void setColCost(int j, double cost) = 0;                        // du Merle stabilization
  virtual void setTimeLimit(double seconds) { (void) seconds; }            // per solve, <= 0 = none
  // (precision mode): primal / dual feasibility tolerances `tol` and the objective scaled by
  // `scale` inside the solver (every cost times scale; objective(), duals() and reducedCosts() are returned unscaled, so callers
  // see the same LP). false: not supported by this backend (nothing changed)
  virtual bool setPrecision(double tol, double scale) { (void) tol; (void) scale; return false; }
  virtual Status solve(bool warmStart) = 0;                                // dual simplex
  // interior point without crossover: duals near the analytic centre of the optimal
  // face; other backends fall back to solve(false)
  virtual Status solveInterior() { return solve(false); }
  virtual double objective() const = 0;
  virtual const std::vector<double> &duals() const = 0;                   // one per row
  virtual const std::vector<double> &primal() const = 0;                  // one per column
  virtual const std::vector<double> &reducedCosts() const = 0;            // one per column
  // removes the listed columns; the remaining ones keep their relative order and
  // are renumbered 0..numCols()-1
  virtual void removeColumns(const std::vector<int> &) = 0;
  virtual std::unique_ptr<LpBackend> clone() const = 0;                    // for tree workers
  virtual int numCols() const = 0;
  virtual int numRows() const = 0;
  virtual long long iterations() const = 0;                               // simplex iterations of the last solve
  virtual long long retries() const { return 0; }                         // numerical-recovery re-solves (total)
  virtual long long primalSolves() const { return 0; }                    // solves run by primal simplex (total)
  virtual long long dualSolves() const { return 0; }                      // solves run by dual simplex (total)
  // basis: one status per
  // column and per row, 0 basic, 1 nonbasic at the lower bound (rows: at the rhs of a 'G'/'E'
  // row), 2 nonbasic at the upper bound (rows: at the rhs of an 'L' row). getBasis is false when
  // no basis is available; setBasis is false when the backend rejects it (then it solves cold).
  virtual bool getBasis(std::vector<int> &cols, std::vector<int> &rows) const = 0;
  virtual bool setBasis(const std::vector<int> &cols, const std::vector<int> &rows) = 0;
  // MIP over the current rows and columns with the listed columns integer (cover heuristic,
  // ): node limit and time limit (s); Optimal or Limit with a feasible point
  // (primal() and objective() hold it), Infeasible / Error otherwise. The model is restored to
  // an LP afterwards.
  virtual Status solveInteger(const std::vector<int> &intCols, long nodeLimit, double timeLimit) = 0;
};

// "highs"; nullptr for any other name.
std::unique_ptr<LpBackend> makeBackend(const std::string &name, const LpOptions & = LpOptions());

}  // namespace lbp::lp
