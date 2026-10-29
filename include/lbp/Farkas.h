// Farkas.h — certified infeasibility of a restricted master.
//
// The master is  Σ_a a λ_a (sense) d  over the patterns a of the node's space P (item rows 'G' or 'E', the node's pair /
// count rows, subset-row cut rows 'L', the arc row 'G' 1), λ >= 0, plus finitely many explicit columns (exchanges).
// A dual ray y (G rows >= 0, L rows <= 0, E rows free) is normalized (max |y| = 1), shifted by -2^-40 (the LP's
// tolerance must not survive the rounding), rounded down to p = floor(2^b y) (b <= 52) — rounding down keeps every sign
// condition — and is a certificate iff, in exact integers,
//     max_{a ∈ P} p·a <= 0   (every explicit column too)   and   p·d > 0;
// then no λ >= 0 satisfies the rows: 0 < p·d <= p·Aλ = Σ λ_a p·a <= 0. With bounded columns F (λ_a <= u_a) the max runs
// over P \ F (F excluded by branching) and the test is p·d - Σ_F u_a max(0, p·a) > 0. P may be replaced by a superset (an upper bound on
// the max keeps the test sound): the node's caps, the kept graph G when given (paths of G), the window load >= lo
// (knapsack space only). The pair / count / arc rows enter the max exactly through a small branch-and-bound on their hit
// status (each node one exact integer DP); cut rows with p <= 0 are dropped (their coefficients are >= 0: an upper bound).
// When the max is positive the argmax pattern is returned: a column with p·a > 0 that the restricted master is missing
// (the LP was not converged in the Farkas sense: column generation must go on).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "lbp/ColGen.h"
#include "lbp/GraphPricer.h"
#include "lbp/Instance.h"

namespace lbp::cg {

struct FarkasSpace {
  const Instance *in = nullptr;
  std::vector<int64_t> cap;           // per-type count caps of the node's patterns
  int64_t lo = -1;                    // window: load >= lo (knapsack space); -1 none
  const KeptGraph *G = nullptr;       // the node's kept graph (patterns = its paths); null: bounded knapsack
  std::vector<PairRow> pairs;
  std::vector<SrRow> cuts;
  int32_t forceArc = -1;              // the arc row's arc (G only)
  bool eqItems = false;               // item rows are equalities
  std::vector<int64_t> dem;           // residual demands (the together-or-neither rule needs d̄_i = d̄_j = 1)
  std::vector<std::pair<std::vector<int32_t>, double>> bounded;   // F: λ_a <= ub (column branches; ub 0 forbidden)
  // the node's hard Ryan-Foster rules (ColGen::capOk): apart rows ('L', rhs 0) and together-or-neither rows are applied
  // to the space exactly (the returned column is then a legal column of the node)
};

struct FarkasResult {
  bool certified = false;
  std::string why;                    // certified | max-positive | pd-nonpositive | sign | explicit-column | overflow | bb-time | bb-cut | no-ray
  int bits = 0;
  long double pd = 0;                 // p·d (exact integer, as long double for logs)
  long double best = 0;               // the max of p·a found (upper bound when certified)
  long bb_nodes = 0;
  std::vector<int32_t> column;        // argmax pattern with p·a > 0 (when found)
  double t = 0;
};

// y: one value per row in the order [items n | pairs | cuts | arc]; rhs: the rows' right-hand sides (same order);
// explicitCols: other columns of the master (sparse rows, coefficients), checked one by one
FarkasResult farkasCertify(const FarkasSpace &, const std::vector<double> &y, const std::vector<double> &rhs,
                           const std::vector<std::vector<std::pair<int, double>>> &explicitCols, double timeCap = 1.0);   // s per test

}  // namespace lbp::cg
