// XCheck.h — the independent checker of an xred log. It shares no code with Xred.cpp / ExactCover.cpp:
// a plain bitset subset-sum DP (one shift per item) and a brute-force memoised DFS.
//
// The log (written by BranchPrice.cpp, rules from Xred.cpp):
//   xred 1 / instance NAME / C c L l / items <w:t.t..>x<m> ...      the root multiset (checked against the instance: w_i, d_i)
//   (or root n/a: no root presolve, σ != 0 at the root; node blocks only)
//   X1 bin A B | X1 bin A                                           w sums to C
//   X2 bin A X Y [Z] ; ...                                          full; for every pair of Q: no completion of A avoiding both
//   X3 merge A X ; ... | X3 bin A X ; ...                           A has a completion, none avoiding every item of weight w_X
//   X4 bin A S.. ; ...                                              full; with k_u - 1 copies of each weight u of S, A has no completion
//   X0 a A ; ...                                                    A has no completion
//   end CAP work N / residual k ITEMS                               the replayed multiset must equal ITEMS
//   note ...                                                        information (e.g. note dfs capped nodes N t S), not verified
//   decision x0 | empty | dfs found ... | dfs infeasible ... | dfs limit | solver packing ... | solver nopacking ... | solver open ... | none
// | backdoor found...
//   bin ITEMS                                                       (packing decisions) the residual's bins: full, a partition of R
//   xsearch begin / snode ID / rules / sbranch ID a A / child ID bin A S.. / sfail ID x0 | memo ID2 | exhausted k K / xsearch end
//                                                                   the tree of an "xsearch infeasible" decision: each node's rules
//                                                                   re-verified; each branching's children = every completion of A
//                                                                   (independent enumeration), each child's subtree failed; a memo hit
//                                                                   names an earlier failed node with the same weight multiset
//   verdict packing | nopacking | open
//   node ID C c L l / items ... / apart i-j ... / rules / endnode RESULT     node blocks (X0, X3, X4 under the node's apart rules)
// A "dfs infeasible" decision is re-proved by the brute-force DFS; a "solver nopacking" decision is the B&P closure of the reduced
// instance (its own certificates); xcheck verifies the reductions and reports the decision kind.
#pragma once

#include <string>

#include "lbp/Instance.h"

namespace lbp::bp {

struct XCheckResult {
  bool pass = false;
  std::string why;              // the first failure (empty on pass)
  std::string verdict = "-";    // the log's verdict
  std::string decided = "-";    // x0 | empty | dfs | xsearch | solver | backdoor | none
  long rules = 0, node_blocks = 0, node_rules = 0, dps = 0;
  long long dfs_nodes = 0;
  double t = 0;
};

// in: the original instance (the items line must match it); dfsNodeCap: the brute-force DFS's node cap (a capped DFS fails the check)
XCheckResult xcheckText(const std::string &text, const Instance &in, long long dfsNodeCap = 200000000LL);
XCheckResult xcheckFile(const std::string &path, const Instance &in, long long dfsNodeCap = 200000000LL);

}  // namespace lbp::bp
