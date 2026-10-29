# bouknap — notes

Source: the original `bouknap.c` (896 lines, Pisinger 1993/94, revised 1999).
Paper: Pisinger, "A minimal algorithm for the bounded knapsack problem", IPCO IV,
LNCS 920 (1995) 95–109. Line numbers refer to the
original; equation numbers to the paper.

## 1. Data structures
| struct | fields | role |
|---|---|---|
| `item` (120) | `p, w` (short), `m` (short), `x` (int\* into the caller's array) | item types, permuted in place |
| `interval` (128) | `f, l` | partitioned, unsorted blocks (left / right of the break item) |
| `state` (134) | `psum, wsum` (long), `vect` (unsigned long) | DP state **relative to the break solution** (items before b at x = m, from b on at 0); `vect` = bits of the last 64 changes |
| `stateset` (141) | `size, fset, lset` | the state list (Pareto: increasing wsum and psum) |
| `reftype` (148) | `i` (item\*), `no` (± copies) | one entry of the change ring buffer |
| `solstrct` (154) | `list[64]`, `pos`, `psum, wsum, vect`, core `a, b` | ring buffer of the last 64 changes; `optsol` is its snapshot at the last improvement |
| `allinfo` (164) | item range, core `[s,t]`, break item `b`, sorted part `[fsort, lsort]`, `ftouch/ltouch`, `c` (relative capacity `c* − w̄`), `cstar`, `z` (relative incumbent), `zstar`, bound items `ps,ws,pt,wt`, `sol/optsol`, `dantzig`, `ub`, `psumb/wsumb`, flags `firsttime/welldef`, interval stacks, debug counters | one call |

## 2. Algorithm
1. `partsort(PARTIATE)` (447): quick-select by efficiency p/w (median of a √d-spaced
   sample when d > 100, `median` 396) weighted by `m·w`; discarded halves become
   intervals. `findbreak` (763): break item type b (eq. 5), break solution
   (x = m before b), relative Dantzig bound `floor((c* − w̄)·p_b / w_b)` (eq. 6), and a
   greedy completion from b on as the initial incumbent (`z = greedy − 1 − p̄`, so the
   greedy solution itself counts as an improvement).
2. Main loop (861–882), the paper's procedure: core `[s,t] = [b−1, b]`; alternately
   `tighten` + `multiply` item type t (insert copies) and s (remove copies), each followed
   by `reduceset`. Stop when the state set is empty or `z == ub`.
3. **Multiplicities** (`multiply` 557 → `merge` 503): item type h with bound d is
   added as binary chunks 1, 2, 4, …, remainder (transformation (2) applied to one type);
   every chunk is one merge of the state list with its shift by `(±k p_h, ±k w_h)`,
   keeping the Pareto front. So the DP is O(c·Σ⌈log₂ d_j⌉) (eq. 13).
4. `reduceset` (660): improves z with the best feasible state (`findvect` + `improvesolution`),
   extends the sorted core when needed (pop an interval, `simpreduce`, `partsort(SORTALL)`;
   when a side is exhausted, the "world's most / least efficient item" sentinels
   `PMAX/WMAX = 1/0`, `PMIN/WMIN = 0/1` are used), then fathoms states with the
   Dembo–Hammer-type bound (eqs. 14–15): feasible states against the next right item
   `(pt, wt)`, infeasible ones against the next left item `(ps, ws)`.
5. `simpreduce` (577): the weak bound (eq. 17) with the break item fixes whole item types
   at their LP value (x = m left, x = 0 right).
6. `tighten` (620): the enumerative bound (eqs. 30/31, the strong form): the largest
   number of copies d ≤ m for which some state could still beat z; `d = 0` fathoms the type.
7. **Solution vector** (`definesol` 334, paper): from the 64-entry change list of the
   improving state; if older changes are missing (`welldef` false), the main loop is rerun
   on the narrowed core with `c = wsum`, `z = psum − 1`, `ub = psum` (rounds, "iterates").

Bounds used: Dantzig (LP, eq. 6), Dembo–Hammer per state (eq. 15), weak type bound
(eq. 17), enumerative tightening (eqs. 30–32). No surrogate relaxation (so `relx` has
no meaning in this kernel).

## 5. Port (`third_party/bouknap/bouknap.c`, API `bouknap.h`)
See the changelog at the top of `bouknap.c`. Summary:
- `kstypes.h` types; internally p, w, m, x are int64 in both configurations; all products
  `__int128` (exact); entry checks Σ m p ≤ 2⁶², Σ m w ≤ 2⁶², max p·max w ≤ INT64_MAX
  → `KS_OVERFLOW`.
- Reentrant: no statics; the workspace owns the item copy, interval stack, two alternating
  state buffers, K-best structures, and (lazily) a combo workspace for the split variant.
- Pre-processing: m capped at ⌊c/w⌋; x = 0 for p ≤ 0, m ≤ 0, w > c; x = m for w = 0 < p;
  everything-fits and n = 0 solved directly.
- `definesol`: the next round's core range is clamped to the item array, and the
  bounds of the types in that range are reduced to the copies that can still change
  (x for types left of b, m − x from b on). **Found in Part D** (knapPI_5_10000_10⁵ #1 and
  #5 with bounds m ∈ [1,10]): a type is merged as several binary chunks; when a boundary
  type has some chunks among the 64 recorded changes and older chunks among the
  unrecorded ones, the next round re-enabled it with its full bound and reached the same
  profit/weight sums with an impossible count (x = −3, Σ p x = z + 75; the value z was
  right). **Confirmed in the original**: two short-safe instances (w ≤ 20 000, p ≤ 22 000,
  m ≤ 10, n 7 894 / 9 552, found by a random search with the unfixed port) make the
  unmodified original return the optimal value with one x_i outside [0, m_i]
  (` <ts>/orig_multiround_cases/`). Random searches with smaller R
  (4 000 instances, R = 1000) found no case: it needs a boundary type split into chunks
  across the 64-entry window, i.e. large cores. Regression test: `test_bouknap.c`
  `regression()`.
- lb/ub/limits as in combo. On a limit, the incumbent is returned if the current round
  has one, else the greedy solution of `findbreak` (now stored per item).
- `bouknap_solve_split`: chunks 1, 2, 4, …, remainder per type, solved by `combo_solve`
  (kbest ≤ 1).

## 6. K-best (kbest ≥ 2)
Distinct **count vectors** are wanted, so the binary chunks cannot be used (chunk sets
{1,2} and {3} give the same count). Each item type is merged as one group: every state
is combined with j = 0..d copies (`multiply_k`, a heap merge of the d+1 shifted lists in
non-decreasing weight), with K-dominance as in combo (a candidate is dropped only if K
kept states of weight ≤ its weight have profit ≥ its profit). The threshold z is the K-th
best value of (recorded solutions ∪ live feasible states); feasible states are offered to
the K-best list when they leave the set; when no right item types remain, a feasible state
is kept while its value exceeds z and left types remain; when both sides are exhausted
all states are offered and dropped. Histories are nodes (item, count delta, parent) with
garbage collection; memory budget as in combo (default 2 GiB → `KS_LIMIT`, nbest = 0).
`tighten`, `simpreduce` and the bound tests use the threshold z (same argument as in
combo, the notes there). Vectors range over the reduced item set (counts in [0, ⌊c/w⌋∧m],
x = m for zero-weight items).

## Incumbent callback of bouknap_solve_split
`bouknap_workspace_set_incumbent_cb(ws, cb, ctx)` forwards combo's incumbent callback on the split 0/1
instance and maps each report to counts over the item types (fixed zero-weight types from `prepare`
included). `bouknap_solve` ignores it. Test: `harvest()` in test_bouknap.c (10 000 calls, both configs).
