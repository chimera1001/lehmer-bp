# combo — notes

Source: the original `combo.c` (1284 lines, Martello–Pisinger–Toth, revised
Dec 2002) and `combo.h`. Paper: Martello, Pisinger, Toth, "Dynamic programming
and strong bounds for the 0-1 knapsack problem", Management Science 45 (1999);
the core/DP machinery is that of minknap (Pisinger, "A minimal algorithm for
the 0-1 knapsack problem", OR 45, 1997). Line numbers below refer to the original.

## 1. Data structures
| struct | fields | role |
|---|---|---|
| `item` (102) | `p, w` (long), `x` (int) | items; the array is permuted in place (no ids) |
| `interval` (109) | `f, l` (item*) | a block of items that was partitioned but not sorted |
| `state` (115) | `psum, wsum` (long), `vect` (unsigned long) | DP state: profit/weight of a partial solution *relative to the full array* (items left of the core fixed to 1, right of it to 0), and the last 64 core decisions as bits |
| `partset` (122) | `size, fset, lset, set1, setm`; `vno, vitem[64], ovitem[64], ovect` | the state list (sorted by `wsum`, strictly increasing `psum`, i.e. a Pareto list) inside a fixed array; ring buffer of the last 64 items multiplied (`vitem`) and the snapshot at the last improvement (`ovitem`, `ovect`) |
| `allinfo` (136) | item range, core `[s,t]`, break item `b`, sorted part `[fsort,lsort]`, capacity `c`, incumbent `z`/`zwsum`, `lb`, `ub`, `dantzig`, `psumb/wsumb` (break solution), `ps,ws,pt,wt` (bound items), the two interval stacks `intv1` (left, grows up) / `intv2` (right, grows down) in one array, solution representation (`fullsol`, `fsol/lsol`, `ffull`) | everything for one (recursive) call |

## 2. Algorithm (expanding core + DP with state reduction)
1. `partsort(PARTITION)` (416): quick-select by ratio p/w (comparisons by the
   cross product `DET`) that locates the break item; the discarded halves are
   pushed as unsorted intervals (left = high ratio, right = low ratio).
2. `findbreak` (1193): break item `b`, break solution (all items before `b`),
   Dantzig bound `psumb + floor(r * p_b / w_b)`.
3. `findcore` (1072): initial core `{b-1, b, b+1}` plus the items of four greedy
   completions (forward/backward, and a second of each) and the first/last item;
   these are moved out of their intervals by `swapout` (1032). The core items are
   enumerated by `multiply` with **no reduction** ("reductions are not allowed").
4. Main loop (1255): alternately `multiply` the next item on the right
   (`t`, add it) and on the left (`s`, remove it), each followed by `reduceset`.
   When the sorted part is exhausted, `expandcore` (912) pops the next interval,
   `simpreduce`s it (items that cannot be in an improving solution are dropped),
   sorts it (`partsort(SORTALL)`) and continues. Stops when the state set is
   empty or `z >= ub`.
5. `multiply` (643): merges the list with its shift by `(±p_h, ±w_h)`, keeping only
   undominated states (strictly increasing psum along increasing wsum); records
   the decision bit in `vect` (bit `vno`).
6. `reduceset` (952): `findvect` (888, binary search) gives the last state with
   `wsum <= c`; if it beats `z`, `improvesol` (309) records it. Then every state
   is tested with the **Dembo–Hammer-type bound** against the next item on the
   relevant side: states with `wsum <= c` against the next right item
   `(pt,wt)` — `psum + (c - wsum)·pt/wt >= z+1`; states with `wsum > c` against
   the next left item `(ps,ws)`. Expressed without division as
   `DET(psum-z-1, wsum-c, p, w) >= 0`. If a side is exhausted (`atstart`/`atend`),
   the corresponding half is dropped entirely.
7. `haschance` (583): an item is multiplied only if the Dembo–Hammer bound with
   the break item allows an improvement (the stronger per-state test is compiled
   out, `#undef HASCHANCE`).

## 3. Bounds, heuristics, reductions
- **Dantzig** (LP) bound: `findbreak`; initial `ub` unless the caller gives one.
- **Dembo–Hammer** bound: `reduceset`, `haschance`, `simpreduce` (all via `DET`).
- **Cardinality bounds** (`surrelax`, 778): `minweights` (467) gives `card1`
  (max number of items: smallest weights that fit), `maxprofits` (502) gives
  `card2` (min number of items to exceed `z`). With `b1` = number of items in
  the break solution, four cases select `sum x <= b1` and/or `sum x >= b1+1`.
- **Surrogate relaxation** (MPT's "strong bound"): the cardinality constraint is
  surrogated with multiplier `s` (added to every weight, capacity `c + s·card`);
  `surbin` (698) binary-searches `s` on the sign of the LP bound's slope;
  `solvesur` (730) solves the surrogate problem exactly by a recursive `combo`
  with `relx = TRUE`; its value updates `ub`, and if the solution has exactly
  `card` items it is feasible and may improve `z` (stored as a full copy,
  `fullsol = TRUE`). Triggered once when `size > MINSET = 2000`.
- **DP heuristic** (`heuristic`, 1141): once `size > MINHEUR = 10000`, tries to
  add one item from the remaining right (or remove one from the left) intervals
  to the best state; the best such item is moved into the core.
- **Rudimentary divisibility** (`rudidiv`, 391): once `size > MINRUDI = 1000`,
  if all items that may still change have weights with gcd `x > 1`, the
  capacity is reduced to `ws + x·floor((c-ws)/x)`.
- **simpreduce** (844): drops interval items whose Dembo–Hammer bound (break
  item) is below `z+1`.
- **Solution reconstruction** (`definesolution`, 331): from the 64-bit partial
  vector and `ovitem`; the core items older than the last 64 decisions are
  recovered by a recursive `combo` on the remaining core with capacity
  `wsum`, `lb = psum-1`, `ub = psum`.

## 6. Port (`third_party/combo/combo.c`)
See the changelog at the top of `combo.c`. API: `combo.h`.
- Types: input `itype`/`ptype` from `kstypes.h`; internally `stype` (int64) for p
  and w in both configurations; products `__int128`. Overflow guard at entry:
  Σp ≤ 2⁶², Σw + (n+1)·max w ≤ 2⁶² (surrogate weights and capacities), and
  max p · max w ≤ INT64_MAX — otherwise `KS_OVERFLOW`.
- Reentrancy: no global/static mutable data; the workspace owns 64 recursion
  levels of buffers (states, intervals, copies), grown on demand and reused.
- Pre-processing (B5): w > c or p ≤ 0 → x = 0; w = 0 < p → x = 1 and added to z;
  n = 0, every item fitting → solved directly. The recursive core also guards
  "every item fits" and empty ranges (the original's crash).
- `ub`: the stop rule is `z >= min(ub, Dantzig)`.
- `surbin` compares the surrogate LP bounds as **exact fractions**
  (`psum + r·p_b/(w_b+s)`), as the original does with doubles. A first port
  compared their floors; on ties of the floor it kept an earlier multiplier,
  which changed the surrogate problem. On knapPI_4_5000_10⁷ #3 (inverse strongly
  correlated, w = p + 10⁶) the original picks s = −10⁶ (surrogate weights
  w + s = p: a subset-sum problem that combo closes at once), the floor version
  kept s = −999 999 (weights p + 1) and that sub-problem generated 3.4·10⁸ states
  (> 12 GB, killed by MemoryMax) instead of finishing in 2 ms. The multiplier
  choice is therefore part of the algorithm's behaviour, not a detail.
- `relx` keeps the original meaning (TRUE = do not solve the surrogate
  relaxation). The original's comment "relx: stop at first solution >= ub" describes
  what `ub` does in the original; both are kept as in the original.
- `lb`: solutions are reported only if better than `lb`; otherwise `z = lb`,
  `xvalid = FALSE` (field added to `combo_result`, as is `combo_stats`).

## 7. K-best (B6) — design and correctness
**Why the final state list is not enough.** At termination combo's state list is
empty or contains only states that can still beat the incumbent: `reduceset`
removes every state whose bound is ≤ z, and dominance keeps one state per
Pareto point. So "the final core DP states" do not contain the k best
solutions, and the 64-bit partial vectors cannot reconstruct an arbitrary
state's solution exactly (`definesolution` re-solves a sub-knapsack, which may
return a *different* vector of the same or higher value). Test C8 requires the
true top-k, so `kbest >= 2` runs a separate mode:

1. **K-dominance** (`multiply_k`): the merge visits candidates in non-decreasing
   weight and discards one only if K already kept states (all of weight ≤ its
   weight) have profit ≥ its profit (a sorted array of the K largest kept
   profits). All states are distinct vectors (each state is a distinct set of
   core decisions).
2. **Threshold** (`reduceset_k`): z:= the K-th largest value among the
   recorded solutions and the live feasible states (disjoint sets of distinct
   vectors), or `lb` while fewer than K are known. The bound tests of
   `reduceset`, `haschance` and `simpreduce` use this z.
3. **Recording**: a feasible state is offered to the K-best list whenever it
   leaves the set (pruned, or dropped because no right items remain) and at the
   end. When no right item remains but left items do, a feasible state is kept
   while its value exceeds z (its descendants — removals of left items — are
   distinct vectors that may still be among the top K; the original drops them
   because it only needs the best one).
4. **Exact vectors**: `vect` holds the index of a history node
   (item flipped relative to the break solution, parent node); the vector is
   the break solution with the flips along the chain. Nodes unreachable from the
   live states and the K-best list are garbage-collected (mark, compact; parents
   precede children, so one forward pass remaps).
5. Surrogate relaxation, the DP heuristic and `rudidiv` are off in this mode
   (their incumbent logic assumes K = 1). `ub` only stops the search when K
   solutions of value ≥ ub are known.

*Correctness (top-K values).* Let v₁ ≥ … ≥ v_K be the K largest values over
distinct feasible vectors of the reduced item set. (a) A K-dominated state S is
discarded only if K distinct kept states Sᵣ have w(Sᵣ) ≤ w(S), p(Sᵣ) ≥ p(S);
for any completion E (decisions on items not yet processed, the same set for all
states) the K vectors Sᵣ+E are distinct, feasible if S+E is, and of value
≥ p(S+E). (b) A state is pruned by the bound only if no completion exceeds z,
and z is the value of the K-th best of K known distinct vectors. (c) Every live
feasible state is eventually offered. By induction over the processing steps (as
in of the), for every vector a there are always K
distinct vectors with value ≥ p(a) that are recorded or still representable,
so the final list's values are exactly v₁…v_K (ties in any order).
The vectors range over the **reduced item set** (x = 0 for p ≤ 0 or w > c,
x = 1 for w = 0 < p): vectors that add a zero-profit item are not reported.
For pricing this is what is wanted (a column with an extra zero-dual item is
dominated); the reference `ref_kbest01` uses the same definition.

*Cost.* The K-best mode does no surrogate relaxation and keeps up to K times
more states; measured in the benchmark (`kbest ∈ {0,10,50}`).

## Incumbent callback
`combo_workspace_set_incumbent_cb(ws, cb, ctx)`: in a plain-mode call (kbest <= 1), at recursion level 0,
`improvesol` reports its state when the break solution plus the last MAXV = 64 recorded changes explain
the state's profit and weight exactly (the case `definesolution` resolves without a recursive call; any
set with the state's profit and weight is a valid solution of that value), and `solvesur` reports the
full solutions it saves. Item ids are the caller's indices, the pre-processed zero-weight items lead every
report, values include them. Skipped partial incumbents: `stats.harvest_skipped`; reported:
`stats.harvested`. The search is unchanged (test_bouknap `harvest`: same z with and without the callback,
every report feasible, strictly increasing values, both configurations).
