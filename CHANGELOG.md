# Changelog

## 1.0.1

Corrections to the certification of bounds and closures; the default configuration's results on the benchmark are unchanged.

- **Stabilization centre of child nodes.** A child's Wentges centre is built from its parent's final duals by row identity (items, each
  branching row, each cut at its own slot; 0 for the new branching row). In 1.0.0 a child of a node with cut rows received the parent's
  first cut dual in the slot of its new branching row and 0 in its cut slots, so a "≥" branching row could carry a negative multiplier.
- **Bounds only at sign-correct multipliers.** Every dual vector at which a bound is evaluated (the restricted master's duals, the
  blended Wentges point, the centre) is clipped to the signs of its rows; a bound at a wrong-signed vector is never used and is counted
  (`sign_bad_evals` in `lbp --csv`). Key `centre_fix` (default `on`; `off` restores 1.0.0's behaviour for comparisons).
- **No solver status as a proof.** An "infeasible" verdict of the HiGHS graph IP closes a root only when the engine's own exact search on
  the same graph (gcheck) confirms it (key `gip_check`, default `on`).
- **The tools' certificate gates the result.** A run whose reduction certificate fails the in-run independent check is reported
  `xcheck-fail`, not optimal (key `xcheck_gate`, default `on`).
- New test `test_certification` (ctest `certification.*`): the child centre, a minimal example of the 1.0.0 behaviour, 2 000 random
  instances checked node by node against brute force, the graph-IP and the xcheck gates.
- `paper/`: the runs of the `engine` and `tools-after-portfolio` configurations and the tree arms of the ablation were repeated with the
  corrected solver; `expected_tables.md` and `figure1_expected.pdf` are regenerated from them.

## 1.0.0

First public release.
