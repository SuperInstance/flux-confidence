# Changelog

## 0.2.1

- Textbook README: theory, worked examples, API/failure table, near-miss routing. No API or behaviour change; invariant tests added.

## 0.2.0

- `fuse_bayesian` is now Bayes' rule; before it returned less than either input when they agreed. One old test asserted 0.25 for (0.5, 0.5); the answer is 0.5.
- NaN can no longer enter the value (`boost(NaN)` set it to 1).
- `update`, `boost` and `weaken` return false for input they refuse.
- `clamp` returns NaN instead of panicking on reversed bounds.
- Unused `rand` dependency removed.
