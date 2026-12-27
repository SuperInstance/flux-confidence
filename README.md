# flux-confidence

One number in `[0, 1]` that moves toward evidence, fades linearly with
age, and fuses with a second such number by harmonic mean or by Bayes'
rule — nothing else is modelled.

## Why it exists

Agent code repeatedly needs a scalar answer to: *how much do I currently
believe this, given evidence that arrives over time and sometimes from
two sources at once?* This crate is the smallest reusable form of that
scalar: a value, an age counter, a linear decay rate, and two closed-form
fusion rules, with every out-of-range input either clamped or refused
explicitly.

Negative space. This is **not** a probability distribution, a Bayesian
filter, or a calibration method. It stores no variance, no sample count,
and no history; two beliefs with the same value but wildly different
amounts of supporting evidence are indistinguishable here. It does not
learn its decay rate or its update weights. If you need a posterior over
a state, use a filtering/statistics crate; if you need calibrated
probabilities from a classifier, use a calibration method on held-out
data. Use this crate only when a single bounded score with explicit
update/decay/fusion arithmetic is exactly the abstraction you want.

Prior art, checked 2026-12-27 on crates.io: general statistics crates
(e.g. `statrs`) provide distributions and moments, not an ageing
confidence scalar; no claim of uniqueness is made. The fusion formulas
below are textbook (harmonic mean; Bayes' rule from even odds), not new.

## Theory

### State and invariant

`Confidence` holds `value: f64`, `age: u32`, and a `decay_rate: f64`.
**Invariant:** after every public operation, `value ∈ [0, 1]` and is not
NaN. Construction establishes it (`unit(x)` maps NaN to `0.0` and clamps
everything else, including infinities, into `[0, 1]`), and each mutator
below preserves it; the invariant is pinned by a sweep test over
adversarial inputs (NaN, ±∞, ±1e308, negatives) in `src/lib.rs`.

`new(initial)` uses decay rate `0.01`. `with_decay(initial, rate)`
replaces a negative or NaN rate with `0.01`; a rate of `+∞` is accepted
as given (one `decay()` then sends the value to `0`).

### Update: exponential smoothing, one step

`update(evidence, weight)` computes, with `w = clamp(weight, 0, 1)` and
`e = clamp(evidence, 0, 1)`:

```text
value ← (1 − w)·value + w·e
```

This is one step of exponential smoothing (Holt 1957; Brown 1959). It is
a convex combination, so the result lies between the old value and the
(clamped) evidence — an invariant test asserts exactly that on a grid.
Repeated updates with constant evidence `e` and weight `w` converge
geometrically: after `n` steps the gap to `e` is multiplied by
`(1 − w)^n`. NaN evidence or NaN weight is refused: the method returns
`false` and changes nothing. Infinities are not refused; they clamp
(`evidence = +∞` acts as `1`, `weight = +∞` acts as `1`).

### Decay: linear, not exponential

`decay()` computes `value ← max(value − decay_rate, 0)` and increments
`age` (saturating at `u32::MAX`). This is **linear** decay: a value of
`0.75` at the default rate reaches `0` after exactly 75 decays, and the
half-life depends on the starting value. Do not read it as exponential
forgetting; there is no half-life parameter.

`score()` returns `value · max(1 − 0.01·age, 0)`. Note the double
counting, stated plainly: if you call `decay()` each tick, the value
already falls linearly *and* `score()` multiplies by a second
age factor that reaches `0` at age 100 regardless of the decay rate.
`score()` is a ranking heuristic, not a probability.

`is_expired(max_age)` is `age >= max_age` (so `is_expired(0)` is always
true). `boost(amount)` / `weaken(amount)` add/subtract with clamping to
`[0, 1]` and return `false`, changing nothing, for negative or NaN
amounts; `+∞` is accepted and saturates. `reset(initial)` re-clamps the
value and zeroes the age; the decay rate is kept.

### Fusion I: harmonic mean

`fuse(a, b) = 2ab / (a + b)` for `a, b ∈ [0, 1]`, with `fuse(0, 0) = 0`
by convention (the formula is 0/0 there). Outside `[0, 1]`, or for NaN,
it returns NaN. Properties, all pinned by tests: `fuse(a, a) = a`;
`min(a, b) ≤ fuse(a, b) ≤ max(a, b)`, and `fuse(a, b)` is closer to
the weaker source than the arithmetic mean is (harmonic ≤ geometric ≤
arithmetic mean) — it answers "both must agree" rather than "pool the
evidence", but it is **not** capped by the weaker source:
`fuse(0.6, 0.4) = 0.48 > 0.4`.
`fuse(0.6, 0.4) = 0.48` exactly (0.48/1.0).

### Fusion II: Bayes' rule from even odds

`fuse_bayesian(a, b) = ab / (ab + (1 − a)(1 − b))`. Derivation: two
independent sensors each report "yes"; sensor 1 is right with
probability `a`, sensor 2 with probability `b`; the prior is even.
`P(truth = yes | both say yes) ∝ ½·ab` and
`P(truth = no | both say yes) ∝ ½·(1 − a)(1 − b)`; normalising gives
the formula. A counting test verifies it against brute-force enumeration
of sensor worlds on the grid `a, b ∈ {1/20, …, 19/20}` to within 1e-12.

Consequences: agreement amplifies (`fuse_bayesian(0.9, 0.9) =
0.81/0.82 ≈ 0.9878`); `0.5` is neutral (`fuse_bayesian(a, 0.5) = a`);
opposite certainties are undefined (`fuse_bayesian(1, 0)` is NaN, as is
any input outside `[0, 1]`). The independence assumption is the caller's
responsibility: fusing two readings of the *same* sensor double-counts
evidence and overstates confidence. There is no prior parameter; a
non-even prior must be folded in by the caller (in odds form, multiply
the odds `a/(1−a)` by the prior odds and by `b/(1−b)`).

## Worked example

```rust
use flux_confidence::Confidence;

let mut c = Confidence::new(0.5);
assert!(c.update(1.0, 0.5)); // halfway to the evidence
assert_eq!(c.value(), 0.75);
c.decay(); // linear: 0.75 - 0.01
assert!((c.value() - 0.74).abs() < 1e-12);
assert_eq!(c.age(), 1);

// Harmonic fusion sits between the inputs, nearer the weaker; Bayes amplifies agreement.
assert!((Confidence::fuse(0.6, 0.4) - 0.48).abs() < 1e-12);
assert!((Confidence::fuse_bayesian(0.9, 0.9) - 0.81 / 0.82).abs() < 1e-12);

// Refusals are explicit, never silent corruption.
assert!(!c.update(f64::NAN, 0.5));
assert!(Confidence::fuse_bayesian(1.0, 0.0).is_nan());
assert_eq!(Confidence::new(f64::NAN).value(), 0.0);
```

Measured cost (2026-12-27, ProArt WSL x86_64, release build, single run):
every operation is O(1) arithmetic on three fields; the crate has zero
dependencies and the full test suite (unit + doctests) runs in well
under a second. No benchmark number is quoted because there is no
non-trivial computation to benchmark.

## API guide

Install:

```toml
[dependencies]
flux-confidence = "0.2.1"
```

Exact public surface (all of it; there are no other public items):

| Signature | Effect | Failure mode |
|---|---|---|
| `Confidence::new(initial: f64) -> Self` | clamp to `[0,1]`, rate 0.01 | NaN → 0.0 |
| `Confidence::with_decay(initial: f64, decay_rate: f64) -> Self` | as above, custom rate | negative/NaN rate → 0.01 |
| `value(&self) -> f64` / `age(&self) -> u32` | accessors | — |
| `update(&mut self, evidence: f64, weight: f64) -> bool` | smoothing step | NaN in → `false`, unchanged |
| `decay(&mut self)` | linear fade, age + 1 | saturates at 0 / `u32::MAX` |
| `boost(&mut self, amount: f64) -> bool` | add, clamp to 1 | negative/NaN → `false` |
| `weaken(&mut self, amount: f64) -> bool` | subtract, clamp to 0 | negative/NaN → `false` |
| `reset(&mut self, initial: f64)` | new value, age 0 | NaN → 0.0 |
| `score(&self) -> f64` | `value·max(1−0.01·age,0)` | heuristic, see Theory |
| `is_expired(&self, max_age: u32) -> bool` | `age >= max_age` | — |
| `Confidence::fuse(a: f64, b: f64) -> f64` | harmonic mean | outside `[0,1]` → NaN |
| `Confidence::fuse_bayesian(a: f64, b: f64) -> f64` | Bayes, even prior | outside `[0,1]`, or (1,0)/(0,1) → NaN |
| `Confidence::clamp(v: f64, lo: f64, hi: f64) -> f64` | `f64::clamp` | `lo > hi` or NaN bound → NaN; NaN `v` → NaN |

Nothing panics. There is no error type; refusal is `false` or NaN as
tabulated. `Confidence` derives no traits (no `Clone`/`Debug`/`Copy` in
0.2.1); construct a new one from `value()` if you need a copy — note
that loses age and decay rate.

## Honest limitations

- No uncertainty representation: value only, no variance or count.
- Decay is linear with a caller-chosen rate; no wall-clock integration —
  the caller decides what a "tick" is.
- `score()` double-counts age if combined with `decay()` (see Theory).
- `fuse_bayesian` assumes independence and an even prior; neither is
  checked or parameterised.
- Bounds are fixed at `[0, 1]`; there is no configurable min/max despite
  internal fields suggesting otherwise.
- `f64` only; no `no_std` claim is made (the crate happens to use only
  `core`-available arithmetic, but that is untested).

## Not this? Look next

- Need a posterior distribution, moments, or sampling? Use a statistics
  crate such as `statrs` — this crate cannot represent spread at all.
- Need trust-weighted *routing* between agents rather than a belief
  scalar? Use `plato-relay` — its trust values are edge weights in
  `[0, 1]` with half-life decay, a different object from this value.
- Need similarity between constraint codes? Use `flux-hdc` — Hamming
  similarity of hypervectors, not a confidence.

## Goes with

Recipe: sensor readings → `Confidence::update` per reading →
`Confidence::fuse_bayesian(a, b)` to combine two independent sensors'
values → gate an action on `value()` and `is_expired(max_age)`.
Downstream, a plain `f64` in `[0, 1]` is the handoff type: it can be
stored as a tile confidence in `plato-room` (front-matter
`confidence: 0.95`) or used as a trust level via
`plato-relay`'s `set_trust(from, to, level as f32)`. Upstream, anything
that produces a number in `[0, 1]` (a classifier score, a similarity)
can feed `update` as evidence — calibration of that number is upstream's
problem, not solved here.

## Help improve / expand

- Add `#[derive(Debug, Clone, Copy, PartialEq)]` to `Confidence` in
  `src/lib.rs`; done = `cargo test --all-targets` green and a test
  asserting a clone preserves age and decay rate.
- Add `fuse_bayesian_with_prior(a, b, prior)` (odds form, Theory above)
  with the counting test extended to a non-even prior; done = grid test
  within 1e-12 and `fuse_bayesian(a, b)` unchanged.
- Replace the dead `min`/`max` fields with constants, or make bounds
  configurable with invariant tests; done = clippy `-D warnings` clean.

## Interconnections

Part of the FLUX/PLATO family of small crates. Handoffs are plain
`f64 ∈ [0, 1]` values to `plato-room` tile confidence and `plato-relay`
trust levels (see Goes with). The map of the family lives in the
`synergy-brainstorming` repository (`INTERCONNECTIONS.md`).

## References

- Bayes, T. (1763). "An Essay towards solving a Problem in the Doctrine
  of Chances." *Philosophical Transactions of the Royal Society* 53.
- Brown, R. G. (1959). *Statistical Forecasting for Inventory Control*.
  McGraw-Hill. (Exponential smoothing.)
- Holt, C. C. (1957). "Forecasting Seasonals and Trends by Exponentially
  Weighted Moving Averages." ONR memorandum (reprinted *Int. J.
  Forecasting* 20, 2004).

## License

MIT
