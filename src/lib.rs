//! A confidence value in [0, 1] with updates, decay and fusion.
//!
//! See the crate README for the textbook treatment: update is one
//! exponential-smoothing step, decay is linear, `fuse` is the harmonic
//! mean and `fuse_bayesian` is Bayes' rule from even odds.

#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctests;

/// A confidence value in `[0, 1]` with an age counter and linear decay.
///
/// Invariant: the value is always in `[0, 1]` and never NaN.
pub struct Confidence {
    value: f64,
    age: u32,
    min: f64,
    max: f64,
    decay_rate: f64,
}

/// A number in [0, 1], or 0 (no confidence) for NaN.
fn unit(x: f64) -> f64 {
    if x.is_nan() {
        0.0
    } else {
        x.clamp(0.0, 1.0)
    }
}

impl Confidence {
    pub fn new(initial: f64) -> Self {
        Self::with_decay(initial, 0.01)
    }
    /// A decay rate that is negative or NaN is replaced by the default 0.01.
    pub fn with_decay(initial: f64, decay_rate: f64) -> Self {
        let decay_rate = if decay_rate >= 0.0 { decay_rate } else { 0.01 };
        Self {
            value: unit(initial),
            age: 0,
            min: 0.0,
            max: 1.0,
            decay_rate,
        }
    }
    pub fn value(&self) -> f64 {
        self.value
    }
    pub fn age(&self) -> u32 {
        self.age
    }
    /// Move towards `evidence` by `weight`. Returns false and changes nothing
    /// if either is NaN.
    pub fn update(&mut self, evidence: f64, weight: f64) -> bool {
        if evidence.is_nan() || weight.is_nan() {
            return false;
        }
        let w = weight.clamp(0.0, 1.0);
        self.value = self.value * (1.0 - w) + evidence.clamp(0.0, 1.0) * w;
        self.value = self.value.clamp(self.min, self.max);
        true
    }
    pub fn decay(&mut self) {
        self.value = (self.value - self.decay_rate).max(self.min);
        self.age = self.age.saturating_add(1);
    }
    /// Harmonic mean. NaN if an input is not in [0, 1].
    pub fn fuse(a: f64, b: f64) -> f64 {
        if !(0.0..=1.0).contains(&a) || !(0.0..=1.0).contains(&b) {
            return f64::NAN;
        }
        if a + b == 0.0 {
            0.0
        } else {
            2.0 * a * b / (a + b)
        }
    }
    /// Bayes' rule for two independent estimates of the same yes/no question,
    /// starting from even odds: `ab / (ab + (1-a)(1-b))`. NaN if an input is
    /// not in [0, 1], or if one says certainly yes and the other certainly no.
    pub fn fuse_bayesian(a: f64, b: f64) -> f64 {
        if !(0.0..=1.0).contains(&a) || !(0.0..=1.0).contains(&b) {
            return f64::NAN;
        }
        let yes = a * b;
        yes / (yes + (1.0 - a) * (1.0 - b))
    }
    /// NaN if the bounds are NaN or `lo > hi`.
    pub fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
        if lo <= hi {
            v.clamp(lo, hi)
        } else {
            f64::NAN
        }
    }
    pub fn is_expired(&self, max_age: u32) -> bool {
        self.age >= max_age
    }
    /// Raise the value. Returns false for a negative or NaN amount.
    pub fn boost(&mut self, amount: f64) -> bool {
        let ok = amount >= 0.0;
        if ok {
            self.value = (self.value + amount).min(self.max);
        }
        ok
    }
    /// Lower the value. Returns false for a negative or NaN amount.
    pub fn weaken(&mut self, amount: f64) -> bool {
        let ok = amount >= 0.0;
        if ok {
            self.value = (self.value - amount).max(self.min);
        }
        ok
    }
    pub fn reset(&mut self, initial: f64) {
        self.value = unit(initial);
        self.age = 0;
    }
    pub fn score(&self) -> f64 {
        self.value * (1.0 - self.age as f64 * 0.01).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_new() {
        let c = Confidence::new(0.8);
        assert!((c.value() - 0.8).abs() < 1e-6);
        assert_eq!(c.age(), 0);
    }
    #[test]
    fn test_clamp_low() {
        let c = Confidence::new(-0.5);
        assert!(c.value() >= 0.0);
    }
    #[test]
    fn test_clamp_high() {
        let c = Confidence::new(1.5);
        assert!(c.value() <= 1.0);
    }
    #[test]
    fn test_update() {
        let mut c = Confidence::new(0.5);
        c.update(1.0, 0.5);
        assert!((c.value() - 0.75).abs() < 1e-6);
    }
    #[test]
    fn test_decay() {
        let mut c = Confidence::new(1.0);
        c.decay();
        assert!(c.value() < 1.0);
        assert_eq!(c.age(), 1);
    }
    #[test]
    fn test_fuse() {
        assert!((Confidence::fuse(0.6, 0.4) - 0.48).abs() < 1e-6);
    }
    #[test]
    fn test_fuse_bayesian() {
        assert!((Confidence::fuse_bayesian(0.5, 0.5) - 0.5).abs() < 1e-6);
    }
    #[test]
    fn test_boost() {
        let mut c = Confidence::new(0.5);
        c.boost(0.3);
        assert!((c.value() - 0.8).abs() < 1e-6);
    }
    #[test]
    fn test_weaken() {
        let mut c = Confidence::new(0.5);
        c.weaken(0.3);
        assert!((c.value() - 0.2).abs() < 1e-6);
    }
    #[test]
    fn test_reset() {
        let mut c = Confidence::new(0.1);
        c.age = 50;
        c.reset(0.9);
        assert_eq!(c.age(), 0);
        assert!((c.value() - 0.9).abs() < 1e-6);
    }
    #[test]
    fn test_expired() {
        let mut c = Confidence::new(0.5);
        c.age = 100;
        assert!(c.is_expired(50));
        assert!(!c.is_expired(200));
    }
    #[test]
    fn test_score_fresh() {
        let c = Confidence::new(0.8);
        assert!(c.score() > 0.7);
    }
    #[test]
    fn test_score_aged() {
        let mut c = Confidence::new(0.8);
        for _ in 0..50 {
            c.decay();
        }
        assert!(c.score() < c.value());
    }
    #[test]
    fn test_with_decay() {
        let c = Confidence::with_decay(0.9, 0.05);
        assert!((c.value() - 0.9).abs() < 1e-6);
    }
    #[test]
    fn test_fuse_zero() {
        let r = Confidence::fuse(0.0, 0.5);
        assert!(r.abs() < 1e-6);
    }
    #[test]
    fn test_update_weight_clamp() {
        let mut c = Confidence::new(0.5);
        c.update(1.0, 2.0);
        assert!(c.value() <= 1.0);
    }
    #[test]
    fn bayes_matches_counting() {
        // two sensors right with probability a and b, even prior: count worlds
        for i in 1..20 {
            for j in 1..20 {
                let (a, b) = (i as f64 / 20.0, j as f64 / 20.0);
                let (mut yes, mut all) = (0u32, 0u32);
                for truth in [false, true] {
                    for x in 0..20 {
                        for y in 0..20 {
                            if (x < i) == truth && (y < j) == truth {
                                all += 1;
                                yes += u32::from(truth);
                            }
                        }
                    }
                }
                assert!((Confidence::fuse_bayesian(a, b) - yes as f64 / all as f64).abs() < 1e-12);
            }
        }
        assert!(Confidence::fuse_bayesian(1.0, 0.0).is_nan());
    }
    #[test]
    fn nan_gains_nothing() {
        let mut c = Confidence::new(f64::NAN);
        assert_eq!(c.value(), 0.0);
        assert!(!c.boost(f64::NAN));
        assert!(!c.update(f64::NAN, 1.0));
        assert_eq!(c.value(), 0.0);
        assert!(Confidence::clamp(0.5, 1.0, 0.0).is_nan());
    }
}
