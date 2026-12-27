//! Invariants stated in the README, pinned.
use flux_confidence::Confidence;

#[test]
fn value_stays_in_unit_interval_for_adversarial_inputs() {
    for x in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e308,
        -1e308,
        -1.0,
        2.0,
    ] {
        let mut c = Confidence::new(x);
        assert!((0.0..=1.0).contains(&c.value()), "new({x})");
        c.update(x, x);
        assert!((0.0..=1.0).contains(&c.value()), "update({x})");
        c.boost(x);
        assert!((0.0..=1.0).contains(&c.value()), "boost({x})");
        c.weaken(x);
        c.decay();
        assert!((0.0..=1.0).contains(&c.value()), "decay after {x}");
    }
}

#[test]
fn update_is_convex_combination_and_converges_geometrically() {
    for i in 0..=10 {
        for j in 0..=10 {
            let (v, e) = (i as f64 / 10.0, j as f64 / 10.0);
            let mut c = Confidence::new(v);
            assert!(c.update(e, 0.3));
            let (lo, hi) = if v < e { (v, e) } else { (e, v) };
            assert!(c.value() >= lo - 1e-12 && c.value() <= hi + 1e-12);
        }
    }
    let mut c = Confidence::new(0.0);
    for _ in 0..10 {
        c.update(1.0, 0.5);
    }
    assert!((c.value() - (1.0 - 0.5f64.powi(10))).abs() < 1e-12);
}

#[test]
fn decay_is_linear_and_score_double_counts_age() {
    let mut c = Confidence::new(0.75);
    for _ in 0..75 {
        c.decay();
    }
    assert_eq!(c.value(), 0.0);
    assert_eq!(c.age(), 75);
    // score() applies a second age factor: age 50 => half of value.
    let mut d = Confidence::with_decay(1.0, 0.0);
    for _ in 0..50 {
        d.decay();
    }
    assert_eq!(d.value(), 1.0);
    assert!((d.score() - 0.5).abs() < 1e-12);
}

#[test]
fn fusion_properties() {
    for i in 0..=20 {
        let a = i as f64 / 20.0;
        assert!((Confidence::fuse(a, a) - a).abs() < 1e-12);
        assert!((Confidence::fuse_bayesian(a, 0.5) - a).abs() < 1e-12);
        for j in 0..=20 {
            let b = j as f64 / 20.0;
            let f = Confidence::fuse(a, b);
            assert!(f >= a.min(b) - 1e-12 && f <= a.max(b) + 1e-12);
            assert!(f <= (a * b).sqrt() + 1e-12);
        }
    }
    assert!(Confidence::fuse(-0.1, 0.5).is_nan());
    assert!(Confidence::fuse_bayesian(0.0, 1.0).is_nan());
}
