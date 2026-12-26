# flux-confidence

The belief system of an agent: confidence that grows with evidence and fades with age.

```rust
use flux_confidence::Confidence;

let mut c = Confidence::new(0.5);
c.update(1.0, 0.5);
assert_eq!(c.value(), 0.75);
c.decay();

// two independent sources that each say 0.9
assert!(Confidence::fuse_bayesian(0.9, 0.9) > 0.98);
```


## Install

```bash
cargo add flux-confidence
```

## Version history

| Version | Released | Changes |
|---|---|---|
| 0.2.0 | see crates.io | See CHANGELOG.md |
| 0.1.0 | see crates.io | First release |

## License

MIT
