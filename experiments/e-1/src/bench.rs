//! Minimal, dependency-free measurement harness.
//!
//! Every scenario calibrates its operation count to a time target, then runs
/// a fixed number of timed rounds at that count; results are reported as the
/// median and best per-op nanoseconds. All values are pure wall-clock
/// measurements of computation — they never feed back into encoded bytes.
use std::hint::black_box;
use std::time::{Duration, Instant};

/// One benchmark scenario result.
#[derive(Clone, Copy, Debug)]
pub struct Measurement {
    /// Timed rounds.
    pub rounds: u32,
    /// Operations per timed round (calibrated).
    pub ops_per_round: u64,
    /// Median nanoseconds per operation.
    pub ns_per_op_median: f64,
    /// Best (fastest) round, nanoseconds per operation.
    pub ns_per_op_min: f64,
}

impl Measurement {
    pub fn ops_per_sec(&self) -> f64 {
        1e9 / self.ns_per_op_median
    }
}

/// Calibrate `f` until one round takes at least `target`, then time it
/// `rounds` times. `f` must perform exactly one operation per call and keep
/// its result alive (via `black_box`) so it cannot be optimized away.
pub fn measure(
    min_ops: u64,
    target: Duration,
    rounds: u32,
    f: &mut dyn FnMut() -> u64,
) -> Measurement {
    assert!(rounds >= 1, "need at least one timed round");
    // Calibration: grow the op count geometrically.
    let mut ops = min_ops.max(1);
    loop {
        let start = Instant::now();
        let mut acc = 0u64;
        for _ in 0..ops {
            acc ^= f();
        }
        black_box(acc);
        let elapsed = start.elapsed();
        if elapsed >= target || ops >= (1 << 42) {
            break;
        }
        let scale = (target.as_secs_f64() / elapsed.as_secs_f64().max(1e-9)).clamp(2.0, 16.0);
        let next = (ops as f64 * scale) as u64;
        ops = next.max(ops + 1);
    }

    let mut per_op: Vec<f64> = Vec::with_capacity(rounds as usize);
    for _ in 0..rounds {
        let start = Instant::now();
        let mut acc = 0u64;
        for _ in 0..ops {
            acc ^= f();
        }
        black_box(acc);
        per_op.push(start.elapsed().as_nanos() as f64 / ops as f64);
    }
    per_op.sort_by(|a, b| a.partial_cmp(b).expect("finite durations"));
    let median = per_op[per_op.len() / 2];
    let min = per_op[0];
    Measurement {
        rounds,
        ops_per_round: ops,
        ns_per_op_median: median,
        ns_per_op_min: min,
    }
}

/// Deterministic xorshift64* for shuffling benchmark query order — stable
/// across runs, never used for encoded data.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }

    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn measures_a_trivial_operation() {
        let mut i = 0u64;
        let mut f = || {
            i = i.wrapping_add(1);
            i
        };
        let m = measure(100, Duration::from_millis(2), 3, &mut f);
        assert_eq!(m.rounds, 3);
        assert!(m.ops_per_round >= 100);
        assert!(m.ns_per_op_median > 0.0);
        assert!(m.ns_per_op_min <= m.ns_per_op_median);
    }

    #[test]
    fn rng_is_deterministic_and_nonzero() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..16 {
            assert_eq!(a.next(), b.next());
        }
        let mut r = Rng::new(1);
        assert!(r.next() != 0);
    }
}
