//! Deterministic pseudo-random number generation for reproducible HNSW levels.

/// Maximum allowed HNSW layer index to prevent pathological memory allocation.
pub const MAX_LEVEL: usize = 32;

/// Deterministic SplitMix64 generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new generator initialized with `seed`.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the internal state and returns the next 64-bit value.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f64` strictly inside `(0.0, 1.0)` so `ln()` stays finite.
    #[inline]
    pub fn next_f64_open01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) * SCALE
    }

    /// Samples an HNSW node level using `floor(-ln(u) * ml)`, capped at `MAX_LEVEL`.
    pub fn sample_level(&mut self, ml: f64) -> usize {
        let u = self.next_f64_open01();
        let raw = (-u.ln() * ml).floor();
        if !raw.is_finite() || raw <= 0.0 {
            return 0;
        }
        (raw as usize).min(MAX_LEVEL)
    }
}
