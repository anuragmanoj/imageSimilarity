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

    /// Converts a raw 64-bit integer into a uniform `f64` strictly inside `(0.0, 1.0)`.
    ///
    /// Uses 52 bits plus a half-step offset so both endpoints stay exact in IEEE-754 `f64`.
    #[inline]
    pub fn raw_to_open01(raw: u64) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 52) as f64);
        let bits = raw >> 12;
        (bits as f64 + 0.5) * SCALE
    }

    /// Returns a uniform `f64` strictly inside `(0.0, 1.0)` so `ln()` stays finite.
    #[inline]
    pub fn next_f64_open01(&mut self) -> f64 {
        Self::raw_to_open01(self.next_u64())
    }

    /// Samples an HNSW node level using `floor(-ln(u) * ml)`, capped at `MAX_LEVEL`.
    pub fn sample_level(&mut self, ml: f64) -> usize {
        Self::level_from_unit(self.next_f64_open01(), ml)
    }

    /// Converts a unit sample `u` in `(0.0, 1.0)` and multiplier `ml` into a bounded level.
    #[inline]
    pub fn level_from_unit(u: f64, ml: f64) -> usize {
        if !(0.0..1.0).contains(&u) || ml.is_nan() || ml <= 0.0 {
            return 0;
        }
        if u == 0.0 || ml.is_infinite() {
            return MAX_LEVEL;
        }
        let raw = (-u.ln() * ml).floor();
        if raw.is_nan() || raw <= 0.0 {
            return 0;
        }
        if raw.is_infinite() || raw >= MAX_LEVEL as f64 {
            return MAX_LEVEL;
        }
        raw as usize
    }
}
