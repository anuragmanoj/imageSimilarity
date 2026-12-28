//! Safe scalar distance kernels for image embeddings.

use crate::types::Metric;

/// Computes the dot product of two equal-length slices with 4-lane unrolling.
///
/// If lengths differ, only the shared prefix is accumulated.
#[inline]
pub fn dot_product_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ax, bx) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ax[0] * bx[0];
        s1 += ax[1] * bx[1];
        s2 += ax[2] * bx[2];
        s3 += ax[3] * bx[3];
    }

    let mut tail = 0.0_f32;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        tail += x * y;
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

/// Computes squared Euclidean distance `sum((a_i - b_i)^2)` with 4-lane unrolling.
///
/// If lengths differ, only the shared prefix is accumulated.
#[inline]
pub fn l2_squared_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;

    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ax, bx) in a_chunks.iter().zip(b_chunks.iter()) {
        let d0 = ax[0] - bx[0];
        let d1 = ax[1] - bx[1];
        let d2 = ax[2] - bx[2];
        let d3 = ax[3] - bx[3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }

    let mut tail = 0.0_f32;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        let d = x - y;
        tail += d * d;
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

/// Computes cosine distance for pre-normalized unit vectors: `1.0 - dot(a, b)` clamped to `[0, 2]`.
#[inline]
pub fn cosine_distance_unit_scalar(a: &[f32], b: &[f32]) -> f32 {
    let sim = dot_product_scalar(a, b).clamp(-1.0, 1.0);
    1.0 - sim
}

/// Computes cosine distance directly for unnormalized vectors using `f64` norm accumulation.
pub fn cosine_distance_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a[..n].iter().zip(b[..n].iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 || !denom.is_finite() {
        return f32::NAN;
    }
    let sim = (dot / denom).clamp(-1.0, 1.0);
    (1.0 - sim) as f32
}

/// Evaluates the scalar distance metric assuming cosine inputs are already unit-normalized.
#[inline]
pub fn distance_scalar(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        Metric::Cosine => cosine_distance_unit_scalar(a, b),
        Metric::L2Squared => l2_squared_scalar(a, b),
        Metric::DotProduct => -dot_product_scalar(a, b),
    }
}

/// Computes the dot product of two equal-length slices with 8-lane unrolling.
///
/// Uses eight independent accumulators so release builds autovectorize cleanly
/// onto wide SIMD pipelines without `unsafe` intrinsics.
#[inline]
pub fn dot_product_unrolled8(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut s4 = 0.0_f32;
    let mut s5 = 0.0_f32;
    let mut s6 = 0.0_f32;
    let mut s7 = 0.0_f32;

    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (ax, bx) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ax[0] * bx[0];
        s1 += ax[1] * bx[1];
        s2 += ax[2] * bx[2];
        s3 += ax[3] * bx[3];
        s4 += ax[4] * bx[4];
        s5 += ax[5] * bx[5];
        s6 += ax[6] * bx[6];
        s7 += ax[7] * bx[7];
    }

    let mut tail = 0.0_f32;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        tail += x * y;
    }
    (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) + tail
}

/// Computes squared Euclidean distance with 8-lane unrolling.
#[inline]
pub fn l2_squared_unrolled8(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let a = &a[..n];
    let b = &b[..n];
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut s4 = 0.0_f32;
    let mut s5 = 0.0_f32;
    let mut s6 = 0.0_f32;
    let mut s7 = 0.0_f32;

    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();
    for (ax, bx) in a_chunks.iter().zip(b_chunks.iter()) {
        let d0 = ax[0] - bx[0];
        let d1 = ax[1] - bx[1];
        let d2 = ax[2] - bx[2];
        let d3 = ax[3] - bx[3];
        let d4 = ax[4] - bx[4];
        let d5 = ax[5] - bx[5];
        let d6 = ax[6] - bx[6];
        let d7 = ax[7] - bx[7];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        s4 += d4 * d4;
        s5 += d5 * d5;
        s6 += d6 * d6;
        s7 += d7 * d7;
    }

    let mut tail = 0.0_f32;
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        let d = x - y;
        tail += d * d;
    }
    (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) + tail
}

/// Computes cosine distance for unit vectors using the 8-lane dot-product kernel.
#[inline]
pub fn cosine_distance_unit_unrolled8(a: &[f32], b: &[f32]) -> f32 {
    let sim = dot_product_unrolled8(a, b).clamp(-1.0, 1.0);
    1.0 - sim
}

/// Returns the identifier of the active compile-time distance kernel family.
#[inline]
pub const fn active_kernel_name() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        "aarch64-unrolled8"
    }
    #[cfg(target_arch = "x86_64")]
    {
        "x86_64-unrolled8"
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "scalar-unrolled4"
    }
}

/// Dispatched dot-product kernel selecting safe 8-lane unrolling on 64-bit targets.
#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        dot_product_unrolled8(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_product_scalar(a, b)
    }
}

/// Dispatched squared Euclidean distance kernel.
#[inline]
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        l2_squared_unrolled8(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        l2_squared_scalar(a, b)
    }
}

/// Dispatched cosine distance kernel for pre-normalized unit vectors.
#[inline]
pub fn cosine_distance_unit(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        cosine_distance_unit_unrolled8(a, b)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        cosine_distance_unit_scalar(a, b)
    }
}

/// Dispatched metric evaluation assuming cosine vectors are pre-normalized.
#[inline]
pub fn distance(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        Metric::Cosine => cosine_distance_unit(a, b),
        Metric::L2Squared => l2_squared(a, b),
        Metric::DotProduct => -dot_product(a, b),
    }
}
