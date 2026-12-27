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

    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (ax, bx) in ac.by_ref().zip(bc.by_ref()) {
        s0 += ax[0] * bx[0];
        s1 += ax[1] * bx[1];
        s2 += ax[2] * bx[2];
        s3 += ax[3] * bx[3];
    }

    let mut tail = 0.0_f32;
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder().iter()) {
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

    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (ax, bx) in ac.by_ref().zip(bc.by_ref()) {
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
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder().iter()) {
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
