#![forbid(unsafe_code)]
//! Zero-dependency HNSW approximate nearest-neighbor search engine for image embeddings.

pub mod hnsw;
pub mod json_io;
pub mod rng;
pub mod simd;
pub mod types;

pub use hnsw::{HnswIndex, SearchPolicy};
pub use rng::{SplitMix64, MAX_LEVEL};
pub use types::{
    normalize_vector, validate_vector, EmbeddingId, Error, HnswConfig, Metric, SearchResult,
    VectorBuf, VectorRef,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering;

    #[test]
    fn embedding_id_rejects_zero() {
        assert_eq!(EmbeddingId::new(0), Err(Error::InvalidId));
        let id = EmbeddingId::new(42).unwrap();
        assert_eq!(id.get(), 42);
    }

    #[test]
    fn validate_vector_enforces_dim_and_finiteness() {
        assert_eq!(validate_vector(&[], 0), Err(Error::ZeroDimension));
        assert_eq!(
            validate_vector(&[1.0, 2.0], 3),
            Err(Error::DimMismatch {
                expected: 3,
                actual: 2
            })
        );
        assert_eq!(
            validate_vector(&[1.0, f32::NAN, 0.0], 3),
            Err(Error::NonFiniteVector { index: 1 })
        );
        assert_eq!(
            validate_vector(&[f32::INFINITY, 0.0], 2),
            Err(Error::NonFiniteVector { index: 0 })
        );
        assert_eq!(
            validate_vector(&[0.0, f32::NEG_INFINITY], 2),
            Err(Error::NonFiniteVector { index: 1 })
        );
        assert!(VectorRef::new(&[0.5, -0.5], 2).is_ok());
        assert!(VectorBuf::new(vec![0.5, -0.5], 2).is_ok());
    }

    #[test]
    fn normalize_vector_guards_zero_and_normalizes_unit() {
        assert_eq!(
            normalize_vector(&[0.0, 0.0, 0.0], 3),
            Err(Error::ZeroNormVector)
        );
        let large = normalize_vector(&[1e30, 1e30], 2).unwrap();
        let norm_sq: f64 = large.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        assert!((norm_sq - 1.0).abs() < 1e-6, "norm_sq={norm_sq}");

        let unit = VectorBuf::normalized(&[3.0, 4.0], 2).unwrap();
        assert!((unit.as_slice()[0] - 0.6).abs() < 1e-6);
        assert!((unit.as_slice()[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn hnsw_config_validates_bounds() {
        assert!(HnswConfig::new(1, 10, 10, 0).is_err());
        assert!(HnswConfig::new(8, 7, 10, 0).is_err());
        assert!(HnswConfig::new(8, 16, 0, 0).is_err());
        let cfg = HnswConfig::new(16, 100, 64, 7).unwrap();
        assert_eq!(cfg.m_max0, 32);
        assert!((cfg.ml - 1.0 / 16.0_f64.ln()).abs() < 1e-12);
        assert!(cfg.with_ef_search(0).is_err());
        assert_eq!(cfg.with_ef_search(128).unwrap().ef_search, 128);
        assert!(HnswConfig::default().validate().is_ok());
    }

    #[test]
    fn search_result_tie_breaks_by_id() {
        let a = SearchResult {
            id: EmbeddingId::new(2).unwrap(),
            score: 0.25,
        };
        let b = SearchResult {
            id: EmbeddingId::new(5).unwrap(),
            score: 0.25,
        };
        let c = SearchResult {
            id: EmbeddingId::new(9).unwrap(),
            score: 0.1,
        };
        assert_eq!(a.cmp_deterministic(&b), Ordering::Less);
        assert_eq!(c.cmp_deterministic(&a), Ordering::Less);
    }

    #[test]
    fn metric_parse_round_trip() {
        assert_eq!(Metric::parse_name("cosine"), Ok(Metric::Cosine));
        assert_eq!(Metric::parse_name("L2_SQUARED"), Ok(Metric::L2Squared));
        assert_eq!(Metric::parse_name("dot"), Ok(Metric::DotProduct));
        assert!(Metric::parse_name("manhattan").is_err());
        assert_eq!(Metric::Cosine.as_str(), "cosine");
    }

    #[test]
    fn splitmix64_is_deterministic_and_bounded() {
        let mut r1 = SplitMix64::new(12345);
        let mut r2 = SplitMix64::new(12345);
        let ml = 1.0_f64 / 16.0_f64.ln();
        for _ in 0..1000 {
            let u1 = r1.next_f64_open01();
            let u2 = r2.next_f64_open01();
            assert_eq!(u1, u2);
            assert!(u1 > 0.0 && u1 < 1.0);
        }
        let mut max_seen = 0usize;
        for _ in 0..5000 {
            let lvl = r1.sample_level(ml);
            assert!(lvl <= MAX_LEVEL);
            max_seen = max_seen.max(lvl);
        }
        assert!(max_seen >= 1, "expected multi-level sampling");
    }

    #[test]
    fn splitmix64_open01_endpoints_and_overflow_clamp() {
        let lo = SplitMix64::raw_to_open01(0);
        let hi = SplitMix64::raw_to_open01(u64::MAX);
        assert!(lo > 0.0 && lo < 1.0, "lo={lo}");
        assert!(hi > 0.0 && hi < 1.0, "hi={hi}");
        assert_eq!(SplitMix64::level_from_unit(0.2, f64::MAX), MAX_LEVEL);
        assert_eq!(SplitMix64::level_from_unit(0.5, f64::NAN), 0);
    }

    fn make_unit_vec(rng: &mut SplitMix64, dim: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(dim);
        for _ in 0..dim {
            v.push((rng.next_f64_open01() as f32) * 2.0 - 1.0);
        }
        normalize_vector(&v, dim).unwrap()
    }

    #[test]
    fn scalar_distance_kernels_match_definitions() {
        let a = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
        let b = [2.0_f32, -1.0, 0.5, 4.0, 1.0];
        let dot = simd::dot_product_scalar(&a, &b);
        assert!((dot - 22.5).abs() < 1e-5, "dot={dot}");
        let l2 = simd::l2_squared_scalar(&a, &b);
        assert!((l2 - 32.25).abs() < 1e-5, "l2={l2}");
        let cos = simd::cosine_distance_scalar(&a, &a);
        assert!(cos.abs() < 1e-6, "cos={cos}");
        assert!(simd::cosine_distance_scalar(&[0.0, 0.0], &[1.0, 0.0]).is_nan());
    }

    #[test]
    fn hnsw_rejects_invalid_and_duplicate_inputs_without_mutating() {
        let cfg = HnswConfig::new(8, 32, 32, 11).unwrap();
        let mut idx = HnswIndex::new(3, Metric::Cosine, cfg).unwrap();
        let id1 = EmbeddingId::new(1).unwrap();
        let id2 = EmbeddingId::new(2).unwrap();
        assert_eq!(
            idx.insert(id1, &[1.0, 2.0]),
            Err(Error::DimMismatch {
                expected: 3,
                actual: 2
            })
        );
        assert_eq!(
            idx.insert(id1, &[0.0, 0.0, 0.0]),
            Err(Error::ZeroNormVector)
        );
        assert_eq!(
            idx.insert(id1, &[1.0, f32::NAN, 0.0]),
            Err(Error::NonFiniteVector { index: 1 })
        );
        assert!(idx.is_empty());

        idx.insert(id1, &[1.0, 0.0, 0.0]).unwrap();
        assert_eq!(
            idx.insert(id1, &[0.0, 1.0, 0.0]),
            Err(Error::DuplicateId(id1))
        );
        assert_eq!(idx.len(), 1);
        idx.insert(id2, &[0.0, 1.0, 0.0]).unwrap();
        assert_eq!(idx.len(), 2);
    }

    #[test]
    fn hnsw_recall_sanity_cosine_and_l2() {
        for metric in [Metric::Cosine, Metric::L2Squared] {
            let dim = 32;
            let cfg = HnswConfig::new(16, 100, 64, 7).unwrap();
            let mut idx = HnswIndex::new(dim, metric, cfg).unwrap();
            let mut rng = SplitMix64::new(99);
            for raw_id in 1..=300_u64 {
                let v = make_unit_vec(&mut rng, dim);
                idx.insert(EmbeddingId::new(raw_id).unwrap(), &v).unwrap();
            }

            let mut hits = 0usize;
            let queries = 25usize;
            let k = 10usize;
            for _ in 0..queries {
                let q = make_unit_vec(&mut rng, dim);
                let approx = idx.search(&q, k).unwrap();
                let exact = idx.exact_search(&q, k).unwrap();
                let truth: std::collections::HashSet<EmbeddingId> =
                    exact.iter().map(|r| r.id).collect();
                hits += approx.iter().filter(|r| truth.contains(&r.id)).count();
            }
            let recall = hits as f64 / (queries * k) as f64;
            assert!(
                recall >= 0.90,
                "expected recall >= 0.90 for {:?}, got {recall}",
                metric
            );
        }
    }

    #[test]
    fn hnsw_keeps_identical_vectors_reachable_beyond_m_max0() {
        let cfg = HnswConfig::new(4, 12, 16, 13).unwrap();
        let total = cfg.ef_construction * 3 + 4;
        let mut idx = HnswIndex::new(4, Metric::L2Squared, cfg).unwrap();
        let v = [1.0_f32, -2.0, 0.5, 3.0];
        for count in 1..=total {
            idx.insert(EmbeddingId::new(count as u64).unwrap(), &v)
                .unwrap();
            let hits = idx.search_with_ef(&v, count, count).unwrap();
            let got: Vec<u64> = hits.iter().map(|r| r.id.get()).collect();
            let expected: Vec<u64> = (1..=(count as u64)).collect();
            assert_eq!(got, expected, "reachability lost at count={count}");
        }
    }

    #[test]
    fn unrolled8_kernels_match_scalar_across_lengths() {
        let mut rng = SplitMix64::new(2026);
        for dim in [1usize, 3, 4, 7, 8, 9, 15, 16, 33, 127, 512] {
            let a = make_unit_vec(&mut rng, dim);
            let b = make_unit_vec(&mut rng, dim);
            let d_dot =
                (simd::dot_product_scalar(&a, &b) - simd::dot_product_unrolled8(&a, &b)).abs();
            let d_l2 = (simd::l2_squared_scalar(&a, &b) - simd::l2_squared_unrolled8(&a, &b)).abs();
            let d_cos = (simd::cosine_distance_unit_scalar(&a, &b)
                - simd::cosine_distance_unit_unrolled8(&a, &b))
            .abs();
            assert!(d_dot < 1e-5, "dim={dim} d_dot={d_dot}");
            assert!(d_l2 < 1e-5, "dim={dim} d_l2={d_l2}");
            assert!(d_cos < 1e-5, "dim={dim} d_cos={d_cos}");
        }
        assert!(!simd::active_kernel_name().is_empty());
    }

    #[test]
    fn runtime_ef_search_policy_and_search_unit_guards() {
        let cfg = HnswConfig::new(8, 32, 8, 5).unwrap();
        let mut idx = HnswIndex::new(8, Metric::Cosine, cfg).unwrap();
        assert!(idx.set_ef_search(0).is_err());
        idx.set_ef_search(24).unwrap();
        assert_eq!(idx.config().ef_search, 24);

        let mut rng = SplitMix64::new(77);
        for id in 1..=30_u64 {
            let v = make_unit_vec(&mut rng, 8);
            idx.insert(EmbeddingId::new(id).unwrap(), &v).unwrap();
        }
        let q = make_unit_vec(&mut rng, 8);
        let p_res = idx
            .search_with_policy(
                &q,
                5,
                SearchPolicy {
                    ef_search: Some(30),
                },
            )
            .unwrap();
        let u_res = idx.search_unit(&q, 5, 30).unwrap();
        let p_ids: Vec<EmbeddingId> = p_res.iter().map(|r| r.id).collect();
        let u_ids: Vec<EmbeddingId> = u_res.iter().map(|r| r.id).collect();
        assert_eq!(p_ids, u_ids);
        for (pr, ur) in p_res.iter().zip(u_res.iter()) {
            assert!(
                (pr.score - ur.score).abs() < 1e-5,
                "score mismatch: {} vs {}",
                pr.score,
                ur.score
            );
        }
        assert!(idx.search_unit(&[2.0; 8], 5, 16).is_err());
        assert_eq!(
            idx.search_unit(&[0.0; 8], 5, 16),
            Err(Error::ZeroNormVector)
        );
    }

    #[test]
    fn search_unit_rejects_non_cosine_index() {
        let idx = HnswIndex::new(4, Metric::L2Squared, HnswConfig::default()).unwrap();
        assert!(idx.search_unit(&[1.0, 0.0, 0.0, 0.0], 1, 8).is_err());
    }
}
