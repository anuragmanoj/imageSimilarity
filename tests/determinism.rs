//! Determinism, edge-case, and kernel-parity integration tests.

use image_similarity::simd::{
    cosine_distance_unit_scalar, cosine_distance_unit_unrolled8, dot_product_scalar,
    dot_product_unrolled8, l2_squared_scalar, l2_squared_unrolled8,
};
use image_similarity::{
    normalize_vector, EmbeddingId, Error, HnswConfig, HnswIndex, Metric, SplitMix64,
};

fn unit_vector(rng: &mut SplitMix64, dim: usize) -> Vec<f32> {
    let raw: Vec<f32> = (0..dim)
        .map(|_| (rng.next_f64_open01() as f32) * 2.0 - 1.0)
        .collect();
    normalize_vector(&raw, dim).unwrap()
}

#[test]
fn empty_index_and_k_bounds_behave_safely() {
    let cfg = HnswConfig::new(8, 32, 32, 10).unwrap();
    let mut idx = HnswIndex::new(4, Metric::Cosine, cfg).unwrap();

    assert!(idx.search(&[1.0, 0.0, 0.0, 0.0], 5).unwrap().is_empty());
    assert!(idx
        .exact_search(&[1.0, 0.0, 0.0, 0.0], 5)
        .unwrap()
        .is_empty());
    assert_eq!(
        idx.search(&[1.0, 0.0], 5),
        Err(Error::DimMismatch {
            expected: 4,
            actual: 2
        })
    );
    assert_eq!(
        idx.search(&[0.0, 0.0, 0.0, 0.0], 5),
        Err(Error::ZeroNormVector)
    );

    idx.insert(EmbeddingId::new(10).unwrap(), &[1.0, 0.0, 0.0, 0.0])
        .unwrap();
    idx.insert(EmbeddingId::new(20).unwrap(), &[0.0, 1.0, 0.0, 0.0])
        .unwrap();

    assert!(idx.search(&[1.0, 0.0, 0.0, 0.0], 0).unwrap().is_empty());
    let hits = idx.search(&[1.0, 0.0, 0.0, 0.0], 10).unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].id.get(), 10);
    assert_eq!(hits[1].id.get(), 20);
}

#[test]
fn zero_vectors_allowed_for_l2_and_dot_but_rejected_for_cosine() {
    let cfg = HnswConfig::new(4, 16, 16, 21).unwrap();
    let mut cos_idx = HnswIndex::new(3, Metric::Cosine, cfg).unwrap();
    assert_eq!(
        cos_idx.insert(EmbeddingId::new(1).unwrap(), &[0.0, 0.0, 0.0]),
        Err(Error::ZeroNormVector)
    );

    for metric in [Metric::L2Squared, Metric::DotProduct] {
        let mut idx = HnswIndex::new(3, metric, cfg).unwrap();
        idx.insert(EmbeddingId::new(2).unwrap(), &[1.0, 0.0, 0.0])
            .unwrap();
        idx.insert(EmbeddingId::new(1).unwrap(), &[0.0, 0.0, 0.0])
            .unwrap();
        let res = idx.search(&[0.0, 0.0, 0.0], 2).unwrap();
        assert_eq!(res.len(), 2);
        if metric == Metric::L2Squared {
            assert_eq!(res[0].id.get(), 1);
            assert_eq!(res[0].score, 0.0);
        } else {
            // Tie at -dot == 0.0 breaks by ascending ID.
            assert_eq!(res[0].id.get(), 1);
            assert_eq!(res[1].id.get(), 2);
        }
    }
}

#[test]
fn duplicate_id_and_invalid_insert_leave_graph_unchanged() {
    let cfg = HnswConfig::new(8, 32, 32, 3).unwrap();
    let mut idx = HnswIndex::new(4, Metric::L2Squared, cfg).unwrap();
    let id1 = EmbeddingId::new(1).unwrap();
    let id2 = EmbeddingId::new(2).unwrap();
    idx.insert(id1, &[1.0, 0.0, 0.0, 0.0]).unwrap();
    idx.insert(id2, &[0.0, 1.0, 0.0, 0.0]).unwrap();

    let before = idx.search(&[1.0, 0.0, 0.0, 0.0], 2).unwrap();
    assert_eq!(
        idx.insert(id1, &[0.0, 0.0, 1.0, 0.0]),
        Err(Error::DuplicateId(id1))
    );
    assert_eq!(
        idx.insert(
            EmbeddingId::new(3).unwrap(),
            &[1.0, f32::INFINITY, 0.0, 0.0]
        ),
        Err(Error::NonFiniteVector { index: 1 })
    );
    let after = idx.search(&[1.0, 0.0, 0.0, 0.0], 2).unwrap();
    assert_eq!(idx.len(), 2);
    assert_eq!(before, after);
}

#[test]
fn kernel_parity_holds_across_dimensions_1_to_1536() {
    let mut rng = SplitMix64::new(314159);
    let dims = [
        1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 128, 255, 384, 512, 768, 1024,
        1535, 1536,
    ];
    for dim in dims {
        let a = unit_vector(&mut rng, dim);
        let b = unit_vector(&mut rng, dim);
        let dot_err = (dot_product_scalar(&a, &b) - dot_product_unrolled8(&a, &b)).abs();
        let l2_err = (l2_squared_scalar(&a, &b) - l2_squared_unrolled8(&a, &b)).abs();
        let cos_err =
            (cosine_distance_unit_scalar(&a, &b) - cosine_distance_unit_unrolled8(&a, &b)).abs();
        assert!(dot_err < 1e-5, "dim={dim} dot_err={dot_err}");
        assert!(l2_err < 1e-5, "dim={dim} l2_err={l2_err}");
        assert!(cos_err < 1e-5, "dim={dim} cos_err={cos_err}");
    }
}

#[test]
fn identical_seed_produces_identical_results_across_metrics() {
    for metric in [Metric::Cosine, Metric::L2Squared, Metric::DotProduct] {
        let dim = 64;
        let cfg = HnswConfig::new(12, 64, 48, 2026).unwrap();
        let mut idx_a = HnswIndex::new(dim, metric, cfg).unwrap();
        let mut idx_b = HnswIndex::new(dim, metric, cfg).unwrap();

        let mut data_rng = SplitMix64::new(999);
        for raw_id in 1..=120_u64 {
            let v = unit_vector(&mut data_rng, dim);
            let id = EmbeddingId::new(raw_id).unwrap();
            idx_a.insert(id, &v).unwrap();
            idx_b.insert(id, &v).unwrap();
        }
        assert_eq!(idx_a.max_level(), idx_b.max_level());
        assert_eq!(idx_a.entry_id(), idx_b.entry_id());

        for _ in 0..15 {
            let q = unit_vector(&mut data_rng, dim);
            assert_eq!(idx_a.search(&q, 10).unwrap(), idx_b.search(&q, 10).unwrap());
        }
    }
}

#[test]
fn dot_product_ranks_higher_inner_product_first() {
    let cfg = HnswConfig::new(4, 16, 16, 7).unwrap();
    let mut idx = HnswIndex::new(3, Metric::DotProduct, cfg).unwrap();
    idx.insert(EmbeddingId::new(1).unwrap(), &[1.0, 0.0, 0.0])
        .unwrap();
    idx.insert(EmbeddingId::new(2).unwrap(), &[3.0, 0.0, 0.0])
        .unwrap();
    idx.insert(EmbeddingId::new(3).unwrap(), &[-2.0, 0.0, 0.0])
        .unwrap();

    let hits = idx.search(&[2.0, 0.0, 0.0], 3).unwrap();
    let ids: Vec<u64> = hits.iter().map(|r| r.id.get()).collect();
    assert_eq!(ids, vec![2, 1, 3]);
    assert!((hits[0].score - (-6.0)).abs() < 1e-5);
}

#[test]
fn high_dimension_1536_index_and_query_succeed() {
    let dim = 1536;
    let cfg = HnswConfig::new(8, 32, 32, 123).unwrap();
    let mut idx = HnswIndex::new(dim, Metric::Cosine, cfg).unwrap();
    let mut rng = SplitMix64::new(456);
    for id in 1..=25_u64 {
        let v = unit_vector(&mut rng, dim);
        idx.insert(EmbeddingId::new(id).unwrap(), &v).unwrap();
    }
    let q = unit_vector(&mut rng, dim);
    let approx = idx.search(&q, 5).unwrap();
    let exact = idx.exact_search(&q, 5).unwrap();
    assert_eq!(approx.len(), 5);
    assert_eq!(approx[0].id, exact[0].id);
}
