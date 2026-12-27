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
        idx.insert(EmbeddingId::new(1).unwrap(), &[0.0, 0.0, 0.0])
            .unwrap();
        idx.insert(EmbeddingId::new(2).unwrap(), &[1.0, 0.0, 0.0])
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
