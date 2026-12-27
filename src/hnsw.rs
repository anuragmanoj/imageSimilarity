//! Hierarchical Navigable Small World (HNSW) graph index.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

use crate::rng::SplitMix64;
use crate::simd::distance_scalar;
use crate::types::{
    normalize_vector, validate_vector, EmbeddingId, Error, HnswConfig, Metric, SearchResult,
};

/// Ordered search candidate sorted by distance ascending, then node index ascending.
#[derive(Debug, Clone, Copy)]
struct OrderedCandidate {
    dist: f32,
    node: usize,
}

impl OrderedCandidate {
    #[inline]
    fn new(dist: f32, node: usize) -> Self {
        Self { dist, node }
    }
}

impl PartialEq for OrderedCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.dist.total_cmp(&other.dist) == Ordering::Equal && self.node == other.node
    }
}

impl Eq for OrderedCandidate {}

impl PartialOrd for OrderedCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.node.cmp(&other.node))
    }
}

/// Reusable epoch-stamped visited set avoiding full buffer clears per search.
struct Visited {
    marks: Vec<u32>,
    epoch: u32,
}

impl Visited {
    fn new(capacity: usize) -> Self {
        Self {
            marks: vec![0; capacity],
            epoch: 1,
        }
    }

    fn reset(&mut self, len: usize) {
        if self.marks.len() < len {
            self.marks.resize(len, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.marks.fill(0);
            self.epoch = 1;
        }
    }

    #[inline]
    fn mark(&mut self, node: usize) -> bool {
        if self.marks[node] == self.epoch {
            return false;
        }
        self.marks[node] = self.epoch;
        true
    }
}

/// Pure-Rust HNSW approximate nearest-neighbor index with deterministic seeded construction.
pub struct HnswIndex {
    dim: usize,
    metric: Metric,
    config: HnswConfig,
    rng: SplitMix64,
    vectors: Vec<f32>,
    ids: Vec<EmbeddingId>,
    id_to_idx: HashMap<EmbeddingId, usize>,
    neighbors: Vec<Vec<Vec<usize>>>,
    entry_point: Option<usize>,
    max_level: usize,
}

impl HnswIndex {
    /// Creates an empty HNSW index for vectors of fixed length `dim`.
    pub fn new(dim: usize, metric: Metric, config: HnswConfig) -> Result<Self, Error> {
        if dim == 0 {
            return Err(Error::ZeroDimension);
        }
        config.validate()?;
        Ok(Self {
            dim,
            metric,
            rng: SplitMix64::new(config.seed),
            config,
            vectors: Vec::new(),
            ids: Vec::new(),
            id_to_idx: HashMap::new(),
            neighbors: Vec::new(),
            entry_point: None,
            max_level: 0,
        })
    }

    /// Returns the fixed vector dimension enforced by this index.
    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Returns the distance metric configured for this index.
    #[inline]
    pub const fn metric(&self) -> Metric {
        self.metric
    }

    /// Returns the active HNSW configuration.
    #[inline]
    pub const fn config(&self) -> &HnswConfig {
        &self.config
    }

    /// Returns the number of indexed embeddings.
    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Returns `true` when the index contains no embeddings.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Returns the highest layer index currently present in the graph, or `0` when empty.
    #[inline]
    pub const fn max_level(&self) -> usize {
        self.max_level
    }

    /// Returns the entry point identifier, if the index is non-empty.
    #[inline]
    pub fn entry_id(&self) -> Option<EmbeddingId> {
        self.entry_point.map(|idx| self.ids[idx])
    }

    /// Checks whether `id` is already present in the index.
    #[inline]
    pub fn contains_id(&self, id: EmbeddingId) -> bool {
        self.id_to_idx.contains_key(&id)
    }

    #[inline]
    fn vector_at(&self, node: usize) -> &[f32] {
        let start = node * self.dim;
        &self.vectors[start..start + self.dim]
    }

    #[inline]
    fn distance_vec(&self, query: &[f32], node: usize) -> f32 {
        distance_scalar(self.metric, query, self.vector_at(node))
    }

    #[inline]
    fn distance_nodes(&self, a: usize, b: usize) -> f32 {
        distance_scalar(self.metric, self.vector_at(a), self.vector_at(b))
    }

    fn prepare_vector(&self, vector: &[f32]) -> Result<Option<Vec<f32>>, Error> {
        match self.metric {
            Metric::Cosine => Ok(Some(normalize_vector(vector, self.dim)?)),
            Metric::L2Squared | Metric::DotProduct => {
                validate_vector(vector, self.dim)?;
                Ok(None)
            }
        }
    }

    /// Greedy single-candidate descent (`ef = 1`) within one upper graph layer.
    fn greedy_search_layer(&self, query: &[f32], mut curr: usize, level: usize) -> usize {
        let mut curr_dist = self.distance_vec(query, curr);
        loop {
            let mut improved = false;
            for &nb in &self.neighbors[curr][level] {
                let d = self.distance_vec(query, nb);
                let ord = d.total_cmp(&curr_dist).then_with(|| nb.cmp(&curr));
                if ord == Ordering::Less {
                    curr = nb;
                    curr_dist = d;
                    improved = true;
                }
            }
            if !improved {
                return curr;
            }
        }
    }

    /// Beam search at `level`, returning up to `ef` candidates sorted closest-first.
    fn search_layer(
        &self,
        query: &[f32],
        entry: usize,
        ef: usize,
        level: usize,
        visited: &mut Visited,
    ) -> Vec<(f32, usize)> {
        let ef = ef.max(1);
        visited.reset(self.ids.len());
        visited.mark(entry);

        let entry_cand = OrderedCandidate::new(self.distance_vec(query, entry), entry);
        let mut candidates: BinaryHeap<Reverse<OrderedCandidate>> = BinaryHeap::new();
        let mut results: BinaryHeap<OrderedCandidate> = BinaryHeap::new();
        candidates.push(Reverse(entry_cand));
        results.push(entry_cand);

        while let Some(Reverse(curr)) = candidates.pop() {
            if let Some(&furthest) = results.peek() {
                if results.len() >= ef && curr > furthest {
                    break;
                }
            }
            for &nb in &self.neighbors[curr.node][level] {
                if !visited.mark(nb) {
                    continue;
                }
                let cand = OrderedCandidate::new(self.distance_vec(query, nb), nb);
                let should_push = match results.peek() {
                    Some(&furthest) => results.len() < ef || cand < furthest,
                    None => true,
                };
                if should_push {
                    candidates.push(Reverse(cand));
                    results.push(cand);
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut out: Vec<(f32, usize)> = results.into_iter().map(|c| (c.dist, c.node)).collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        out
    }
}
