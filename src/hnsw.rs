//! Hierarchical Navigable Small World (HNSW) graph index.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

use crate::rng::SplitMix64;
use crate::simd::distance;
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
        let Some(slot) = self.marks.get_mut(node) else {
            return false;
        };
        if *slot == self.epoch {
            return false;
        }
        *slot = self.epoch;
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
    insert_visited: Visited,
    layer0_in_deg: Vec<usize>,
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
            insert_visited: Visited::new(0),
            layer0_in_deg: Vec::new(),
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
        distance(self.metric, query, self.vector_at(node))
    }

    #[inline]
    fn distance_nodes(&self, a: usize, b: usize) -> f32 {
        distance(self.metric, self.vector_at(a), self.vector_at(b))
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

impl HnswIndex {
    /// Algorithm 4 diversity-preserving neighbor selection with pruned-edge backfill.
    ///
    /// When `anchor` is supplied during reverse-edge pruning, equal-distance ties favor
    /// nodes closest in insertion order so runs of identical vectors stay connected.
    fn select_neighbors_heuristic(
        &self,
        candidates: &[(f32, usize)],
        max_conn: usize,
        anchor: Option<usize>,
    ) -> Vec<usize> {
        if max_conn == 0 || candidates.is_empty() {
            return Vec::new();
        }
        let mut sorted: Vec<(f32, usize)> = candidates.to_vec();
        sorted.sort_by(|a, b| {
            let ord = a.0.total_cmp(&b.0);
            if ord != Ordering::Equal {
                return ord;
            }
            if let Some(base) = anchor {
                a.1.abs_diff(base)
                    .cmp(&b.1.abs_diff(base))
                    .then_with(|| a.1.cmp(&b.1))
            } else {
                a.1.cmp(&b.1)
            }
        });
        sorted.dedup_by_key(|item| item.1);

        let mut selected: Vec<(f32, usize)> = Vec::with_capacity(max_conn.min(sorted.len()));
        let mut discarded: Vec<(f32, usize)> = Vec::new();

        for (dist_e, e) in sorted {
            if selected.len() >= max_conn {
                break;
            }
            let diverse = selected
                .iter()
                .all(|&(_, r)| dist_e < self.distance_nodes(e, r));
            if diverse {
                selected.push((dist_e, e));
            } else {
                discarded.push((dist_e, e));
            }
        }

        for item in discarded {
            if selected.len() >= max_conn {
                break;
            }
            selected.push(item);
        }

        selected.into_iter().map(|(_, node)| node).collect()
    }

    /// Inserts a validated embedding with a unique non-zero `EmbeddingId`.
    ///
    /// Returns an error without mutating graph state if validation fails or `id` already exists.
    pub fn insert(&mut self, id: EmbeddingId, vector: &[f32]) -> Result<(), Error> {
        if self.id_to_idx.contains_key(&id) {
            return Err(Error::DuplicateId(id));
        }
        let normalized = self.prepare_vector(vector)?;
        let stored_vec = normalized.as_deref().unwrap_or(vector);

        let level = self.rng.sample_level(self.config.ml);
        let new_node = self.ids.len();
        self.vectors.extend_from_slice(stored_vec);
        self.ids.push(id);
        self.id_to_idx.insert(id, new_node);
        self.neighbors.push(vec![Vec::new(); level + 1]);
        self.layer0_in_deg.push(0);

        let Some(ep) = self.entry_point else {
            self.entry_point = Some(new_node);
            self.max_level = level;
            return Ok(());
        };

        let mut curr_ep = ep;
        let query_vec = self.vector_at(new_node).to_vec();
        if self.max_level > level {
            for lc in (level + 1..=self.max_level).rev() {
                curr_ep = self.greedy_search_layer(&query_vec, curr_ep, lc);
            }
        }

        let mut visited = std::mem::replace(&mut self.insert_visited, Visited::new(0));
        let top_connect = level.min(self.max_level);
        for lc in (0..=top_connect).rev() {
            let candidates = self.search_layer(
                &query_vec,
                curr_ep,
                self.config.ef_construction,
                lc,
                &mut visited,
            );
            let m_max = if lc == 0 {
                self.config.m_max0
            } else {
                self.config.m
            };
            let chosen = self.select_neighbors_heuristic(&candidates, m_max, Some(new_node));
            if lc == 0 {
                for &dst in &chosen {
                    self.layer0_in_deg[dst] += 1;
                }
            }
            self.neighbors[new_node][lc] = chosen.clone();

            let mut retained_incoming = false;
            let mut first_chosen = None;
            for nb in chosen {
                if first_chosen.is_none() {
                    first_chosen = Some(nb);
                }
                let (added, needs_prune) = {
                    let nb_list = &mut self.neighbors[nb][lc];
                    let added = if !nb_list.contains(&new_node) {
                        nb_list.push(new_node);
                        true
                    } else {
                        false
                    };
                    (added, nb_list.len() > m_max)
                };
                if added && lc == 0 {
                    self.layer0_in_deg[new_node] += 1;
                }
                if needs_prune {
                    let snapshot = self.neighbors[nb][lc].clone();
                    let scored: Vec<(f32, usize)> = snapshot
                        .iter()
                        .map(|&other| (self.distance_nodes(nb, other), other))
                        .collect();
                    let mut pruned = self.select_neighbors_heuristic(&scored, m_max, Some(nb));
                    if lc == 0 {
                        // Preserve any edge that is a node's sole incoming layer-0 link.
                        for &other in &snapshot {
                            if !pruned.contains(&other) {
                                if self.layer0_in_deg[other] <= 1 {
                                    pruned.push(other);
                                } else {
                                    self.layer0_in_deg[other] -= 1;
                                }
                            }
                        }
                    }
                    if pruned.contains(&new_node) {
                        retained_incoming = true;
                    }
                    self.neighbors[nb][lc] = pruned;
                } else {
                    retained_incoming = true;
                }
            }
            if !retained_incoming {
                if let Some(nb) = first_chosen {
                    if !self.neighbors[nb][lc].contains(&new_node) {
                        self.neighbors[nb][lc].push(new_node);
                        if lc == 0 {
                            self.layer0_in_deg[new_node] += 1;
                        }
                    }
                }
            }

            if let Some(&(_, closest)) = candidates.first() {
                curr_ep = closest;
            }
        }
        self.insert_visited = visited;

        if level > self.max_level {
            self.max_level = level;
            self.entry_point = Some(new_node);
        }
        Ok(())
    }

    /// Searches for the `k` nearest embeddings using the configured `ef_search`.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>, Error> {
        self.search_with_ef(query, k, self.config.ef_search)
    }

    /// Searches for the `k` nearest embeddings with an explicit runtime `ef_search` beam width.
    pub fn search_with_ef(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
    ) -> Result<Vec<SearchResult>, Error> {
        if ef_search == 0 {
            return Err(Error::InvalidConfig("ef_search must be at least 1"));
        }
        let normalized = self.prepare_vector(query)?;
        let q = normalized.as_deref().unwrap_or(query);

        self.search_core(q, k, ef_search)
    }

    /// Computes exact brute-force nearest neighbors over all stored vectors.
    pub fn exact_search(&self, query: &[f32], k: usize) -> Result<Vec<SearchResult>, Error> {
        let normalized = self.prepare_vector(query)?;
        let q = normalized.as_deref().unwrap_or(query);
        if self.is_empty() || k == 0 {
            return Ok(Vec::new());
        }

        let mut all: Vec<SearchResult> = (0..self.ids.len())
            .map(|node| SearchResult {
                id: self.ids[node],
                score: self.distance_vec(q, node),
            })
            .collect();
        all.sort_by(SearchResult::cmp_deterministic);
        all.truncate(k.min(self.ids.len()));
        Ok(all)
    }
}

/// Runtime query policy overriding index defaults without rebuilding the graph.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchPolicy {
    /// Optional beam width override; falls back to `config.ef_search` when `None`.
    pub ef_search: Option<usize>,
}

impl HnswIndex {
    /// Updates the default runtime `ef_search` beam width without mutating graph topology.
    pub fn set_ef_search(&mut self, ef_search: usize) -> Result<(), Error> {
        self.config = self.config.with_ef_search(ef_search)?;
        Ok(())
    }

    /// Searches using a runtime `SearchPolicy`.
    pub fn search_with_policy(
        &self,
        query: &[f32],
        k: usize,
        policy: SearchPolicy,
    ) -> Result<Vec<SearchResult>, Error> {
        let ef = policy.ef_search.unwrap_or(self.config.ef_search);
        self.search_with_ef(query, k, ef)
    }

    /// Pre-normalized cosine fast path avoiding query buffer allocation.
    ///
    /// Rejects non-cosine indices, non-unit queries (`|norm_sq - 1.0| > 1e-3`), and invalid inputs.
    pub fn search_unit(
        &self,
        unit_query: &[f32],
        k: usize,
        ef_search: usize,
    ) -> Result<Vec<SearchResult>, Error> {
        if self.metric != Metric::Cosine {
            return Err(Error::InvalidConfig(
                "search_unit is only supported for cosine metric",
            ));
        }
        if ef_search == 0 {
            return Err(Error::InvalidConfig("ef_search must be at least 1"));
        }
        validate_vector(unit_query, self.dim)?;
        let norm_sq: f64 = unit_query
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        if norm_sq == 0.0 || !norm_sq.is_finite() {
            return Err(Error::ZeroNormVector);
        }
        if (norm_sq - 1.0).abs() > 1e-3 {
            return Err(Error::InvalidConfig("query vector must be unit normalized"));
        }
        self.search_core(unit_query, k, ef_search)
    }

    fn search_core(
        &self,
        q: &[f32],
        k: usize,
        ef_search: usize,
    ) -> Result<Vec<SearchResult>, Error> {
        let Some(ep) = self.entry_point else {
            return Ok(Vec::new());
        };
        if k == 0 {
            return Ok(Vec::new());
        }

        let mut curr_ep = ep;
        for lc in (1..=self.max_level).rev() {
            curr_ep = self.greedy_search_layer(q, curr_ep, lc);
        }

        let ef = ef_search.max(k);
        let mut visited = Visited::new(self.ids.len());
        let found = self.search_layer(q, curr_ep, ef, 0, &mut visited);

        let mut out: Vec<SearchResult> = found
            .into_iter()
            .map(|(score, node)| SearchResult {
                id: self.ids[node],
                score,
            })
            .collect();
        out.sort_by(SearchResult::cmp_deterministic);
        out.truncate(k.min(self.ids.len()));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::Visited;

    #[test]
    fn visited_mark_rejects_out_of_bounds_without_allocating() {
        let mut visited = Visited::new(4);
        assert!(visited.mark(0));
        assert!(!visited.mark(0));
        assert!(!visited.mark(4));
        assert!(!visited.mark(usize::MAX));
        assert_eq!(visited.marks.len(), 4);
    }
}
