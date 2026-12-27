//! Domain types and safety validation for vector embeddings and HNSW search.

use std::fmt;

/// Errors returned by index configuration, ingestion, query, or serialization operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Configured or inferred vector dimension must be greater than zero.
    ZeroDimension,
    /// Provided vector length does not match the index dimension.
    DimMismatch {
        /// Expected vector length.
        expected: usize,
        /// Actual vector length supplied by the caller.
        actual: usize,
    },
    /// Vector contains a `NaN` or infinite element.
    NonFiniteVector {
        /// Zero-based component index containing the non-finite value.
        index: usize,
    },
    /// Cosine metric received a zero-norm vector or a vector whose norm collapses to zero.
    ZeroNormVector,
    /// Embedding identifiers must be non-zero.
    InvalidId,
    /// Attempted to insert an embedding identifier that is already present.
    DuplicateId(EmbeddingId),
    /// HNSW configuration or runtime search parameter is out of range.
    InvalidConfig(&'static str),
    /// Input JSON or CLI request could not be parsed or validated.
    ParseError(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<"_">) -> fmt::Result {
        match self {
            Self::ZeroDimension => write!(f, "vector dimension must be greater than zero"),
            Self::DimMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::NonFiniteVector { index } => {
                write!(f, "vector contains non-finite value at index {index}")
            }
            Self::ZeroNormVector => write!(f, "zero-norm vector is invalid for cosine metric"),
            Self::InvalidId => write!(f, "embedding id must be non-zero"),
            Self::DuplicateId(id) => write!(f, "duplicate embedding id {}", id.get()),
            Self::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

/// Unique non-zero identifier for an indexed embedding vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EmbeddingId(u64);

impl EmbeddingId {
    /// Constructs a validated non-zero embedding identifier.
    pub fn new(raw: u64) -> Result<Self, Error> {
        if raw == 0 {
            return Err(Error::InvalidId);
        }
        Ok(Self(raw))
    }

    /// Returns the underlying non-zero `u64` value.
    #[inline]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for EmbeddingId {
    fn fmt(&self, f: &mut fmt::Formatter<"_">) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Distance metric used to rank embeddings.
///
/// Search scores are always oriented so lower values indicate closer neighbors:
/// - `Cosine`: `1.0 - cos_sim(x, y)` in `[0.0, 2.0]`
/// - `L2Squared`: sum of squared coordinate differences (`>= 0.0`)
/// - `DotProduct`: negated inner product `-dot(x, y)`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metric {
    /// Cosine distance computed over pre-normalized unit vectors.
    Cosine,
    /// Squared Euclidean distance.
    L2Squared,
    /// Negated dot product so smaller scores remain closer.
    DotProduct,
}

impl Metric {
    /// Parses a case-insensitive metric name (`cosine`, `l2_squared`/`l2`, `dot_product`/`dot`).
    pub fn parse_name(name: &str) -> Result<Self, Error> {
        match name.to_ascii_lowercase().as_str() {
            "cosine" => Ok(Self::Cosine),
            "l2" | "l2_squared" | "l2squared" => Ok(Self::L2Squared),
            "dot" | "dot_product" | "dotproduct" => Ok(Self::DotProduct),
            _ => Err(Error::ParseError(format!("unsupported metric: {name}"))),
        }
    }

    /// Returns the canonical lowercase metric identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::L2Squared => "l2_squared",
            Self::DotProduct => "dot_product",
        }
    }
}

/// Borrowed view over a validated fixed-dimension embedding vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VectorRef<'a>(&'a [f32]);

impl<'a> VectorRef<'a> {
    /// Validates dimension and finiteness without allocating.
    pub fn new(slice: &'a [f32], expected_dim: usize) -> Result<Self, Error> {
        validate_vector(slice, expected_dim)?;
        Ok(Self(slice))
    }

    /// Returns the underlying slice.
    #[inline]
    pub const fn as_slice(self) -> &'a [f32] {
        self.0
    }

    /// Returns the vector dimension.
    #[inline]
    pub const fn len(self) -> usize {
        self.0.len()
    }

    /// Returns `true` when the vector has zero length.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0.is_empty()
    }
}

/// Owned validated embedding vector.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorBuf(Vec<f32>);

impl VectorBuf {
    /// Validates and wraps an owned vector buffer.
    pub fn new(data: Vec<f32>, expected_dim: usize) -> Result<Self, Error> {
        validate_vector(&data, expected_dim)?;
        Ok(Self(data))
    }

    /// Validates and normalizes an embedding to unit L2 length for cosine distance.
    pub fn normalized(slice: &[f32], expected_dim: usize) -> Result<Self, Error> {
        Ok(Self(normalize_vector(slice, expected_dim)?))
    }

    /// Returns a borrowed slice view.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        &self.0
    }

    /// Consumes the wrapper and returns the inner buffer.
    #[inline]
    pub fn into_vec(self) -> Vec<f32> {
        self.0
    }
}

/// Validates dimension and ensures every component is finite.
pub fn validate_vector(vector: &[f32], expected_dim: usize) -> Result<(), Error> {
    if expected_dim == 0 {
        return Err(Error::ZeroDimension);
    }
    if vector.len() != expected_dim {
        return Err(Error::DimMismatch {
            expected: expected_dim,
            actual: vector.len(),
        });
    }
    for (index, &value) in vector.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::NonFiniteVector { index });
        }
    }
    Ok(())
}

/// Normalizes a validated vector into a unit-length `Vec<f32>` using `f64` accumulation.
pub fn normalize_vector(vector: &[f32], expected_dim: usize) -> Result<Vec<f32>, Error> {
    validate_vector(vector, expected_dim)?;
    let mut norm_sq = 0.0_f64;
    for &value in vector {
        let v = f64::from(value);
        norm_sq += v * v;
    }
    if norm_sq == 0.0 || !norm_sq.is_finite() {
        return Err(Error::ZeroNormVector);
    }
    let inv_norm = 1.0_f64 / norm_sq.sqrt();
    let mut out = Vec::with_capacity(vector.len());
    for &value in vector {
        let scaled = (f64::from(value) * inv_norm) as f32;
        if !scaled.is_finite() {
            return Err(Error::ZeroNormVector);
        }
        out.push(scaled);
    }
    Ok(out)
}

/// Configuration parameters governing HNSW graph construction and search recall.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HnswConfig {
    /// Maximum bidirectional neighbors per node on layers `>= 1` (`>= 2`).
    pub m: usize,
    /// Maximum bidirectional neighbors per node on base layer `0` (`2 * m`).
    pub m_max0: usize,
    /// Candidate beam width during index insertion (`>= m`).
    pub ef_construction: usize,
    /// Default candidate beam width during search (`>= 1`).
    pub ef_search: usize,
    /// Level generation multiplier `1.0 / ln(m)`.
    pub ml: f64,
    /// Deterministic seed for level sampling.
    pub seed: u64,
}

impl HnswConfig {
    /// Builds a validated configuration with `m_max0 = 2 * m` and `ml = 1 / ln(m)`.
    pub fn new(
        m: usize,
        ef_construction: usize,
        ef_search: usize,
        seed: u64,
    ) -> Result<Self, Error> {
        if m < 2 {
            return Err(Error::InvalidConfig("m must be at least 2"));
        }
        let m_max0 = m
            .checked_mul(2)
            .ok_or(Error::InvalidConfig("m_max0 overflowed usize"))?;
        if ef_construction < m {
            return Err(Error::InvalidConfig("ef_construction must be >= m"));
        }
        if ef_search == 0 {
            return Err(Error::InvalidConfig("ef_search must be at least 1"));
        }
        let ml = 1.0_f64 / (m as f64).ln();
        if !ml.is_finite() || ml <= 0.0 {
            return Err(Error::InvalidConfig("ml must be positive and finite"));
        }
        Ok(Self {
            m,
            m_max0,
            ef_construction,
            ef_search,
            ml,
            seed,
        })
    }

    /// Re-validates all fields of a configuration value.
    pub fn validate(&self) -> Result<(), Error> {
        if self.m < 2 {
            return Err(Error::InvalidConfig("m must be at least 2"));
        }
        if self.m_max0 < self.m {
            return Err(Error::InvalidConfig("m_max0 must be >= m"));
        }
        if self.ef_construction < self.m {
            return Err(Error::InvalidConfig("ef_construction must be >= m"));
        }
        if self.ef_search == 0 {
            return Err(Error::InvalidConfig("ef_search must be at least 1"));
        }
        if !self.ml.is_finite() || self.ml <= 0.0 {
            return Err(Error::InvalidConfig("ml must be positive and finite"));
        }
        Ok(())
    }

    /// Returns a copy with an updated runtime `ef_search` beam width.
    pub fn with_ef_search(&self, ef_search: usize) -> Result<Self, Error> {
        if ef_search == 0 {
            return Err(Error::InvalidConfig("ef_search must be at least 1"));
        }
        let mut next = *self;
        next.ef_search = ef_search;
        Ok(next)
    }
}

impl Default for HnswConfig {
    fn default() -> Self {
        let m = 16;
        Self {
            m,
            m_max0: m * 2,
            ef_construction: 100,
            ef_search: 64,
            ml: 1.0_f64 / (m as f64).ln(),
            seed: 42,
        }
    }
}

/// Ranked nearest-neighbor hit ordered by ascending distance score, then ascending ID.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchResult {
    /// Identifier of the matching embedding.
    pub id: EmbeddingId,
    /// Metric distance score (lower is closer).
    pub score: f32,
}

impl SearchResult {
    /// Total ordering comparator: `score` ascending (`total_cmp`), then `id` ascending.
    #[inline]
    pub fn cmp_deterministic(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| self.id.cmp(&other.id))
    }
}
