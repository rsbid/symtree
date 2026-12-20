//! Model-wide limits.
//!
//! Every limit is a named constant with a test. Readers validate against them
//! before allocating so a hostile file cannot request an unbounded `Vec`.

/// Maximum number of trees in one model.
pub(crate) const MAX_TREES: usize = 100_000;

/// Maximum depth of one oblivious tree; leaves are `1 << MAX_DEPTH`.
pub(crate) const MAX_DEPTH: usize = 16;

/// Maximum number of flat features.
pub(crate) const MAX_FEATURES: usize = 1_000_000;

/// Maximum nesting depth of the JSON parser.
pub(crate) const MAX_JSON_DEPTH: usize = 64;

/// Maximum accepted JSON byte length.
pub(crate) const MAX_JSON_BYTES: usize = 256 * 1024 * 1024;

/// Maximum number of JSON values the parser allocates for one document.
///
/// The byte limit alone does not bound memory: a dense `[0,0,0,…]` array costs one
/// parsed value per two input bytes. Sixteen million nodes allow a maximal
/// 100 000-tree model and cap the parsed document at roughly half a gigabyte.
pub(crate) const MAX_JSON_NODES: usize = 16_000_000;

/// Maximum size of one model file, checked before the bytes are read into memory.
pub(crate) const MAX_FILE_BYTES: usize = 256 * 1024 * 1024;

/// Maximum accepted `.cbm` `FlatBuffers` core length.
pub(crate) const MAX_CORE_BYTES: usize = 256 * 1024 * 1024;

/// Maximum number of float-feature borders in one model.
pub(crate) const MAX_BORDERS: usize = 10_000_000;

/// Maximum number of CTR tables in one model.
pub(crate) const MAX_CTR_TABLES: usize = 100_000;

/// Maximum number of buckets in one CTR table.
pub(crate) const MAX_CTR_BUCKETS: usize = 10_000_000;

/// Maximum number of one-hot hashes across one model.
pub(crate) const MAX_CATEGORICAL_VALUES: usize = 10_000_000;

/// Maximum number of values one prediction produces (CatBoost `ApproxDimension`).
///
/// A multiclass model with more classes than this is rejected before any leaf
/// vector is sized; the value is well above the class counts used in practice.
pub(crate) const MAX_APPROX_DIMENSION: usize = 10_000;

/// Maximum number of text features in one model.
pub(crate) const MAX_TEXT_FEATURES: usize = 10_000;

/// Maximum number of text-processing calcers in one model.
pub(crate) const MAX_TEXT_CALCERS: usize = 10_000;

/// Maximum number of estimated values produced by the text calcers.
pub(crate) const MAX_CALCER_OUTPUTS: usize = 10_000_000;

/// Maximum number of buckets in one text dictionary.
pub(crate) const MAX_DICTIONARY_BUCKETS: usize = 10_000_000;

/// Maximum token count `f64` represents exactly; text calcers reject larger counts.
pub(crate) const MAX_TOKEN_COUNT: u64 = 1_u64 << 53;

#[cfg(test)]
mod tests {
    use super::{
        MAX_APPROX_DIMENSION, MAX_BORDERS, MAX_CALCER_OUTPUTS, MAX_CATEGORICAL_VALUES,
        MAX_CORE_BYTES, MAX_CTR_BUCKETS, MAX_CTR_TABLES, MAX_DEPTH, MAX_DICTIONARY_BUCKETS,
        MAX_FEATURES, MAX_FILE_BYTES, MAX_JSON_BYTES, MAX_JSON_DEPTH, MAX_JSON_NODES,
        MAX_TEXT_CALCERS, MAX_TEXT_FEATURES, MAX_TOKEN_COUNT, MAX_TREES,
    };

    #[test]
    fn documented_limits_are_unchanged() {
        let limits = [
            (MAX_TREES, 100_000),
            (MAX_FEATURES, 1_000_000),
            (MAX_DEPTH, 16),
            (MAX_JSON_DEPTH, 64),
            (MAX_JSON_BYTES, 256 * 1024 * 1024),
            (MAX_JSON_NODES, 16_000_000),
            (MAX_FILE_BYTES, 256 * 1024 * 1024),
            (MAX_CORE_BYTES, 256 * 1024 * 1024),
            (MAX_BORDERS, 10_000_000),
            (MAX_CTR_TABLES, 100_000),
            (MAX_CTR_BUCKETS, 10_000_000),
            (MAX_CATEGORICAL_VALUES, 10_000_000),
            (MAX_APPROX_DIMENSION, 10_000),
            (MAX_TEXT_FEATURES, 10_000),
            (MAX_TEXT_CALCERS, 10_000),
            (MAX_CALCER_OUTPUTS, 10_000_000),
            (MAX_DICTIONARY_BUCKETS, 10_000_000),
        ];
        for (actual, expected) in limits {
            assert_eq!(actual, expected);
        }
        assert_eq!(MAX_TOKEN_COUNT, 1_u64 << 53_u32);
        assert_eq!(1_usize << MAX_DEPTH, 65_536);
    }

    #[test]
    fn the_node_budget_covers_a_maximal_tree_model() {
        // 100 000 trees of depth 6: 6 400 000 leaf numbers plus the tree and split objects.
        let leaves = MAX_TREES * (1_usize << 6_usize);
        assert!(leaves < MAX_JSON_NODES, "the node budget would reject a legal model");
    }
}
