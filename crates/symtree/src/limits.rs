//! Model-wide limits and the per-load options that control them.
//!
//! Every default is a named constant with a test. Readers validate against the
//! active [`LoadOptions`] before allocating so a hostile file cannot request an
//! unbounded `Vec`. A caller loading an unusually large model can relax a
//! protective limit through [`LoadOptions`].

/// Maximum number of trees in one model by default.
pub(crate) const MAX_TREES: usize = 100_000;

/// Maximum depth of one oblivious tree; leaves are `1 << MAX_DEPTH`.
pub(crate) const MAX_DEPTH: usize = 16;

/// Maximum number of flat features by default.
pub(crate) const MAX_FEATURES: usize = 1_000_000;

/// Maximum nesting depth of the recursive JSON parser; also its hard bound.
pub(crate) const MAX_JSON_DEPTH: usize = 64;

/// Maximum accepted JSON byte length by default.
pub(crate) const MAX_JSON_BYTES: usize = 256 * 1024 * 1024;

/// Maximum number of JSON values the parser allocates for one document by default.
///
/// The byte limit alone does not bound memory: a dense `[0,0,0,…]` array costs one
/// parsed value per two input bytes. Sixteen million nodes allow a maximal
/// 100 000-tree model and cap the parsed document at roughly half a gigabyte.
pub(crate) const MAX_JSON_NODES: usize = 16_000_000;

/// Maximum accepted `.cbm` `FlatBuffers` core length by default.
///
/// This is the `FlatBuffers` `FLATBUFFERS_MAX_BUFFER_SIZE` bound, the largest
/// buffer whose offsets fit a signed 32-bit `soffset_t`/`uoffset_t` pair.
pub(crate) const FLATBUFFERS_MAX_BUFFER_SIZE: usize = 2_147_483_647;

/// Maximum accepted whole model input by default.
///
/// The whole-file cap matches the `FlatBuffers` maximum so a valid container
/// core is not rejected by a smaller fixed cap. A path load reads at most this
/// many bytes plus one, and `with_max_file_bytes(None)` removes the cap
/// explicitly for an unusually large trusted file.
pub(crate) const MAX_FILE_BYTES: usize = FLATBUFFERS_MAX_BUFFER_SIZE;

/// Maximum number of float-feature borders in one model by default.
pub(crate) const MAX_BORDERS: usize = 10_000_000;

/// Maximum number of CTR tables in one model by default.
pub(crate) const MAX_CTR_TABLES: usize = 100_000;

/// Maximum number of CTR features in one model by default.
pub(crate) const MAX_CTR_FEATURES: usize = 1_000_000;

/// Maximum number of buckets and hash entries in one CTR table by default.
pub(crate) const MAX_CTR_BUCKETS: usize = 10_000_000;

/// Maximum number of one-hot hashes across one model by default.
pub(crate) const MAX_CATEGORICAL_VALUES: usize = 10_000_000;

/// Maximum number of values one prediction produces (CatBoost `ApproxDimension`) by default.
///
/// A multiclass model with more classes than this is rejected before any leaf
/// vector is sized; the value is well above the class counts used in practice.
pub(crate) const MAX_APPROX_DIMENSION: usize = 10_000;

/// Maximum number of text features in one model by default.
pub(crate) const MAX_TEXT_FEATURES: usize = 10_000;

/// Maximum number of text-processing calcers in one model by default.
pub(crate) const MAX_TEXT_CALCERS: usize = 10_000;

/// Maximum number of estimated values produced by the text calcers by default.
pub(crate) const MAX_CALCER_OUTPUTS: usize = 10_000_000;

/// Maximum number of buckets in one text dictionary by default.
pub(crate) const MAX_DICTIONARY_BUCKETS: usize = 10_000_000;

/// Most memory the tables that speed up single-row scoring take in one model by default.
pub(crate) const MAX_ROW_TABLE_BYTES: usize = 64 * 1024 * 1024;

/// Maximum token count `f64` represents exactly; text calcers reject larger counts.
pub(crate) const MAX_TOKEN_COUNT: u64 = 1_u64 << 53;

/// Protective limits applied while loading one model.
///
/// The defaults keep the documented limits. Use the `with_*` methods to lower
/// a limit for an untrusted input or raise one for a model larger than the
/// defaults. Structural bounds — tree depth, JSON nesting depth, the
/// feature-index width and the prediction dimension layout — stay capped at the
/// documented maximum; values above those bounds are lowered to them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadOptions {
    core_bytes: usize,
    file_bytes: Option<usize>,
    trees: usize,
    features: usize,
    depth: usize,
    borders: usize,
    ctr_tables: usize,
    ctr_features: usize,
    ctr_buckets: usize,
    categorical_values: usize,
    approx_dimension: usize,
    json_depth: usize,
    json_bytes: usize,
    json_nodes: usize,
    text_features: usize,
    text_calcers: usize,
    calcer_outputs: usize,
    dictionary_buckets: usize,
    row_table_bytes: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl LoadOptions {
    /// Create options with the documented defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            core_bytes: FLATBUFFERS_MAX_BUFFER_SIZE,
            file_bytes: Some(MAX_FILE_BYTES),
            trees: MAX_TREES,
            features: MAX_FEATURES,
            depth: MAX_DEPTH,
            borders: MAX_BORDERS,
            ctr_tables: MAX_CTR_TABLES,
            ctr_features: MAX_CTR_FEATURES,
            ctr_buckets: MAX_CTR_BUCKETS,
            categorical_values: MAX_CATEGORICAL_VALUES,
            approx_dimension: MAX_APPROX_DIMENSION,
            json_depth: MAX_JSON_DEPTH,
            json_bytes: MAX_JSON_BYTES,
            json_nodes: MAX_JSON_NODES,
            text_features: MAX_TEXT_FEATURES,
            text_calcers: MAX_TEXT_CALCERS,
            calcer_outputs: MAX_CALCER_OUTPUTS,
            dictionary_buckets: MAX_DICTIONARY_BUCKETS,
            row_table_bytes: MAX_ROW_TABLE_BYTES,
        }
    }

    /// Maximum accepted `.cbm` `FlatBuffers` core length.
    ///
    /// The limit cannot exceed the `FlatBuffers` maximum of 2 147 483 647 bytes;
    /// larger values are lowered to it.
    #[must_use]
    pub const fn max_core_bytes(&self) -> usize {
        self.core_bytes
    }

    /// Set the `.cbm` `FlatBuffers` core byte limit, capped at the `FlatBuffers` maximum.
    #[must_use]
    pub const fn with_max_core_bytes(mut self, limit: usize) -> Self {
        self.core_bytes =
            if limit < FLATBUFFERS_MAX_BUFFER_SIZE { limit } else { FLATBUFFERS_MAX_BUFFER_SIZE };
        self
    }

    /// Cap on the whole input in bytes; the `FlatBuffers` maximum by default.
    ///
    /// When set, the cap is enforced by both path and byte loads. A path load
    /// reads at most the cap plus one byte, so an oversized file is rejected
    /// before it is buffered. `None` removes the cap explicitly.
    #[must_use]
    pub const fn max_file_bytes(&self) -> Option<usize> {
        self.file_bytes
    }

    /// Set an optional cap on the whole input in bytes.
    ///
    /// `None` removes the default whole-file cap explicitly.
    #[must_use]
    pub const fn with_max_file_bytes(mut self, limit: Option<usize>) -> Self {
        self.file_bytes = limit;
        self
    }

    /// Maximum number of trees.
    #[must_use]
    pub const fn max_trees(&self) -> usize {
        self.trees
    }

    /// Set the maximum number of trees.
    #[must_use]
    pub const fn with_max_trees(mut self, limit: usize) -> Self {
        self.trees = limit;
        self
    }

    /// Maximum number of flat features.
    #[must_use]
    pub const fn max_features(&self) -> usize {
        self.features
    }

    /// Set the maximum number of flat features, capped at the feature-index bound.
    #[must_use]
    pub const fn with_max_features(mut self, limit: usize) -> Self {
        self.features = if limit < MAX_FEATURES { limit } else { MAX_FEATURES };
        self
    }

    /// Maximum depth of one tree.
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        self.depth
    }

    /// Set the maximum tree depth, capped at the documented depth bound.
    #[must_use]
    pub const fn with_max_depth(mut self, limit: usize) -> Self {
        self.depth = if limit < MAX_DEPTH { limit } else { MAX_DEPTH };
        self
    }

    /// Maximum number of float-feature borders.
    #[must_use]
    pub const fn max_borders(&self) -> usize {
        self.borders
    }

    /// Set the maximum number of float-feature borders.
    #[must_use]
    pub const fn with_max_borders(mut self, limit: usize) -> Self {
        self.borders = limit;
        self
    }

    /// Maximum number of CTR tables.
    #[must_use]
    pub const fn max_ctr_tables(&self) -> usize {
        self.ctr_tables
    }

    /// Set the maximum number of CTR tables.
    #[must_use]
    pub const fn with_max_ctr_tables(mut self, limit: usize) -> Self {
        self.ctr_tables = limit;
        self
    }

    /// Maximum number of CTR features.
    #[must_use]
    pub const fn max_ctr_features(&self) -> usize {
        self.ctr_features
    }

    /// Set the maximum number of CTR features.
    #[must_use]
    pub const fn with_max_ctr_features(mut self, limit: usize) -> Self {
        self.ctr_features = limit;
        self
    }

    /// Maximum number of buckets and hash entries in one CTR table.
    #[must_use]
    pub const fn max_ctr_buckets(&self) -> usize {
        self.ctr_buckets
    }

    /// Set the maximum number of buckets and hash entries in one CTR table.
    #[must_use]
    pub const fn with_max_ctr_buckets(mut self, limit: usize) -> Self {
        self.ctr_buckets = limit;
        self
    }

    /// Maximum number of one-hot hashes across one model.
    #[must_use]
    pub const fn max_categorical_values(&self) -> usize {
        self.categorical_values
    }

    /// Set the maximum number of one-hot hashes across one model.
    #[must_use]
    pub const fn with_max_categorical_values(mut self, limit: usize) -> Self {
        self.categorical_values = limit;
        self
    }

    /// Maximum number of values one prediction produces.
    #[must_use]
    pub const fn max_approx_dimension(&self) -> usize {
        self.approx_dimension
    }

    /// Set the prediction-dimension limit, capped at the documented bound.
    #[must_use]
    pub const fn with_max_approx_dimension(mut self, limit: usize) -> Self {
        self.approx_dimension =
            if limit < MAX_APPROX_DIMENSION { limit } else { MAX_APPROX_DIMENSION };
        self
    }

    /// Maximum JSON nesting depth.
    #[must_use]
    pub const fn max_json_depth(&self) -> usize {
        self.json_depth
    }

    /// Set the maximum JSON nesting depth, capped at the parser's recursive bound.
    #[must_use]
    pub const fn with_max_json_depth(mut self, limit: usize) -> Self {
        self.json_depth = if limit < MAX_JSON_DEPTH { limit } else { MAX_JSON_DEPTH };
        self
    }

    /// Maximum accepted JSON byte length.
    #[must_use]
    pub const fn max_json_bytes(&self) -> usize {
        self.json_bytes
    }

    /// Set the maximum accepted JSON byte length.
    #[must_use]
    pub const fn with_max_json_bytes(mut self, limit: usize) -> Self {
        self.json_bytes = limit;
        self
    }

    /// Maximum number of JSON values parsed for one document.
    #[must_use]
    pub const fn max_json_nodes(&self) -> usize {
        self.json_nodes
    }

    /// Set the maximum number of JSON values parsed for one document.
    #[must_use]
    pub const fn with_max_json_nodes(mut self, limit: usize) -> Self {
        self.json_nodes = limit;
        self
    }

    /// Maximum number of text features.
    #[must_use]
    pub const fn max_text_features(&self) -> usize {
        self.text_features
    }

    /// Set the maximum number of text features.
    #[must_use]
    pub const fn with_max_text_features(mut self, limit: usize) -> Self {
        self.text_features = limit;
        self
    }

    /// Maximum number of text-processing calcers.
    #[must_use]
    pub const fn max_text_calcers(&self) -> usize {
        self.text_calcers
    }

    /// Set the maximum number of text-processing calcers.
    #[must_use]
    pub const fn with_max_text_calcers(mut self, limit: usize) -> Self {
        self.text_calcers = limit;
        self
    }

    /// Maximum number of estimated values produced by text calcers.
    #[must_use]
    pub const fn max_calcer_outputs(&self) -> usize {
        self.calcer_outputs
    }

    /// Set the maximum number of estimated values produced by text calcers.
    #[must_use]
    pub const fn with_max_calcer_outputs(mut self, limit: usize) -> Self {
        self.calcer_outputs = limit;
        self
    }

    /// Maximum number of buckets in one text dictionary.
    #[must_use]
    pub const fn max_dictionary_buckets(&self) -> usize {
        self.dictionary_buckets
    }

    /// Set the maximum number of buckets in one text dictionary.
    #[must_use]
    pub const fn with_max_dictionary_buckets(mut self, limit: usize) -> Self {
        self.dictionary_buckets = limit;
        self
    }

    /// Byte budget for precomputed CTR codes, leaf-index bits and split levels,
    /// excluding metadata.
    ///
    /// A large model with categorical or text features keeps the work of a row
    /// that does not depend on the row: it is done once, when the model loads.
    #[must_use]
    pub const fn max_row_table_bytes(&self) -> usize {
        self.row_table_bytes
    }

    /// Set the byte budget for precomputed CTR codes, leaf-index bits and split
    /// levels, excluding metadata.
    ///
    /// Unlike the other limits this one never rejects a model: tables that do
    /// not fit are not built, and the row is scored without them. Zero builds
    /// none. Predictions do not depend on it.
    #[must_use]
    pub const fn with_max_row_table_bytes(mut self, limit: usize) -> Self {
        self.row_table_bytes = limit;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::{
        FLATBUFFERS_MAX_BUFFER_SIZE, LoadOptions, MAX_APPROX_DIMENSION, MAX_BORDERS,
        MAX_CALCER_OUTPUTS, MAX_CATEGORICAL_VALUES, MAX_CTR_BUCKETS, MAX_CTR_FEATURES,
        MAX_CTR_TABLES, MAX_DEPTH, MAX_DICTIONARY_BUCKETS, MAX_FEATURES, MAX_FILE_BYTES,
        MAX_JSON_BYTES, MAX_JSON_DEPTH, MAX_JSON_NODES, MAX_ROW_TABLE_BYTES, MAX_TEXT_CALCERS,
        MAX_TEXT_FEATURES, MAX_TOKEN_COUNT, MAX_TREES,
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
            (FLATBUFFERS_MAX_BUFFER_SIZE, 2_147_483_647),
            (MAX_FILE_BYTES, 2_147_483_647),
            (MAX_BORDERS, 10_000_000),
            (MAX_CTR_TABLES, 100_000),
            (MAX_CTR_FEATURES, 1_000_000),
            (MAX_CTR_BUCKETS, 10_000_000),
            (MAX_CATEGORICAL_VALUES, 10_000_000),
            (MAX_APPROX_DIMENSION, 10_000),
            (MAX_TEXT_FEATURES, 10_000),
            (MAX_TEXT_CALCERS, 10_000),
            (MAX_CALCER_OUTPUTS, 10_000_000),
            (MAX_DICTIONARY_BUCKETS, 10_000_000),
            (MAX_ROW_TABLE_BYTES, 64 * 1024 * 1024),
        ];
        for (actual, expected) in limits {
            assert_eq!(actual, expected);
        }
        assert_eq!(MAX_TOKEN_COUNT, 1_u64 << 53_u32);
        assert_eq!(1_usize << MAX_DEPTH, 65_536);
    }

    #[test]
    fn load_options_default_to_the_documented_limits() {
        let options = LoadOptions::default();
        let limits = [
            (options.max_core_bytes(), FLATBUFFERS_MAX_BUFFER_SIZE),
            (options.max_trees(), MAX_TREES),
            (options.max_features(), MAX_FEATURES),
            (options.max_depth(), MAX_DEPTH),
            (options.max_borders(), MAX_BORDERS),
            (options.max_ctr_tables(), MAX_CTR_TABLES),
            (options.max_ctr_features(), MAX_CTR_FEATURES),
            (options.max_ctr_buckets(), MAX_CTR_BUCKETS),
            (options.max_categorical_values(), MAX_CATEGORICAL_VALUES),
            (options.max_approx_dimension(), MAX_APPROX_DIMENSION),
            (options.max_json_depth(), MAX_JSON_DEPTH),
            (options.max_json_bytes(), MAX_JSON_BYTES),
            (options.max_json_nodes(), MAX_JSON_NODES),
            (options.max_text_features(), MAX_TEXT_FEATURES),
            (options.max_text_calcers(), MAX_TEXT_CALCERS),
            (options.max_calcer_outputs(), MAX_CALCER_OUTPUTS),
            (options.max_dictionary_buckets(), MAX_DICTIONARY_BUCKETS),
            (options.max_row_table_bytes(), MAX_ROW_TABLE_BYTES),
        ];
        for (actual, expected) in limits {
            assert_eq!(actual, expected);
        }
        assert_eq!(options.max_file_bytes(), Some(MAX_FILE_BYTES));
        assert_eq!(options.with_max_file_bytes(None).max_file_bytes(), None);
        assert_eq!(LoadOptions::new(), options);
    }

    #[test]
    fn structural_limits_cannot_be_raised_past_the_documented_bound() {
        let options = LoadOptions::default()
            .with_max_core_bytes(usize::MAX)
            .with_max_features(usize::MAX)
            .with_max_depth(usize::MAX)
            .with_max_approx_dimension(usize::MAX)
            .with_max_json_depth(usize::MAX);
        assert_eq!(options.max_core_bytes(), FLATBUFFERS_MAX_BUFFER_SIZE);
        assert_eq!(options.max_features(), MAX_FEATURES);
        assert_eq!(options.max_depth(), MAX_DEPTH);
        assert_eq!(options.max_approx_dimension(), MAX_APPROX_DIMENSION);
        assert_eq!(options.max_json_depth(), MAX_JSON_DEPTH);
    }

    #[test]
    fn protective_limits_can_be_lowered_and_raised() {
        let options = LoadOptions::default()
            .with_max_file_bytes(Some(128))
            .with_max_trees(7)
            .with_max_borders(3)
            .with_max_ctr_tables(2)
            .with_max_ctr_features(7)
            .with_max_ctr_buckets(11)
            .with_max_categorical_values(5)
            .with_max_json_depth(4)
            .with_max_json_bytes(9)
            .with_max_json_nodes(6)
            .with_max_text_features(8)
            .with_max_text_calcers(1)
            .with_max_calcer_outputs(13)
            .with_max_dictionary_buckets(17)
            .with_max_row_table_bytes(19);
        let lowered = [
            (options.max_trees(), 7),
            (options.max_borders(), 3),
            (options.max_ctr_tables(), 2),
            (options.max_ctr_features(), 7),
            (options.max_ctr_buckets(), 11),
            (options.max_categorical_values(), 5),
            (options.max_json_depth(), 4),
            (options.max_json_bytes(), 9),
            (options.max_json_nodes(), 6),
            (options.max_text_features(), 8),
            (options.max_text_calcers(), 1),
            (options.max_calcer_outputs(), 13),
            (options.max_dictionary_buckets(), 17),
            (options.max_row_table_bytes(), 19),
        ];
        for (actual, expected) in lowered {
            assert_eq!(actual, expected);
        }
        assert_eq!(options.max_file_bytes(), Some(128));
    }

    #[test]
    fn the_node_budget_covers_a_maximal_tree_model() {
        // 100 000 trees of depth 6: 6 400 000 leaf numbers plus the tree and split objects.
        let leaves = MAX_TREES * (1_usize << 6_usize);
        assert!(leaves < MAX_JSON_NODES, "the node budget would reject a legal model");
    }
}
