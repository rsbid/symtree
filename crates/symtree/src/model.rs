//! The in-memory model: validated trees, the feature map, scale/bias and loss.
//!
//! A model is compiled once at load. Prediction only reads these arrays; it
//! does not parse, allocate or consult any map.

use std::path::Path;

use crate::cbm;
use crate::error::{Error, FormatError};
use crate::json;
use crate::limits::{MAX_DEPTH, MAX_FILE_BYTES};
use crate::loss::Loss;
use crate::types::{Border, FeatureIndex, NanMode};

/// A CatBoost model ready to score feature vectors.
#[derive(Debug, Clone)]
pub struct Model {
    trees: Vec<ObliviousTree>,
    features: FeatureMap,
    scale_and_bias: ScaleAndBias,
    loss: Loss,
}

impl Model {
    /// Load a model from a file.
    ///
    /// The format is detected from the bytes: the CatBoost `.cbm` container
    /// and the JSON export are both supported.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Io`] when the file cannot be read, [`FormatError::LimitExceeded`]
    /// when the file exceeds the documented size limit, and any load error documented on
    /// [`Model::from_bytes`].
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, Error> {
        let path = path.as_ref();
        let length = usize::try_from(std::fs::metadata(path)?.len())
            .map_err(|_error| FormatError::LimitExceeded)?;
        if length > MAX_FILE_BYTES {
            return Err(FormatError::LimitExceeded.into());
        }
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Load a model from its bytes.
    ///
    /// A `CBM1` container is read from its `FlatBuffers` core; any other input
    /// is parsed as the CatBoost JSON export.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] for an unknown signature, invalid UTF-8, a
    /// truncated or trailing input or a malformed model, and
    /// [`Error::Unsupported`] when the model is well formed but uses a feature
    /// type, tree structure, container version or loss this API does not support.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.starts_with(b"CBM1") {
            return cbm::read(bytes);
        }
        let text = std::str::from_utf8(bytes).map_err(|_utf8_error| FormatError::Json)?;
        let trimmed = text.trim_start_matches(char::is_whitespace);
        if !trimmed.starts_with('{') {
            return Err(FormatError::UnknownSignature.into());
        }
        Self::from_json(text)
    }

    /// Load a model from CatBoost JSON text.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] when the JSON is malformed, a required key is
    /// absent, a tree is inconsistent or a model value is non-finite, and
    /// [`Error::Unsupported`] for an unsupported feature type or loss.
    pub fn from_json(text: &str) -> Result<Self, Error> {
        json::read(text)
    }

    /// The loss recorded in the model.
    #[must_use]
    pub const fn loss(&self) -> Loss {
        self.loss
    }

    /// The feature map: expected length and per-feature `NaN` behaviour.
    #[must_use]
    pub const fn features(&self) -> &FeatureMap {
        &self.features
    }

    /// Number of trees in the model.
    #[must_use]
    pub fn trees(&self) -> usize {
        self.trees.len()
    }

    pub(crate) const fn new(
        trees: Vec<ObliviousTree>,
        features: FeatureMap,
        scale_and_bias: ScaleAndBias,
        loss: Loss,
    ) -> Self {
        Self { trees, features, scale_and_bias, loss }
    }

    #[must_use]
    pub(crate) fn tree_slices(&self) -> &[ObliviousTree] {
        &self.trees
    }

    #[must_use]
    pub(crate) const fn scale_and_bias(&self) -> ScaleAndBias {
        self.scale_and_bias
    }
}

/// One prediction: the post-processed raw value and an optional probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Verdict {
    raw: f64,
    probability: Option<f64>,
}

impl Verdict {
    pub(crate) const fn new(raw: f64, probability: Option<f64>) -> Self {
        Self { raw, probability }
    }

    /// The value after `scale` and `bias`, before any link function.
    #[must_use]
    pub const fn raw(self) -> f64 {
        self.raw
    }

    /// The probability for a classification loss; `None` for regression and
    /// unknown losses.
    #[must_use]
    pub const fn probability(self) -> Option<f64> {
        self.probability
    }
}

/// The flat feature order and the `NaN` mode of every feature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureMap {
    nan_modes: Vec<NanMode>,
}

impl FeatureMap {
    pub(crate) const fn new(nan_modes: Vec<NanMode>) -> Self {
        Self { nan_modes }
    }

    /// Number of features the model expects in a row.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nan_modes.len()
    }

    /// Whether the model expects an empty feature vector.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nan_modes.is_empty()
    }

    /// Per-feature `NaN` behaviour in flat feature order.
    #[must_use]
    pub fn nan_modes(&self) -> &[NanMode] {
        &self.nan_modes
    }
}

/// One symmetric tree: split decisions by level and one leaf per bit pattern.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ObliviousTree {
    splits: Vec<Split>,
    leaf_values: Vec<f64>,
}

impl ObliviousTree {
    pub(crate) fn new(splits: Vec<Split>, leaf_values: Vec<f64>) -> Result<Self, FormatError> {
        let depth = splits.len();
        if depth > MAX_DEPTH {
            return Err(FormatError::LimitExceeded);
        }
        let expected = 1_usize << depth;
        if leaf_values.len() != expected {
            return Err(FormatError::TreeShape);
        }
        if leaf_values.iter().any(|value| !value.is_finite()) {
            return Err(FormatError::NonFiniteValue);
        }
        Ok(Self { splits, leaf_values })
    }

    #[must_use]
    pub(crate) fn splits(&self) -> &[Split] {
        &self.splits
    }

    #[must_use]
    pub(crate) fn leaf_values(&self) -> &[f64] {
        &self.leaf_values
    }
}

/// One float-feature split of an oblivious tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Split {
    feature: FeatureIndex,
    border: Border,
    nan_mode: NanMode,
}

impl Split {
    pub(crate) const fn new(feature: FeatureIndex, border: Border, nan_mode: NanMode) -> Self {
        Self { feature, border, nan_mode }
    }

    #[must_use]
    pub(crate) const fn feature(self) -> FeatureIndex {
        self.feature
    }

    #[must_use]
    pub(crate) const fn border(self) -> Border {
        self.border
    }

    #[must_use]
    pub(crate) const fn nan_mode(self) -> NanMode {
        self.nan_mode
    }
}

/// The scalar post-processing applied after the tree sum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ScaleAndBias {
    scale: f64,
    bias: f64,
}

impl ScaleAndBias {
    pub(crate) const fn new(scale: f64, bias: f64) -> Result<Self, FormatError> {
        if !scale.is_finite() || !bias.is_finite() {
            return Err(FormatError::NonFiniteValue);
        }
        Ok(Self { scale, bias })
    }

    #[must_use]
    #[expect(
        clippy::suboptimal_flops,
        reason = "FMA changes the last bits; CatBoost applies scale and bias as two operations"
    )]
    pub(crate) fn apply(self, raw: f64) -> f64 {
        self.scale * raw + self.bias
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use super::{FeatureMap, Model, ObliviousTree, ScaleAndBias};
    use crate::error::{Error, FormatError};
    use crate::types::{Border, FeatureIndex, NanMode};

    const FIXTURE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1/float-shallow");

    fn split() -> super::Split {
        let feature = FeatureIndex::new(0).expect("feature zero is valid");
        let border = Border::new(0.5).expect("border is finite");
        super::Split::new(feature, border, NanMode::Min)
    }

    #[test]
    fn a_tree_rejects_a_mismatched_leaf_count() {
        let result = ObliviousTree::new(vec![split()], vec![1.0]);
        assert!(matches!(result, Err(FormatError::TreeShape)));
    }

    #[test]
    fn a_tree_rejects_a_non_finite_leaf() {
        let result = ObliviousTree::new(vec![], vec![f64::NAN]);
        assert!(matches!(result, Err(FormatError::NonFiniteValue)));
    }

    #[test]
    fn a_depth_zero_tree_has_one_leaf() {
        let tree = ObliviousTree::new(vec![], vec![0.25]).expect("a one-leaf tree is valid");
        assert_eq!(tree.splits().len(), 0);
        assert_eq!(tree.leaf_values().len(), 1);
    }

    #[test]
    fn scale_and_bias_reject_non_finite_values() {
        assert!(matches!(ScaleAndBias::new(f64::INFINITY, 0.0), Err(FormatError::NonFiniteValue)));
        assert!(matches!(ScaleAndBias::new(1.0, f64::NAN), Err(FormatError::NonFiniteValue)));
    }

    #[test]
    fn feature_map_reports_its_modes() {
        let map = FeatureMap::new(vec![NanMode::Min, NanMode::Max]);
        assert_eq!(map.len(), 2);
        assert!(!map.is_empty());
        assert_eq!(map.nan_modes(), &[NanMode::Min, NanMode::Max][..]);
    }

    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(format!("{FIXTURE_DIR}/{name}")).expect("fixture is readable")
    }

    #[test]
    fn from_bytes_detects_the_container_and_the_json_export() {
        let from_cbm = Model::from_bytes(&fixture("model.cbm")).expect("container is valid");
        let from_json_bytes = Model::from_bytes(&fixture("model.json")).expect("json is valid");
        assert_eq!(from_cbm.trees(), 20);
        assert_eq!(from_cbm.trees(), from_json_bytes.trees());
        assert_eq!(from_cbm.features(), from_json_bytes.features());
        let row = [0.25_f64; 5];
        assert_eq!(
            from_cbm.predict(&row).expect("row is valid").to_bits(),
            from_json_bytes.predict(&row).expect("row is valid").to_bits()
        );
    }

    #[test]
    fn from_json_reads_the_export_directly() {
        let text = std::fs::read_to_string(format!("{FIXTURE_DIR}/model.json"))
            .expect("fixture is readable");
        let model = Model::from_json(&text).expect("json is valid");
        assert_eq!(model.trees(), 20);
    }

    #[test]
    fn from_bytes_rejects_input_that_is_neither_format() {
        assert!(matches!(
            Model::from_bytes(b"not a model"),
            Err(Error::Format(FormatError::UnknownSignature))
        ));
        assert!(matches!(Model::from_bytes(b"{}"), Err(Error::Format(FormatError::MissingField))));
    }

    #[test]
    fn from_bytes_rejects_a_truncated_container() {
        assert!(matches!(Model::from_bytes(b"CBM1"), Err(Error::Format(FormatError::Truncated))));
        let mut bytes = fixture("model.cbm");
        bytes.truncate(bytes.len() - 1_usize);
        assert!(matches!(Model::from_bytes(&bytes), Err(Error::Format(FormatError::Truncated))));
    }

    #[test]
    fn from_bytes_rejects_trailing_bytes_after_the_container() {
        let mut bytes = fixture("model.cbm");
        bytes.push(0_u8);
        assert!(matches!(
            Model::from_bytes(&bytes),
            Err(Error::Format(FormatError::TrailingBytes))
        ));
    }

    #[test]
    fn from_path_reports_a_missing_file() {
        let path = format!("{FIXTURE_DIR}/does-not-exist.cbm");
        assert!(matches!(Model::from_path(path), Err(Error::Io(_))));
    }

    #[test]
    fn a_model_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Model>();
    }
}
