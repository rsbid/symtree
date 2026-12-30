//! The in-memory model: validated trees, the feature map, scale/bias and loss.
//!
//! A model is compiled once at load. Prediction only reads these arrays; it
//! does not parse, allocate or consult any map.

use std::path::Path;

use crate::batch::QuantizedRow;
use crate::cbm;
use crate::ctr::{CtrFeature, CtrKernel, CtrTable};
use crate::error::{Error, FormatError, UnsupportedError};
use crate::feature_kernel::FeatureKernel;
use crate::float_kernel::FloatKernel;
use crate::json;
use crate::limits::{MAX_APPROX_DIMENSION, MAX_DEPTH, MAX_FILE_BYTES};
use crate::loss::Loss;
use crate::text::TextModel;
use crate::types::{Border, FeatureIndex, FeatureKind, NanMode};

/// A CatBoost model ready to score feature vectors.
#[derive(Debug, Clone)]
pub struct Model {
    trees: Vec<TreeLayout>,
    leaf_values: Vec<f64>,
    tree_leaf_offsets: Vec<usize>,
    max_depth: usize,
    features: FeatureMap,
    scale_and_bias: ScaleAndBias,
    loss: Loss,
    dimension: usize,
    ctr_features: Vec<CtrFeature>,
    ctr_tables: Vec<CtrTable>,
    pub(crate) ctr_kernel: Option<Box<CtrKernel>>,
    pub(crate) feature_kernel: Option<Box<FeatureKernel>>,
    pub(crate) estimated: Vec<usize>,
    pub(crate) text: Option<TextModel>,
    pub(crate) float_kernel: Option<FloatKernel>,
    pub(crate) quantized_row: Option<Box<QuantizedRow>>,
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
    /// type, tree structure, container version, class layout or loss this API does not support.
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
    /// [`Error::Unsupported`] for an unsupported feature type, CTR type, class layout or loss.
    pub fn from_json(text: &str) -> Result<Self, Error> {
        json::read(text)
    }

    /// The loss recorded in the model.
    #[must_use]
    pub const fn loss(&self) -> Loss {
        self.loss
    }

    /// Number of values one prediction produces (CatBoost `ApproxDimension`).
    ///
    /// A regression or binary model returns `1`; a multiclass model returns one
    /// value per class. [`Model::predict`] is only valid when the dimension is
    /// `1`; use [`Model::predict_vector`] otherwise.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Depth of the deepest tree in the model.
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// The scale applied after the tree sum.
    #[must_use]
    pub const fn scale(&self) -> Scale {
        self.scale_and_bias.scale
    }

    /// The bias applied after the scale, one value per prediction value.
    ///
    /// The slice length is [`Model::dimension`].
    #[must_use]
    pub const fn bias(&self) -> &Bias {
        &self.scale_and_bias.bias
    }

    /// The feature map: expected length and the kind of every feature.
    #[must_use]
    pub const fn features(&self) -> &FeatureMap {
        &self.features
    }

    /// Number of trees in the model.
    #[must_use]
    pub fn trees(&self) -> usize {
        self.trees.len()
    }

    #[cfg(test)]
    pub(crate) fn new(parts: ModelParts) -> Result<Self, Error> {
        let dimension = parts.scale_and_bias.len();
        if dimension > MAX_APPROX_DIMENSION {
            return Err(FormatError::LimitExceeded.into());
        }
        if dimension > 1 && !parts.loss.is_multiclass() {
            return Err(UnsupportedError::Loss.into());
        }
        for tree in &parts.trees {
            let expected = tree.expected_leaf_values(dimension)?;
            if tree.leaf_values().len() != expected {
                return Err(FormatError::TreeShape.into());
            }
        }
        let total_leaves = parts
            .trees
            .iter()
            .fold(0_usize, |total, tree| total.saturating_add(tree.leaf_values().len()));
        let mut trees = Vec::with_capacity(parts.trees.len());
        let mut leaf_values = Vec::with_capacity(total_leaves);
        for tree in parts.trees {
            let (splits, leaves) = tree.into_parts();
            leaf_values.extend_from_slice(&leaves);
            trees.push(TreeLayout::new(splits));
        }
        Self::from_flat(ModelFlatParts {
            trees,
            leaf_values,
            features: parts.features,
            scale_and_bias: parts.scale_and_bias,
            loss: parts.loss,
            ctr_features: parts.ctr_features,
            ctr_tables: parts.ctr_tables,
            estimated: parts.estimated,
            text: parts.text,
        })
    }

    /// Build a model from resolved layouts and one owned flat leaf array.
    pub(crate) fn from_flat(parts: ModelFlatParts) -> Result<Self, Error> {
        let dimension = parts.scale_and_bias.len();
        if dimension > MAX_APPROX_DIMENSION {
            return Err(FormatError::LimitExceeded.into());
        }
        if dimension > 1 && !parts.loss.is_multiclass() {
            return Err(UnsupportedError::Loss.into());
        }
        let mut tree_leaf_offsets: Vec<usize> =
            Vec::with_capacity(parts.trees.len().saturating_add(1));
        tree_leaf_offsets.push(0);
        let mut max_depth = 0_usize;
        for tree in &parts.trees {
            let depth = tree.splits().len();
            if depth > MAX_DEPTH {
                return Err(FormatError::LimitExceeded.into());
            }
            max_depth = max_depth.max(depth);
            let count =
                (1_usize << depth).checked_mul(dimension).ok_or(FormatError::LimitExceeded)?;
            let end = tree_leaf_offsets
                .last()
                .copied()
                .and_then(|start| start.checked_add(count))
                .ok_or(FormatError::LimitExceeded)?;
            tree_leaf_offsets.push(end);
        }
        if tree_leaf_offsets.last().copied() != Some(parts.leaf_values.len()) {
            return Err(FormatError::TreeShape.into());
        }
        if parts.leaf_values.iter().any(|value| !value.is_finite()) {
            return Err(FormatError::NonFiniteValue.into());
        }
        let float_kernel = FloatKernel::new(&parts.trees, &parts.features);
        let ctr_kernel = CtrKernel::new(&parts.trees, &parts.ctr_features)?.map(Box::new);
        let feature_kernel = if float_kernel.is_none() {
            FeatureKernel::new(
                &parts.trees,
                &parts.features,
                &parts.estimated,
                ctr_kernel.as_deref(),
            )?
            .map(Box::new)
        } else {
            None
        };
        let mut model = Self {
            trees: parts.trees,
            leaf_values: parts.leaf_values,
            tree_leaf_offsets,
            max_depth,
            features: parts.features,
            scale_and_bias: parts.scale_and_bias,
            loss: parts.loss,
            dimension,
            ctr_features: parts.ctr_features,
            ctr_tables: parts.ctr_tables,
            ctr_kernel,
            feature_kernel,
            estimated: parts.estimated,
            text: parts.text,
            float_kernel,
            quantized_row: None,
        };
        if model.float_kernel.is_none() && model.feature_kernel.is_none() {
            model.quantized_row = QuantizedRow::new(&model).map(Box::new);
        }
        Ok(model)
    }

    #[must_use]
    pub(crate) fn tree_slices(&self) -> &[TreeLayout] {
        &self.trees
    }

    #[must_use]
    pub(crate) fn leaves(&self) -> Leaves<'_> {
        Leaves::new(&self.leaf_values, &self.tree_leaf_offsets)
    }

    #[must_use]
    pub(crate) const fn scale_and_bias(&self) -> &ScaleAndBias {
        &self.scale_and_bias
    }

    pub(crate) fn ctr_feature(&self, index: usize) -> Result<&CtrFeature, FormatError> {
        self.ctr_features.get(index).ok_or(FormatError::TreeShape)
    }

    #[must_use]
    pub(crate) fn ctr_features(&self) -> &[CtrFeature] {
        &self.ctr_features
    }

    pub(crate) fn ctr_table(&self, index: usize) -> Result<&CtrTable, FormatError> {
        self.ctr_tables.get(index).ok_or(FormatError::TreeShape)
    }

    /// Bytes of the flat leaf array; the batch path uses it to decide whether
    /// a tree's leaves are cheap to refetch for every row.
    #[must_use]
    pub(crate) fn leaf_bytes(&self) -> usize {
        self.leaf_values.len().saturating_mul(size_of::<f64>())
    }
}

/// Resolved layouts and one owned leaf array, moved into a [`Model`] without copies.
#[derive(Debug)]
pub(crate) struct ModelFlatParts {
    pub(crate) trees: Vec<TreeLayout>,
    pub(crate) leaf_values: Vec<f64>,
    pub(crate) features: FeatureMap,
    pub(crate) scale_and_bias: ScaleAndBias,
    pub(crate) loss: Loss,
    pub(crate) ctr_features: Vec<CtrFeature>,
    pub(crate) ctr_tables: Vec<CtrTable>,
    pub(crate) estimated: Vec<usize>,
    pub(crate) text: Option<TextModel>,
}

/// The validated pieces a reader assembles into a [`Model`].
#[derive(Debug, Clone)]
#[cfg(test)]
pub(crate) struct ModelParts {
    pub(crate) trees: Vec<ObliviousTree>,
    pub(crate) features: FeatureMap,
    pub(crate) scale_and_bias: ScaleAndBias,
    pub(crate) loss: Loss,
    pub(crate) ctr_features: Vec<CtrFeature>,
    pub(crate) ctr_tables: Vec<CtrTable>,
    pub(crate) estimated: Vec<usize>,
    pub(crate) text: Option<TextModel>,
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

/// One vector prediction: the post-processed raw values and an optional
/// probability per class.
///
/// A multiclass model returns one value per class; a model with
/// [`Model::dimension`] equal to one returns a single-element vector, so the
/// same shape describes every model.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorVerdict {
    raw: Vec<f64>,
    probability: Option<Vec<f64>>,
}

impl VectorVerdict {
    pub(crate) const fn new(raw: Vec<f64>, probability: Option<Vec<f64>>) -> Self {
        Self { raw, probability }
    }

    /// The values after `scale` and `bias`, before any link function.
    #[must_use]
    pub fn raw(&self) -> &[f64] {
        &self.raw
    }

    /// One probability per output value for a classification loss; `None` for
    /// regression and unknown losses.
    ///
    /// Binary classification carries its single positive-class probability, so
    /// the slice length is [`Model::dimension`] here too.
    #[must_use]
    pub fn probability(&self) -> Option<&[f64]> {
        self.probability.as_deref()
    }

    /// Number of values in the prediction.
    #[must_use]
    pub fn len(&self) -> usize {
        self.raw.len()
    }

    /// Whether the prediction has no values. Always `false` for a loaded model.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    /// The index of the largest raw value.
    ///
    /// The first maximum wins. This is the position in the output vector, not
    /// a model label or a multi-label class decision. Returns `None` only for an
    /// empty vector, which a loaded model never produces.
    #[must_use]
    pub fn argmax(&self) -> Option<OutputIndex> {
        let mut winner = None;
        for (index, value) in self.raw.iter().enumerate() {
            if winner.is_none_or(|(_, best)| *value > best) {
                winner = Some((index, *value));
            }
        }
        winner.map(|(index, _value)| OutputIndex(index))
    }
}

/// A zero-based position in a model's output vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OutputIndex(usize);

impl OutputIndex {
    /// The position as a slice index.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// The flat feature order, the kind and the name of every feature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureMap {
    kinds: Vec<FeatureKind>,
    names: Vec<Option<String>>,
    /// Cached because every float call needs it; a linear scan of `kinds` on
    /// each row is measurable in a batch.
    first_non_float: Option<usize>,
}

impl FeatureMap {
    /// Build the map from one slot per feature, so the kind list and the name
    /// list cannot disagree in length.
    pub(crate) fn new(slots: Vec<(FeatureKind, Option<String>)>) -> Self {
        let (kinds, names): (Vec<FeatureKind>, Vec<Option<String>>) = slots.into_iter().unzip();
        let first_non_float = kinds.iter().position(|kind| !matches!(kind, FeatureKind::Float(_)));
        Self { kinds, names, first_non_float }
    }

    /// Number of features the model expects in a row.
    #[must_use]
    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    /// Whether the model expects an empty feature vector.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    /// Per-feature kind in flat feature order.
    #[must_use]
    pub fn kinds(&self) -> &[FeatureKind] {
        &self.kinds
    }

    /// The name CatBoost recorded for the feature at `index`.
    ///
    /// Returns `None` when the model has no name for the feature (CatBoost
    /// writes an empty `feature_id` when training data had no column names)
    /// or when `index` is outside the flat feature map.
    #[must_use]
    pub fn name(&self, index: usize) -> Option<&str> {
        self.names.get(index)?.as_deref()
    }

    /// Per-feature names in flat feature order.
    ///
    /// An item is `None` where the model records no name.
    pub fn names(&self) -> impl Iterator<Item = Option<&str>> + '_ {
        self.names.iter().map(Option::as_deref)
    }

    /// The flat index of the first feature named `name`, or `None`.
    ///
    /// CatBoost does not require feature names to be unique; when a name is
    /// repeated, the first feature in flat order wins. An empty name never
    /// matches, because an empty `feature_id` means "unnamed".
    #[must_use]
    pub fn index_of(&self, name: &str) -> Option<usize> {
        if name.is_empty() {
            return None;
        }
        self.names.iter().position(|candidate| candidate.as_deref() == Some(name))
    }

    /// Flat indices of every float feature, in flat order.
    pub fn float_features(&self) -> impl Iterator<Item = usize> + '_ {
        self.indices_where(|kind| matches!(kind, FeatureKind::Float(_)))
    }

    /// Flat indices of every categorical feature, in flat order.
    pub fn categorical_features(&self) -> impl Iterator<Item = usize> + '_ {
        self.indices_where(|kind| matches!(kind, FeatureKind::Category))
    }

    /// Flat indices of every text feature, in flat order.
    pub fn text_features(&self) -> impl Iterator<Item = usize> + '_ {
        self.indices_where(|kind| matches!(kind, FeatureKind::Text))
    }

    /// Whether the model has at least one categorical feature.
    #[must_use]
    pub fn has_categories(&self) -> bool {
        self.kinds.iter().any(|kind| matches!(kind, FeatureKind::Category))
    }

    /// Whether the model has at least one text feature.
    #[must_use]
    pub fn has_text(&self) -> bool {
        self.kinds.iter().any(|kind| matches!(kind, FeatureKind::Text))
    }

    /// The first feature that is not a float, used to reject `predict(&[f64])`.
    #[must_use]
    pub(crate) const fn first_non_float(&self) -> Option<usize> {
        self.first_non_float
    }

    fn indices_where<'map>(
        &'map self,
        predicate: impl Fn(FeatureKind) -> bool + 'map,
    ) -> impl Iterator<Item = usize> + 'map {
        self.kinds
            .iter()
            .enumerate()
            .filter(move |&(_, kind)| predicate(*kind))
            .map(|(index, _)| index)
    }
}

/// The split layout of one tree; leaves live in the model's flat leaf array.
#[derive(Debug, Clone)]
pub(crate) struct TreeLayout {
    splits: Vec<Split>,
}

impl TreeLayout {
    pub(crate) const fn new(splits: Vec<Split>) -> Self {
        Self { splits }
    }

    #[must_use]
    pub(crate) fn splits(&self) -> &[Split] {
        &self.splits
    }
}

/// A borrowed view of all leaf values with one offset per tree.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Leaves<'values> {
    values: &'values [f64],
    offsets: &'values [usize],
}

impl<'values> Leaves<'values> {
    const fn new(values: &'values [f64], offsets: &'values [usize]) -> Self {
        Self { values, offsets }
    }

    /// The contiguous leaf slice of one tree.
    pub(crate) fn tree(&self, index: usize) -> Option<&'values [f64]> {
        let start = *self.offsets.get(index)?;
        let end = *self.offsets.get(index.checked_add(1)?)?;
        self.values.get(start..end)
    }

    /// One scalar leaf value of a tree.
    pub(crate) fn value(&self, index: usize, leaf: usize) -> Option<f64> {
        self.tree(index)?.get(leaf).copied()
    }

    /// A fixed-size window at the tree's real offset, for bounded byte indices.
    ///
    /// This can include the following tree's values. Callers must form indices
    /// from this tree's own splits, so no value outside its leaves is read.
    pub(crate) fn window<const N: usize>(&self, index: usize) -> Option<&'values [f64; N]> {
        let start = *self.offsets.get(index)?;
        self.values.get(start..)?.first_chunk()
    }

    /// Number of trees described by the offsets.
    pub(crate) const fn tree_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }
}

/// One symmetric tree: split decisions by level and one leaf per bit pattern.
#[derive(Debug, Clone, PartialEq)]
#[cfg(test)]
pub(crate) struct ObliviousTree {
    splits: Vec<Split>,
    leaf_values: Vec<f64>,
}

#[cfg(test)]
impl ObliviousTree {
    #[cfg(test)]
    pub(crate) fn new(splits: Vec<Split>, leaf_values: Vec<f64>) -> Result<Self, FormatError> {
        Self::with_dimension(splits, leaf_values, 1)
    }

    /// Build a tree whose leaf block stores `dimension` values per leaf.
    ///
    /// CatBoost lays a multiclass tree out leaf-major:
    /// `leaf_values[leaf * dimension + value]` (`ApproxDimension` from the
    /// core). A scalar tree is the same layout with `dimension == 1`.
    pub(crate) fn with_dimension(
        splits: Vec<Split>,
        leaf_values: Vec<f64>,
        dimension: usize,
    ) -> Result<Self, FormatError> {
        let depth = splits.len();
        if depth > MAX_DEPTH {
            return Err(FormatError::LimitExceeded);
        }
        let expected = Self::expected_leaf_values_for(depth, dimension)?;
        if leaf_values.len() != expected {
            return Err(FormatError::TreeShape);
        }
        if leaf_values.iter().any(|value| !value.is_finite()) {
            return Err(FormatError::NonFiniteValue);
        }
        Ok(Self { splits, leaf_values })
    }

    /// Number of leaf values a tree of `depth` with `dimension` outputs holds.
    pub(crate) fn expected_leaf_values(&self, dimension: usize) -> Result<usize, FormatError> {
        Self::expected_leaf_values_for(self.splits.len(), dimension)
    }

    fn expected_leaf_values_for(depth: usize, dimension: usize) -> Result<usize, FormatError> {
        if dimension == 0 || dimension > MAX_APPROX_DIMENSION {
            return Err(FormatError::LimitExceeded);
        }
        let leaves = 1_usize << depth;
        leaves.checked_mul(dimension).ok_or(FormatError::LimitExceeded)
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn splits(&self) -> &[Split] {
        &self.splits
    }

    #[must_use]
    pub(crate) fn leaf_values(&self) -> &[f64] {
        &self.leaf_values
    }

    pub(crate) fn into_parts(self) -> (Vec<Split>, Vec<f64>) {
        (self.splits, self.leaf_values)
    }
}

/// One condition of an oblivious tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Split {
    /// A float feature compared against a border.
    Float { feature: FeatureIndex, border: Border, nan_mode: NanMode },
    /// A categorical feature equal to one stored hash.
    OneHot { feature: FeatureIndex, value: u32 },
    /// A CTR feature compared against a border.
    Ctr { feature: u32, border: Border },
    /// An estimated text feature compared against a border.
    Estimated { feature: u32, border: Border },
}

impl Split {
    /// A float split; the kernel compares in `f32` and strictly above.
    pub(crate) const fn float(feature: FeatureIndex, border: Border, nan_mode: NanMode) -> Self {
        Self::Float { feature, border, nan_mode }
    }

    /// A one-hot split: the category hash equals `value`.
    pub(crate) const fn one_hot(feature: FeatureIndex, value: u32) -> Self {
        Self::OneHot { feature, value }
    }

    /// A CTR split: the computed value is strictly above `border`.
    pub(crate) const fn ctr(feature: u32, border: Border) -> Self {
        Self::Ctr { feature, border }
    }

    /// An estimated split: the calcer output is strictly above `border`.
    pub(crate) const fn estimated(feature: u32, border: Border) -> Self {
        Self::Estimated { feature, border }
    }
}

/// The finite multiplier applied to a model's tree sum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scale(f64);

impl Scale {
    /// The multiplier as an `f64`.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// The finite offsets applied after scaling, one per output value.
#[derive(Debug, Clone, PartialEq)]
pub struct Bias(Vec<f64>);

impl Bias {
    /// The offsets in model output order.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.0
    }
}

/// The post-processing applied after the tree sum, one bias per output value.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ScaleAndBias {
    scale: Scale,
    bias: Bias,
    first_bias: f64,
}

impl ScaleAndBias {
    pub(crate) fn new(scale: f64, bias: f64) -> Result<Self, FormatError> {
        Self::with_bias(scale, vec![bias])
    }

    pub(crate) fn with_bias(scale: f64, bias: Vec<f64>) -> Result<Self, FormatError> {
        if !scale.is_finite() || bias.iter().any(|value| !value.is_finite()) {
            return Err(FormatError::NonFiniteValue);
        }
        if bias.len() > MAX_APPROX_DIMENSION {
            return Err(FormatError::LimitExceeded);
        }
        let Some(first_bias) = bias.first().copied() else {
            return Err(FormatError::NonFiniteValue);
        };
        Ok(Self { scale: Scale(scale), bias: Bias(bias), first_bias })
    }

    pub(crate) fn len(&self) -> usize {
        self.bias.values().len()
    }

    #[must_use]
    #[expect(
        clippy::suboptimal_flops,
        reason = "FMA changes the last bits; CatBoost applies scale and bias as two operations"
    )]
    pub(crate) fn apply(&self, raw: f64) -> f64 {
        self.scale.get() * raw + self.first_bias
    }

    /// Apply the scale and one bias per value to a full prediction vector.
    pub(crate) fn apply_into(&self, raw: &mut [f64]) -> Result<(), FormatError> {
        if raw.len() != self.len() {
            return Err(FormatError::TreeShape);
        }
        for (value, bias) in raw.iter_mut().zip(self.bias.values()) {
            *value = self.scale.get() * *value + bias;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use super::{FeatureMap, Model, ModelParts, ObliviousTree, ScaleAndBias, Split};
    use crate::error::{Error, FormatError};
    use crate::loss::Loss;
    use crate::types::{Border, FeatureIndex, FeatureKind, NanMode};

    const FIXTURE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1/float-shallow");

    fn split() -> Split {
        let feature = FeatureIndex::new(0).expect("feature zero is valid");
        let border = Border::new(0.5).expect("border is finite");
        Split::float(feature, border, NanMode::Min)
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
    fn feature_map_reports_its_kinds() {
        let map = FeatureMap::new(vec![
            (FeatureKind::Float(NanMode::Min), None),
            (FeatureKind::Category, None),
        ]);
        assert_eq!(map.len(), 2);
        assert!(!map.is_empty());
        assert!(map.has_categories());
        assert_eq!(map.kinds().len(), 2);
        assert_eq!(map.float_features().collect::<Vec<_>>(), vec![0]);
        assert_eq!(map.categorical_features().collect::<Vec<_>>(), vec![1]);
        assert_eq!(map.text_features().collect::<Vec<_>>(), Vec::<usize>::new());
        let text = FeatureMap::new(vec![(FeatureKind::Text, None)]);
        assert!(text.has_text());
        assert_eq!(text.first_non_float(), Some(0));
    }

    #[test]
    fn feature_map_reads_names_by_index_and_by_name() {
        let map = FeatureMap::new(vec![
            (FeatureKind::Float(NanMode::Min), Some("age".to_owned())),
            (FeatureKind::Category, Some("city".to_owned())),
        ]);
        assert_eq!(map.name(0), Some("age"));
        assert_eq!(map.name(1), Some("city"));
        assert_eq!(map.name(2), None);
        assert_eq!(map.names().collect::<Vec<_>>(), vec![Some("age"), Some("city")]);
        assert_eq!(map.index_of("city"), Some(1));
        assert_eq!(map.index_of("missing"), None);
        assert_eq!(map.index_of(""), None);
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

    #[test]
    fn model_parts_are_assembled_without_a_ctr_table() {
        let tree = ObliviousTree::new(vec![split()], vec![1.0, 2.0]).expect("tree is valid");
        let parts = ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(vec![(FeatureKind::Float(NanMode::Min), None)]),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Logloss,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        };
        let model = Model::new(parts).expect("test model is valid");
        assert_eq!(model.trees(), 1);
        assert_eq!(model.ctr_feature(0).expect_err("no such CTR feature"), FormatError::TreeShape);
        assert_eq!(model.ctr_table(0).expect_err("no such table"), FormatError::TreeShape);
    }
}
