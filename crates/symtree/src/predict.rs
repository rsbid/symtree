//! The prediction kernel: leaf selection, tree sum and post-processing.
//!
//! The kernel is `f64` for the sum but compares features and borders as `f32`,
//! exactly like CatBoost. It borrows the model and the row and allocates
//! nothing.

use crate::batch::{BATCH_MIN_ROWS, QuantizedCall, QuantizedInput, QuantizedScratch};
use crate::ctr::CtrScratch;
use crate::error::{Error, FormatError, ShapeError};
use crate::feature_kernel::{FeatureInputs, FeatureScratch};
use crate::features::{FeatureValue, Features};
use crate::float_kernel::STACK_BINS;
use crate::model::{Model, Split, TreeLayout, VectorVerdict, Verdict};
use crate::row::{FeatureRow, FloatRow, Row};
use crate::text::TextOutputs;
use crate::types::{FeatureKind, float_goes_right};

/// Reusable single-row buffers, including the dynamic quantized-kernel scratch.
#[derive(Debug, Default)]
pub(crate) struct RowScratch {
    quantized: Option<QuantizedScratch>,
    text: Option<TextOutputs>,
    ctr: Option<CtrScratch>,
    feature: Option<FeatureScratch>,
}

impl Model {
    /// Score one float feature vector.
    ///
    /// Features are in the model's flat feature order. The result is the raw
    /// value after `scale` and `bias`, before any link function. A model with
    /// categorical features needs [`Model::predict_features`].
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::WrongLength`] when the row length differs from
    /// the length reported by [`Model::features`], [`ShapeError::FeatureType`]
    /// when the model has a categorical feature, and
    /// [`ShapeError::NanForbidden`] when a `NaN` reaches a feature whose mode
    /// is [`crate::NanMode::Forbidden`].
    pub fn predict(&self, features: &[f64]) -> Result<f64, Error> {
        self.require_scalar()?;
        let row = self.float_row(features)?;
        if let Some(raw) = self.fast_raw(features)? {
            return Ok(self.scale_and_bias().apply(raw));
        }
        self.predict_slow(row)
    }

    /// Score one float feature vector and expose the probability when the loss
    /// has a link function.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`Model::predict`].
    pub fn verdict(&self, features: &[f64]) -> Result<Verdict, Error> {
        self.require_scalar()?;
        let row = self.float_row(features)?;
        if let Some(raw) = self.fast_raw(features)? {
            let approx = self.scale_and_bias().apply(raw);
            return Ok(Verdict::new(approx, self.loss().probability(approx)));
        }
        self.verdict_slow(row)
    }

    /// Score many float rows with one output allocation.
    ///
    /// # Errors
    ///
    /// The row that fails is reported with the same shape errors as
    /// [`Model::predict`]; the rows before it have already been computed.
    pub fn predict_many(&self, rows: &[&[f64]]) -> Result<Vec<f64>, Error> {
        self.require_scalar()?;
        if rows.len() >= BATCH_MIN_ROWS && (self.uses_blocked_batch() || self.uses_float_batch()) {
            let mut batch = self.batch()?;
            let mut scores = Vec::with_capacity(rows.len());
            batch.predict_many(rows, &mut scores)?;
            return Ok(scores);
        }
        if let Some(scores) = self.predict_many_fast(rows)? {
            return Ok(scores);
        }
        let mut scores = Vec::with_capacity(rows.len());
        for row in rows {
            scores.push(self.predict(row)?);
        }
        Ok(scores)
    }

    fn predict_many_fast(&self, rows: &[&[f64]]) -> Result<Option<Vec<f64>>, Error> {
        let Some(kernel) = &self.float_kernel else {
            return Ok(None);
        };
        if kernel.slot_count() > STACK_BINS {
            return Ok(None);
        }
        let mut bins = [0_u32; STACK_BINS];
        let mut scores = Vec::with_capacity(rows.len());
        for row in rows {
            self.check_float_row(row)?;
            let raw = kernel.sum(row, self.leaves(), &mut bins)?;
            scores.push(self.scale_and_bias().apply(raw));
        }
        Ok(Some(scores))
    }

    /// The leaf index selected in every tree, in model order.
    ///
    /// This is the parity seam: the golden corpus compares these integers
    /// exactly, because a wrong branch can still produce a plausible number.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`Model::predict`].
    pub fn leaf_indexes(&self, features: &[f64]) -> Result<Vec<usize>, Error> {
        let row = self.float_row(features)?;
        let mut ctr_scratch = None;
        let ctr = self.prepare_ctr(&row, &mut ctr_scratch)?;
        let context = SplitContext { row: &row, estimated: &[], ctr };
        self.leaf_indexes_for(&context)
    }

    /// Score one row that may mix floats and categories.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::WrongLength`] when the row length differs from the
    /// model, and [`ShapeError::FeatureType`] when a value is not the kind the
    /// model expects at that position.
    pub fn predict_features(&self, features: &Features) -> Result<f64, Error> {
        self.predict_features_with(features, &mut RowScratch::default())
    }

    pub(crate) fn predict_features_with(
        &self,
        features: &Features,
        scratch: &mut RowScratch,
    ) -> Result<f64, Error> {
        self.require_scalar()?;
        let raw = self.raw_features_for(features, scratch)?;
        Ok(self.scale_and_bias().apply(raw))
    }

    /// Score one mixed row and expose the probability when the loss has a link
    /// function.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`Model::predict_features`].
    pub fn verdict_features(&self, features: &Features) -> Result<Verdict, Error> {
        self.verdict_features_with(features, &mut RowScratch::default())
    }

    pub(crate) fn verdict_features_with(
        &self,
        features: &Features,
        scratch: &mut RowScratch,
    ) -> Result<Verdict, Error> {
        self.require_scalar()?;
        let raw = self.raw_features_for(features, scratch)?;
        let approx = self.scale_and_bias().apply(raw);
        Ok(Verdict::new(approx, self.loss().probability(approx)))
    }

    /// Score many mixed rows with one output allocation.
    ///
    /// # Errors
    ///
    /// The row that fails is reported with the same shape errors as
    /// [`Model::predict_features`].
    pub fn predict_many_features(&self, rows: &[Features]) -> Result<Vec<f64>, Error> {
        self.require_scalar()?;
        if rows.len() >= BATCH_MIN_ROWS {
            let mut batch = self.batch()?;
            let mut scores = Vec::with_capacity(rows.len());
            batch.predict_many_features(rows, &mut scores)?;
            return Ok(scores);
        }
        let mut scores = Vec::with_capacity(rows.len());
        let mut scratch = RowScratch::default();
        for values in rows {
            let raw = self.raw_features_for(values, &mut scratch)?;
            scores.push(self.scale_and_bias().apply(raw));
        }
        Ok(scores)
    }

    /// The leaf index selected in every tree for a mixed row.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`Model::predict_features`].
    pub fn leaf_indexes_features(&self, features: &Features) -> Result<Vec<usize>, Error> {
        let row = self.feature_row(features)?;
        let mut text_scratch = None;
        let estimated = self.text_outputs_slice(&row, &mut text_scratch)?;
        let mut ctr_scratch = None;
        let ctr = self.prepare_ctr(&row, &mut ctr_scratch)?;
        let context = SplitContext { row: &row, estimated, ctr };
        self.leaf_indexes_for(&context)
    }

    /// Score one float feature vector and return one raw value per output.
    ///
    /// A scalar model returns a one-element vector; a multiclass model returns
    /// one value per class. The values are after `scale` and `bias`, before the
    /// link function. [`Model::predict`] rejects a model whose
    /// [`Model::dimension`] is greater than one, so this is the call for a
    /// multiclass model.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`Model::predict`].
    pub fn predict_vector(&self, features: &[f64]) -> Result<Vec<f64>, Error> {
        let row = self.float_row(features)?;
        let mut raw = vec![0.0_f64; self.dimension()];
        if !self.fast_raw_vector(features, &mut raw)? {
            self.sum_vector_slow(row, &mut raw)?;
        }
        self.scale_and_bias().apply_into(&mut raw)?;
        Ok(raw)
    }

    /// Score one float feature vector and expose the per-class probability for
    /// a multiclass loss.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`Model::predict`], plus
    /// [`FormatError::NonFiniteValue`] when softmax has no defined result.
    pub fn verdict_vector(&self, features: &[f64]) -> Result<VectorVerdict, Error> {
        let raw = self.predict_vector(features)?;
        let probability = self.loss().vector_probability(&raw)?;
        Ok(VectorVerdict::new(raw, probability))
    }

    /// Score one row that may mix floats and categories, returning one raw
    /// value per output.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`Model::predict_features`].
    pub fn predict_vector_features(&self, features: &Features) -> Result<Vec<f64>, Error> {
        self.predict_vector_features_with(features, &mut RowScratch::default())
    }

    pub(crate) fn predict_vector_features_with(
        &self,
        features: &Features,
        scratch: &mut RowScratch,
    ) -> Result<Vec<f64>, Error> {
        let row = self.feature_row(features)?;
        let mut raw = vec![0.0_f64; self.dimension()];
        self.raw_vector_features(&row, &mut raw, scratch)?;
        self.scale_and_bias().apply_into(&mut raw)?;
        Ok(raw)
    }

    /// Score one mixed row and expose the per-class probability for a
    /// multiclass loss.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`Model::predict_features`], plus
    /// [`FormatError::NonFiniteValue`] when softmax has no defined result.
    pub fn verdict_vector_features(&self, features: &Features) -> Result<VectorVerdict, Error> {
        self.verdict_vector_features_with(features, &mut RowScratch::default())
    }

    pub(crate) fn verdict_vector_features_with(
        &self,
        features: &Features,
        scratch: &mut RowScratch,
    ) -> Result<VectorVerdict, Error> {
        let raw = self.predict_vector_features_with(features, scratch)?;
        let probability = self.loss().vector_probability(&raw)?;
        Ok(VectorVerdict::new(raw, probability))
    }

    /// Score many float rows, returning one raw vector per row.
    ///
    /// # Errors
    ///
    /// The row that fails is reported with the same shape errors as
    /// [`Model::predict_vector`].
    pub fn predict_vector_many(&self, rows: &[&[f64]]) -> Result<Vec<Vec<f64>>, Error> {
        if rows.len() >= BATCH_MIN_ROWS {
            let mut batch = self.batch()?;
            let mut flat = Vec::new();
            batch.predict_vector_many(rows, &mut flat)?;
            return Ok(flat.chunks(self.dimension()).map(<[f64]>::to_vec).collect());
        }
        let mut scores = Vec::with_capacity(rows.len());
        for row in rows {
            scores.push(self.predict_vector(row)?);
        }
        Ok(scores)
    }

    /// Score many mixed rows, returning one raw vector per row.
    ///
    /// # Errors
    ///
    /// The row that fails is reported with the same shape errors as
    /// [`Model::predict_vector_features`].
    pub fn predict_vector_many_features(&self, rows: &[Features]) -> Result<Vec<Vec<f64>>, Error> {
        if rows.len() >= BATCH_MIN_ROWS {
            let mut batch = self.batch()?;
            let mut flat = Vec::new();
            batch.predict_vector_many_features(rows, &mut flat)?;
            return Ok(flat.chunks(self.dimension()).map(<[f64]>::to_vec).collect());
        }
        let mut scores = Vec::with_capacity(rows.len());
        let mut scratch = RowScratch::default();
        for values in rows {
            scores.push(self.predict_vector_features_with(values, &mut scratch)?);
        }
        Ok(scores)
    }

    /// Reject a scalar call on a model with more than one output value.
    pub(crate) const fn require_scalar(&self) -> Result<(), ShapeError> {
        if self.dimension() == 1 {
            Ok(())
        } else {
            Err(ShapeError::ScalarOutput { dimension: self.dimension() })
        }
    }

    fn float_row<'values>(&self, values: &'values [f64]) -> Result<FloatRow<'values>, ShapeError> {
        self.check_float_row(values)?;
        Ok(FloatRow::new(values))
    }

    pub(crate) fn check_float_row(&self, values: &[f64]) -> Result<(), ShapeError> {
        check_length(values.len(), self.features().len())?;
        if let Some(index) = self.features().first_non_float() {
            return Err(ShapeError::FeatureType { index });
        }
        Ok(())
    }

    /// Validate a mixed row against the feature map without borrowing the row.
    pub(crate) fn check_feature_row(&self, values: &Features) -> Result<(), ShapeError> {
        check_length(values.len(), self.features().len())?;
        for (index, kind) in self.features().kinds().iter().enumerate() {
            let value = values.get(index).ok_or(ShapeError::FeatureType { index })?;
            let matches = matches!(
                (kind, value),
                (FeatureKind::Float(_), FeatureValue::Float(_))
                    | (FeatureKind::Category, FeatureValue::Category { .. })
                    | (FeatureKind::Text, FeatureValue::Text(_))
            );
            if !matches {
                return Err(ShapeError::FeatureType { index });
            }
        }
        Ok(())
    }

    fn fast_raw(&self, values: &[f64]) -> Result<Option<f64>, Error> {
        let Some(kernel) = &self.float_kernel else {
            return Ok(None);
        };
        kernel.with_bins(|bins| kernel.sum(values, self.leaves(), bins).map(Some))
    }

    fn fast_raw_features(&self, row: &impl Row) -> Result<Option<f64>, Error> {
        if self.text.is_some() {
            return Ok(None);
        }
        let Some(kernel) = &self.float_kernel else {
            return Ok(None);
        };
        kernel.with_bins(|bins| {
            kernel.fill_bins_features(row, bins)?;
            kernel.sum_bins(bins, self.leaves()).map(Some)
        })
    }

    fn fast_vector_features(&self, row: &impl Row, output: &mut [f64]) -> Result<bool, Error> {
        if self.text.is_some() {
            return Ok(false);
        }
        let Some(kernel) = &self.float_kernel else {
            return Ok(false);
        };
        kernel.with_bins(|bins| {
            kernel.fill_bins_features(row, bins)?;
            kernel.sum_vector(bins, self.leaves(), output)
        })?;
        Ok(true)
    }

    fn raw_features_for(
        &self,
        features: &Features,
        scratch: &mut RowScratch,
    ) -> Result<f64, Error> {
        let row = self.feature_row(features)?;
        self.raw_features(&row, scratch)
    }

    fn raw_features(&self, row: &impl Row, scratch: &mut RowScratch) -> Result<f64, Error> {
        if let Some(raw) = self.fast_raw_features(row)? {
            return Ok(raw);
        }
        let estimated = self.text_outputs_slice(row, &mut scratch.text)?;
        if let Some(kernel) = &self.quantized_row {
            let quantized = scratch.quantized.get_or_insert_with(QuantizedScratch::default);
            return kernel.sum_with(QuantizedInput::new(self, row, estimated), quantized);
        }
        let ctr = self.prepare_ctr(row, &mut scratch.ctr)?;
        let inputs = FeatureInputs { estimated, ctr };
        if self.feature_kernel.is_some() {
            let feature = scratch.feature.get_or_insert_with(FeatureScratch::default);
            if let Some(raw) = self.fast_raw_kernel(row, inputs, feature)? {
                return Ok(raw);
            }
        }
        let context = SplitContext { row, estimated, ctr };
        self.sum_trees(&context)
    }

    fn raw_vector_features(
        &self,
        row: &impl Row,
        output: &mut [f64],
        scratch: &mut RowScratch,
    ) -> Result<(), Error> {
        if self.fast_vector_features(row, output)? {
            return Ok(());
        }
        let estimated = self.text_outputs_slice(row, &mut scratch.text)?;
        if let Some(kernel) = &self.quantized_row {
            let quantized = scratch.quantized.get_or_insert_with(QuantizedScratch::default);
            let input = QuantizedInput::new(self, row, estimated);
            let call = QuantizedCall::new(input, output, quantized);
            return kernel.score_with(call);
        }
        let ctr = self.prepare_ctr(row, &mut scratch.ctr)?;
        let inputs = FeatureInputs { estimated, ctr };
        if let Some(kernel) = &self.feature_kernel {
            let feature = scratch.feature.get_or_insert_with(FeatureScratch::default);
            kernel.prepare(row, inputs, feature)?;
            kernel.sum_vector(feature, self.leaves(), output)?;
            return Ok(());
        }
        let context = SplitContext { row, estimated, ctr };
        self.sum_trees_vector(&context, output)
    }

    fn fast_raw_kernel(
        &self,
        row: &impl Row,
        inputs: FeatureInputs<'_>,
        scratch: &mut FeatureScratch,
    ) -> Result<Option<f64>, Error> {
        let Some(kernel) = &self.feature_kernel else {
            return Ok(None);
        };
        kernel.prepare(row, inputs, scratch)?;
        Ok(Some(kernel.sum(scratch, self.leaves())?))
    }

    /// Fill `output` with the tree sum of a float row, using the pre-binarized
    /// kernel when it applies. Returns `false` when the generic kernel must run.
    fn fast_raw_vector(&self, values: &[f64], output: &mut [f64]) -> Result<bool, Error> {
        let Some(kernel) = &self.float_kernel else {
            return Ok(false);
        };
        kernel.with_bins(|bins| {
            kernel.fill_bins(values, bins)?;
            kernel.sum_vector(bins, self.leaves(), output)
        })?;
        Ok(true)
    }

    fn feature_row<'values>(
        &self,
        values: &'values Features,
    ) -> Result<FeatureRow<'values>, ShapeError> {
        self.check_feature_row(values)?;
        Ok(FeatureRow::new(values))
    }

    pub(crate) fn text_outputs(&self, row: &impl Row, output: &mut Vec<f32>) -> Result<(), Error> {
        output.clear();
        let Some(text) = &self.text else {
            return Ok(());
        };
        output.resize(text.total_outputs(), 0.0_f32);
        text.compute(row, output.as_mut_slice())
    }

    fn text_outputs_slice<'outputs>(
        &self,
        row: &impl Row,
        scratch: &'outputs mut Option<TextOutputs>,
    ) -> Result<&'outputs [f32], Error> {
        let Some(text) = &self.text else {
            return Ok(&[]);
        };
        let scratch = scratch.get_or_insert_with(TextOutputs::new);
        scratch.compute(text, row)
    }

    #[cold]
    #[inline(never)]
    fn predict_slow(&self, row: FloatRow<'_>) -> Result<f64, Error> {
        let mut ctr_scratch = None;
        let ctr = self.prepare_ctr(&row, &mut ctr_scratch)?;
        let context = SplitContext { row: &row, estimated: &[], ctr };
        let raw = self.sum_trees(&context)?;
        Ok(self.scale_and_bias().apply(raw))
    }

    #[cold]
    #[inline(never)]
    fn verdict_slow(&self, row: FloatRow<'_>) -> Result<Verdict, Error> {
        let mut ctr_scratch = None;
        let ctr = self.prepare_ctr(&row, &mut ctr_scratch)?;
        let context = SplitContext { row: &row, estimated: &[], ctr };
        self.verdict_for(&context)
    }

    #[cold]
    #[inline(never)]
    fn sum_vector_slow(&self, row: FloatRow<'_>, output: &mut [f64]) -> Result<(), Error> {
        let mut ctr_scratch = None;
        let ctr = self.prepare_ctr(&row, &mut ctr_scratch)?;
        let context = SplitContext { row: &row, estimated: &[], ctr };
        self.sum_trees_vector(&context, output)
    }

    fn prepare_ctr<'scratch>(
        &self,
        row: &impl Row,
        scratch: &'scratch mut Option<CtrScratch>,
    ) -> Result<Option<&'scratch CtrScratch>, Error> {
        let Some(kernel) = &self.ctr_kernel else {
            return Ok(None);
        };
        let scratch = scratch.get_or_insert_with(CtrScratch::default);
        kernel.prepare(self, row, scratch)?;
        Ok(Some(scratch))
    }

    fn verdict_for<R: Row>(&self, context: &SplitContext<'_, R>) -> Result<Verdict, Error> {
        let raw = self.sum_trees(context)?;
        let approx = self.scale_and_bias().apply(raw);
        Ok(Verdict::new(approx, self.loss().probability(approx)))
    }

    fn sum_trees<R: Row>(&self, context: &SplitContext<'_, R>) -> Result<f64, Error> {
        let leaves = self.leaves();
        let mut raw = 0.0_f64;
        for (tree_index, tree) in self.tree_slices().iter().enumerate() {
            let index = self.leaf_index(tree, context)?;
            let tree_leaves = leaves.tree(tree_index).ok_or(FormatError::TreeShape)?;
            let leaf = tree_leaves.get(index).copied().ok_or(FormatError::TreeShape)?;
            raw += leaf;
        }
        Ok(raw)
    }

    fn sum_trees_vector<R: Row>(
        &self,
        context: &SplitContext<'_, R>,
        output: &mut [f64],
    ) -> Result<(), Error> {
        if output.len() != self.dimension() {
            return Err(FormatError::TreeShape.into());
        }
        let leaves = self.leaves();
        for (tree_index, tree) in self.tree_slices().iter().enumerate() {
            let index = self.leaf_index(tree, context)?;
            let start = index.checked_mul(self.dimension()).ok_or(FormatError::TreeShape)?;
            let end = start.checked_add(self.dimension()).ok_or(FormatError::TreeShape)?;
            let tree_leaves = leaves.tree(tree_index).ok_or(FormatError::TreeShape)?;
            let values = tree_leaves.get(start..end).ok_or(FormatError::TreeShape)?;
            for (slot, value) in output.iter_mut().zip(values) {
                *slot += *value;
            }
        }
        Ok(())
    }

    fn leaf_indexes_for<R: Row>(&self, context: &SplitContext<'_, R>) -> Result<Vec<usize>, Error> {
        let mut indexes = Vec::with_capacity(self.trees());
        for tree in self.tree_slices() {
            indexes.push(self.leaf_index(tree, context)?);
        }
        Ok(indexes)
    }

    /// Select the leaf of one tree. Both readers validate every split at load,
    /// so a missing feature or table here is a model defect, not caller input;
    /// it is still a typed error rather than a silent branch.
    fn leaf_index<R: Row>(
        &self,
        tree: &TreeLayout,
        context: &SplitContext<'_, R>,
    ) -> Result<usize, Error> {
        let mut index = 0_usize;
        for (position, split) in tree.splits().iter().enumerate() {
            let right = match split {
                Split::Float { feature, border, nan_mode } => {
                    let value = context.row.float(*feature)?;
                    float_goes_right(value, *nan_mode, *border)?
                }
                Split::OneHot { feature, value } => context.row.category(*feature)? == *value,
                Split::Ctr { feature, border } => self.ctr_split(*feature, *border, context)?,
                Split::Estimated { feature, border } => {
                    self.estimated_split(*feature, *border, context.estimated)?
                }
            };
            if right {
                index |= 1_usize << position;
            }
        }
        Ok(index)
    }

    fn estimated_split(
        &self,
        feature: u32,
        border: crate::types::Border,
        estimated: &[f32],
    ) -> Result<bool, Error> {
        let feature_index = usize::try_from(feature).map_err(|_error| FormatError::TreeShape)?;
        let slot = *self.estimated.get(feature_index).ok_or(FormatError::TreeShape)?;
        let value = *estimated.get(slot).ok_or(FormatError::TreeShape)?;
        Ok(value > border.get())
    }

    fn ctr_split<R: Row>(
        &self,
        feature: u32,
        border: crate::types::Border,
        context: &SplitContext<'_, R>,
    ) -> Result<bool, Error> {
        let feature_index = usize::try_from(feature).map_err(|_error| FormatError::TreeShape)?;
        if let (Some(kernel), Some(scratch)) = (&self.ctr_kernel, context.ctr) {
            if let Some(value) = kernel.value(feature_index, scratch) {
                return Ok(value > border.get());
            }
        }
        let ctr = self.ctr_feature(feature_index)?;
        let table = self.ctr_table(ctr.table)?;
        let value = ctr.evaluate(table, context.row)?;
        Ok(value > border.get())
    }
}

/// One row and its derived values while a tree split is selected.
struct SplitContext<'row, R: Row> {
    row: &'row R,
    estimated: &'row [f32],
    ctr: Option<&'row CtrScratch>,
}

const fn check_length(actual: usize, expected: usize) -> Result<(), ShapeError> {
    if actual == expected { Ok(()) } else { Err(ShapeError::WrongLength { expected, actual }) }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::assertions_on_result_states,
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use super::Model;
    use crate::ctr::{CtrFeature, CtrTable, CtrType, CtrValues, Projection};
    use crate::error::{FormatError, ShapeError};
    use crate::features::Features;
    use crate::loss::Loss;
    use crate::model::{FeatureMap, ModelParts, ObliviousTree, ScaleAndBias, Split};
    use crate::text::TextModel;
    use crate::types::{Border, FeatureIndex, FeatureKind, NanMode};

    fn border(value: f64) -> Border {
        Border::new(value).expect("test borders are finite")
    }

    fn feature(value: usize) -> FeatureIndex {
        FeatureIndex::new(value).expect("test feature indices are in range")
    }

    fn split(feature_index: usize, border_value: f64, mode: NanMode) -> Split {
        Split::float(feature(feature_index), border(border_value), mode)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "a fixture builder is clearer than a seven-field struct in a test"
    )]
    fn model_with(
        splits: Vec<Split>,
        leaves: Vec<f64>,
        feature_count: usize,
        mode: NanMode,
        scale: f64,
        bias: f64,
        loss: Loss,
    ) -> Model {
        let tree = ObliviousTree::new(splits, leaves).expect("test tree is valid");
        let features = FeatureMap::new(vec![(FeatureKind::Float(mode), None); feature_count]);
        let scale_and_bias = ScaleAndBias::new(scale, bias).expect("test scale is finite");
        Model::new(ModelParts {
            trees: vec![tree],
            features,
            scale_and_bias,
            loss,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    fn two_level(mode: NanMode) -> Model {
        let splits = vec![split(0, 0.5, mode), split(1, 1.5, mode)];
        model_with(splits, vec![10.0, 11.0, 12.0, 13.0], 2, mode, 1.0, 0.0, Loss::Rmse)
    }

    fn categorical(features: Vec<FeatureKind>) -> Model {
        let tree = ObliviousTree::new(vec![], vec![1.0]).expect("tree is valid");
        Model::new(ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(features.into_iter().map(|kind| (kind, None)).collect()),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Logloss,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    /// One depth-one tree with leaf-major blocks: leaf 0 is `[1, 2, 3]` and leaf
    /// 1 is `[10, 20, 30]`, truncated to `dimension`.
    fn multiclass(dimension: usize, loss: Loss) -> Model {
        let leaves = [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]
            .into_iter()
            .flat_map(|block| block.into_iter().take(dimension))
            .collect();
        let tree =
            ObliviousTree::with_dimension(vec![split(0, 0.5, NanMode::Min)], leaves, dimension)
                .expect("tree is valid");
        Model::new(ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(vec![(FeatureKind::Float(NanMode::Min), None)]),
            scale_and_bias: ScaleAndBias::with_bias(2.0, vec![0.5; dimension])
                .expect("scale is finite"),
            loss,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    #[test]
    fn a_multiclass_vector_uses_the_leaf_major_layout_and_scale_bias() {
        let model = multiclass(3, Loss::MultiClass);
        assert_eq!(model.dimension(), 3);
        assert_eq!(model.bias().values(), &[0.5, 0.5, 0.5]);
        assert_eq!(model.predict_vector(&[0.0]).expect("row is valid"), vec![2.5, 4.5, 6.5]);
        assert_eq!(model.predict_vector(&[1.0]).expect("row is valid"), vec![20.5, 40.5, 60.5]);
        let verdict = model.verdict_vector(&[0.0]).expect("row is valid");
        assert_eq!(verdict.raw(), &[2.5, 4.5, 6.5]);
        let probability = verdict.probability().expect("MultiClass has a probability");
        assert!((probability.iter().sum::<f64>() - 1.0).abs() < 1.0e-15);
        assert_eq!(verdict.argmax().map(crate::OutputIndex::get), Some(2));
    }

    #[test]
    fn a_one_vs_all_model_uses_a_per_class_sigmoid() {
        let model = multiclass(3, Loss::MultiClassOneVsAll);
        let verdict = model.verdict_vector(&[0.0]).expect("row is valid");
        let probability = verdict.probability().expect("probability is defined");
        for (raw, class_probability) in verdict.raw().iter().zip(probability) {
            assert!((crate::loss::sigmoid(*raw) - class_probability).abs() < f64::EPSILON);
        }
        assert!(
            probability.iter().sum::<f64>() > 1.0,
            "one-vs-all probabilities do not sum to one"
        );
    }

    #[test]
    fn a_scalar_call_on_a_multiclass_model_is_a_shape_error() {
        let model = multiclass(3, Loss::MultiClass);
        assert!(matches!(
            model.predict(&[0.0]),
            Err(crate::Error::Shape(ShapeError::ScalarOutput { dimension: 3 }))
        ));
        assert!(matches!(
            model.verdict(&[0.0]),
            Err(crate::Error::Shape(ShapeError::ScalarOutput { dimension: 3 }))
        ));
        assert!(model.predict_many(&[&[0.0]]).is_err());
        assert!(model.predict_features(&Features::new().float(0.0)).is_err());
    }

    #[test]
    fn the_vector_fast_path_matches_the_generic_kernel_bit_for_bit() {
        let mut model = multiclass(3, Loss::MultiClass);
        assert!(model.float_kernel.is_some(), "the fixture is a float model");
        let fast = model.predict_vector(&[1.0]).expect("fast score");
        model.float_kernel = None;
        let generic = model.predict_vector(&[1.0]).expect("generic score");
        assert_eq!(fast, generic);
    }

    #[test]
    fn a_vector_loss_requires_a_vector_prediction() {
        let tree = ObliviousTree::with_dimension(
            vec![split(0, 0.5, NanMode::Min)],
            vec![1.0, 2.0, 3.0, 4.0],
            2,
        )
        .expect("tree is valid");
        let parts = ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(vec![(FeatureKind::Float(NanMode::Min), None)]),
            scale_and_bias: ScaleAndBias::with_bias(1.0, vec![0.0, 0.0]).expect("scale is finite"),
            loss: Loss::Logloss,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        };
        assert!(matches!(
            Model::new(parts),
            Err(crate::Error::Unsupported(crate::UnsupportedError::Loss))
        ));
    }

    #[test]
    fn a_vector_verdict_takes_the_first_maximum() {
        let verdict = crate::VectorVerdict::new(vec![1.0, 3.0, 3.0], None);
        assert_eq!(verdict.argmax().map(crate::OutputIndex::get), Some(1));
        assert!(!verdict.is_empty());
        assert_eq!(verdict.len(), 3);
        assert_eq!(crate::VectorVerdict::new(Vec::new(), None).argmax(), None);
    }

    #[test]
    fn a_depth_zero_tree_returns_its_leaf_with_scale_and_bias() {
        let model = model_with(vec![], vec![2.0], 0, NanMode::Min, 3.0, 1.0, Loss::Rmse);
        assert_eq!(model.predict(&[]).expect("row is empty"), 7.0);
        let verdict = model.verdict(&[]).expect("row is empty");
        assert_eq!(verdict.raw(), 7.0);
        assert_eq!(verdict.probability(), None);
    }

    #[test]
    fn split_i_owns_bit_i() {
        let model = two_level(NanMode::Min);
        assert_eq!(model.predict(&[0.0, 0.0]).expect("row is valid"), 10.0);
        assert_eq!(model.predict(&[1.0, 0.0]).expect("row is valid"), 11.0);
        assert_eq!(model.predict(&[0.0, 2.0]).expect("row is valid"), 12.0);
        assert_eq!(model.predict(&[1.0, 2.0]).expect("row is valid"), 13.0);
    }

    #[test]
    fn the_comparison_is_strict() {
        let model = two_level(NanMode::Min);
        assert_eq!(model.predict(&[0.5, 0.0]).expect("row is valid"), 10.0);
        let next = f32::from_bits(0.5_f32.to_bits() + 1);
        assert_eq!(model.predict(&[f64::from(next), 0.0]).expect("row is valid"), 11.0);
    }

    #[test]
    fn the_comparison_happens_after_narrowing_to_f32() {
        let mut model = two_level(NanMode::Min);
        let next = f32::from_bits(0.5_f32.to_bits() + 1);
        let midpoint = f64::from(next).midpoint(0.5);
        assert_ne!(midpoint.to_bits(), 0.5_f64.to_bits(), "the probe must differ from the border");
        assert_eq!(model.predict(&[midpoint, 0.0]).expect("row is valid"), 10.0);
        assert_eq!(model.leaf_indexes(&[midpoint, 0.0]).expect("row is valid"), [0]);
        model.float_kernel = None;
        assert_eq!(model.predict(&[midpoint, 0.0]).expect("row is valid"), 10.0);
    }

    #[test]
    fn nan_follows_the_feature_mode() {
        let min = two_level(NanMode::Min);
        assert_eq!(min.predict(&[f64::NAN, 0.0]).expect("row is valid"), 10.0);
        let max = two_level(NanMode::Max);
        assert_eq!(max.predict(&[f64::NAN, 0.0]).expect("row is valid"), 11.0);
        let forbidden = two_level(NanMode::Forbidden);
        let result = forbidden.predict(&[f64::NAN, 0.0]);
        assert!(matches!(result, Err(crate::Error::Shape(ShapeError::NanForbidden))));
    }

    #[test]
    fn a_wrong_row_length_is_a_shape_error() {
        let model = two_level(NanMode::Min);
        assert!(matches!(
            model.predict(&[0.0]),
            Err(crate::Error::Shape(ShapeError::WrongLength { expected: 2, actual: 1 }))
        ));
    }

    #[test]
    fn leaf_indexes_are_in_model_order() {
        let model = two_level(NanMode::Min);
        assert_eq!(model.leaf_indexes(&[1.0, 2.0]).expect("row is valid"), vec![3]);
        assert_eq!(model.leaf_indexes(&[0.0, 0.0]).expect("row is valid"), vec![0]);
    }

    #[test]
    fn predict_many_agrees_with_predict_bit_for_bit() {
        let model = two_level(NanMode::Min);
        let first = [0.0, 0.0];
        let second = [1.0, 2.0];
        let rows: [&[f64]; 2] = [&first, &second];
        let batch = model.predict_many(&rows).expect("rows are valid");
        for (index, row) in rows.iter().enumerate() {
            let single = model.predict(row).expect("row is valid");
            let batched = batch.get(index).copied().expect("batch keeps one score per row");
            assert_eq!(single.to_bits(), batched.to_bits());
        }
    }

    #[test]
    fn a_classification_loss_exposes_a_probability() {
        let model = model_with(vec![], vec![0.0], 0, NanMode::Min, 1.0, 0.0, Loss::Logloss);
        let verdict = model.verdict(&[]).expect("row is empty");
        assert_eq!(verdict.probability(), Some(0.5));
    }

    #[test]
    fn an_inconsistent_tree_cannot_reach_the_leaf_sum() {
        let tree = ObliviousTree::new(vec![], vec![1.0]).expect("tree is valid");
        let model = Model::new(ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(Vec::new()),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid");
        assert_eq!(model.predict(&[]).expect("empty row is valid").to_bits(), 1.0_f64.to_bits());
        assert!(matches!(
            ObliviousTree::new(vec![split(0, 0.0, NanMode::Min)], vec![]),
            Err(FormatError::TreeShape)
        ));
    }

    #[test]
    fn a_text_model_rejects_the_float_api() {
        let tree = ObliviousTree::new(vec![], vec![1.0]).expect("tree is valid");
        let text = TextModel::new(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            &[],
            &crate::limits::LoadOptions::default(),
        )
        .expect("empty text model is valid");
        let model = Model::new(ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(vec![(FeatureKind::Text, None)]),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Logloss,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: Some(text),
        })
        .expect("model is valid");
        assert!(matches!(
            model.predict(&[0.5]),
            Err(crate::Error::Shape(ShapeError::FeatureType { index: 0 }))
        ));
    }

    #[test]
    fn a_float_row_is_rejected_for_a_categorical_model() {
        let model = categorical(vec![FeatureKind::Category]);
        assert!(matches!(
            model.predict(&[0.0]),
            Err(crate::Error::Shape(ShapeError::FeatureType { index: 0 }))
        ));
    }

    #[test]
    fn a_feature_row_must_match_the_kind_at_every_position() {
        let model = categorical(vec![FeatureKind::Float(NanMode::Min), FeatureKind::Category]);
        let good = Features::new().float(1.0).cat("a");
        assert!(model.predict_features(&good).is_ok());
        let swapped = Features::new().cat("a").float(1.0);
        assert!(matches!(
            model.predict_features(&swapped),
            Err(crate::Error::Shape(ShapeError::FeatureType { index: 0 }))
        ));
        let short = Features::new().float(1.0);
        assert!(matches!(
            model.predict_features(&short),
            Err(crate::Error::Shape(ShapeError::WrongLength { expected: 2, actual: 1 }))
        ));
    }

    fn ctr_model() -> Model {
        let ctr = CtrFeature {
            table: 0,
            ctr_type: CtrType::Borders,
            target_border: 0,
            prior_num: 0.0,
            prior_denom: 1.0,
            shift: 0.0,
            scale: 1.0,
            projection: Projection {
                cats: vec![feature(0)],
                floats: Vec::new(),
                one_hots: Vec::new(),
            },
        };
        let hash =
            crate::hash::combine(0, crate::hash::sign_extend(crate::hash::category_hash("a")));
        let table = CtrTable::new(
            vec![(hash, 0_u32)],
            CtrValues::History { counts: vec![0, 10], classes: 2 },
            0,
        )
        .expect("table is valid");
        let tree = ObliviousTree::new(vec![Split::ctr(0, border(0.5))], vec![1.0, 2.0])
            .expect("tree is valid");
        Model::new(ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(vec![(FeatureKind::Category, None)]),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: vec![ctr],
            ctr_tables: vec![table],
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    #[test]
    fn a_ctr_split_uses_the_table_lookup() {
        let model = ctr_model();
        let hit = Features::new().cat("a");
        let miss = Features::new().cat("b");
        assert_eq!(model.predict_features(&hit).expect("row is valid"), 2.0);
        assert_eq!(model.predict_features(&miss).expect("row is valid"), 1.0);
        assert_eq!(model.leaf_indexes_features(&miss).expect("row is valid"), vec![0]);
        assert_eq!(model.leaf_indexes_features(&hit).expect("row is valid"), vec![1]);
    }
}
