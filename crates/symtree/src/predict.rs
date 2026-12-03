//! The prediction kernel: leaf selection, tree sum and post-processing.
//!
//! The kernel is `f64` for the sum but compares features and borders as `f32`,
//! exactly like CatBoost. It borrows the model and the row and allocates
//! nothing.

use crate::error::{Error, FormatError, ShapeError};
use crate::features::{FeatureValue, Features};
use crate::float_kernel::STACK_BINS;
use crate::model::{Model, Split, TreeLayout, Verdict};
use crate::row::{FeatureRow, FloatRow, Row};
use crate::types::{FeatureKind, float_goes_right};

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
        let row = self.float_row(features)?;
        if let Some(raw) = self.fast_raw(features)? {
            return Ok(self.scale_and_bias().apply(raw));
        }
        Ok(self.verdict_for(&row, &[])?.raw())
    }

    /// Score one float feature vector and expose the probability when the loss
    /// has a link function.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`Model::predict`].
    pub fn verdict(&self, features: &[f64]) -> Result<Verdict, Error> {
        let row = self.float_row(features)?;
        if let Some(raw) = self.fast_raw(features)? {
            let approx = self.scale_and_bias().apply(raw);
            return Ok(Verdict::new(approx, self.loss().probability(approx)));
        }
        self.verdict_for(&row, &[])
    }

    /// Score many float rows with one output allocation.
    ///
    /// # Errors
    ///
    /// The row that fails is reported with the same shape errors as
    /// [`Model::predict`]; the rows before it have already been computed.
    pub fn predict_many(&self, rows: &[&[f64]]) -> Result<Vec<f64>, Error> {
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
        self.leaf_indexes_for(&row, &[])
    }

    /// Score one row that may mix floats and categories.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::WrongLength`] when the row length differs from the
    /// model, and [`ShapeError::FeatureType`] when a value is not the kind the
    /// model expects at that position.
    pub fn predict_features(&self, features: &Features) -> Result<f64, Error> {
        let row = self.feature_row(features)?;
        let mut estimated = Vec::new();
        self.text_outputs(&row, &mut estimated)?;
        Ok(self.verdict_for(&row, &estimated)?.raw())
    }

    /// Score one mixed row and expose the probability when the loss has a link
    /// function.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`Model::predict_features`].
    pub fn verdict_features(&self, features: &Features) -> Result<Verdict, Error> {
        let row = self.feature_row(features)?;
        let mut estimated = Vec::new();
        self.text_outputs(&row, &mut estimated)?;
        self.verdict_for(&row, &estimated)
    }

    /// Score many mixed rows with one output allocation.
    ///
    /// # Errors
    ///
    /// The row that fails is reported with the same shape errors as
    /// [`Model::predict_features`].
    pub fn predict_many_features(&self, rows: &[Features]) -> Result<Vec<f64>, Error> {
        let mut scores = Vec::with_capacity(rows.len());
        let mut estimated = Vec::new();
        for values in rows {
            let row = self.feature_row(values)?;
            self.text_outputs(&row, &mut estimated)?;
            scores.push(self.verdict_for(&row, &estimated)?.raw());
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
        let mut estimated = Vec::new();
        self.text_outputs(&row, &mut estimated)?;
        self.leaf_indexes_for(&row, &estimated)
    }

    fn float_row<'values>(&self, values: &'values [f64]) -> Result<FloatRow<'values>, ShapeError> {
        self.check_float_row(values)?;
        Ok(FloatRow::new(values))
    }

    fn check_float_row(&self, values: &[f64]) -> Result<(), ShapeError> {
        check_length(values.len(), self.features().len())?;
        if let Some(index) = self.features().first_non_float() {
            return Err(ShapeError::FeatureType { index });
        }
        Ok(())
    }

    fn fast_raw(&self, values: &[f64]) -> Result<Option<f64>, Error> {
        let Some(kernel) = &self.float_kernel else {
            return Ok(None);
        };
        if kernel.slot_count() > STACK_BINS {
            return Ok(None);
        }
        let mut bins = [0_u32; STACK_BINS];
        Ok(Some(kernel.sum(values, self.leaves(), &mut bins)?))
    }

    fn feature_row<'values>(
        &self,
        values: &'values Features,
    ) -> Result<FeatureRow<'values>, ShapeError> {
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
        Ok(FeatureRow::new(values))
    }

    fn text_outputs(&self, row: &impl Row, output: &mut Vec<f32>) -> Result<(), Error> {
        if let Some(text) = &self.text {
            text.compute(row, output)
        } else {
            output.clear();
            Ok(())
        }
    }

    fn verdict_for(&self, row: &impl Row, estimated: &[f32]) -> Result<Verdict, Error> {
        let raw = self.sum_trees(row, estimated)?;
        let approx = self.scale_and_bias().apply(raw);
        Ok(Verdict::new(approx, self.loss().probability(approx)))
    }

    fn sum_trees(&self, row: &impl Row, estimated: &[f32]) -> Result<f64, Error> {
        let leaves = self.leaves();
        let mut raw = 0.0_f64;
        for (tree_index, tree) in self.tree_slices().iter().enumerate() {
            let index = self.leaf_index(tree, row, estimated)?;
            let tree_leaves = leaves.tree(tree_index).ok_or(FormatError::TreeShape)?;
            let leaf = tree_leaves.get(index).copied().ok_or(FormatError::TreeShape)?;
            raw += leaf;
        }
        Ok(raw)
    }

    fn leaf_indexes_for(&self, row: &impl Row, estimated: &[f32]) -> Result<Vec<usize>, Error> {
        let mut indexes = Vec::with_capacity(self.trees());
        for tree in self.tree_slices() {
            indexes.push(self.leaf_index(tree, row, estimated)?);
        }
        Ok(indexes)
    }

    /// Select the leaf of one tree. Both readers validate every split at load,
    /// so a missing feature or table here is a model defect, not caller input;
    /// it is still a typed error rather than a silent branch.
    fn leaf_index(
        &self,
        tree: &TreeLayout,
        row: &impl Row,
        estimated: &[f32],
    ) -> Result<usize, Error> {
        let mut index = 0_usize;
        for (position, split) in tree.splits().iter().enumerate() {
            let right = match split {
                Split::Float { feature, border, nan_mode } => {
                    let value = row.float(*feature)?;
                    float_goes_right(value, *nan_mode, *border)?
                }
                Split::OneHot { feature, value } => row.category(*feature)? == *value,
                Split::Ctr { feature, border } => self.ctr_split(*feature, *border, row)?,
                Split::Estimated { feature, border } => {
                    self.estimated_split(*feature, *border, estimated)?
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

    fn ctr_split(
        &self,
        feature: u32,
        border: crate::types::Border,
        row: &impl Row,
    ) -> Result<bool, Error> {
        let feature_index = usize::try_from(feature).map_err(|_error| FormatError::TreeShape)?;
        let ctr = self.ctr_feature(feature_index)?;
        let table = self.ctr_table(ctr.table)?;
        let value = ctr.evaluate(table, row)?;
        Ok(value > border.get())
    }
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
        let features = FeatureMap::new(
            vec![FeatureKind::Float(mode); feature_count],
            vec![None; feature_count],
        )
        .expect("the feature map is consistent");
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
    }

    fn two_level(mode: NanMode) -> Model {
        let splits = vec![split(0, 0.5, mode), split(1, 1.5, mode)];
        model_with(splits, vec![10.0, 11.0, 12.0, 13.0], 2, mode, 1.0, 0.0, Loss::Rmse)
    }

    fn categorical(features: Vec<FeatureKind>) -> Model {
        let tree = ObliviousTree::new(vec![], vec![1.0]).expect("tree is valid");
        let names = vec![None; features.len()];
        Model::new(ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(features, names).expect("the feature map is consistent"),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Logloss,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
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
        let model = two_level(NanMode::Min);
        let next = f32::from_bits(0.5_f32.to_bits() + 1);
        let midpoint = f64::from(next).midpoint(0.5);
        assert_ne!(midpoint.to_bits(), 0.5_f64.to_bits(), "the probe must differ from the border");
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
            features: FeatureMap::new(Vec::new(), Vec::new())
                .expect("the feature map is consistent"),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        });
        assert_eq!(model.predict(&[]).expect("empty row is valid").to_bits(), 1.0_f64.to_bits());
        assert!(matches!(
            ObliviousTree::new(vec![split(0, 0.0, NanMode::Min)], vec![]),
            Err(FormatError::TreeShape)
        ));
    }

    #[test]
    fn a_text_model_rejects_the_float_api() {
        let tree = ObliviousTree::new(vec![], vec![1.0]).expect("tree is valid");
        let text = TextModel::new(Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), &[])
            .expect("empty text model is valid");
        let model = Model::new(ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(vec![FeatureKind::Text], vec![None])
                .expect("the feature map is consistent"),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Logloss,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: Some(text),
        });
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
            features: FeatureMap::new(vec![FeatureKind::Category], vec![None])
                .expect("the feature map is consistent"),
            scale_and_bias: ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            loss: Loss::Rmse,
            ctr_features: vec![ctr],
            ctr_tables: vec![table],
            estimated: Vec::new(),
            text: None,
        })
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
