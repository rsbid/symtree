//! The prediction kernel: leaf selection, tree sum and post-processing.
//!
//! The kernel is `f64` for the sum but compares features and borders as
//! `f32`, exactly like CatBoost. It borrows the model and the feature slice
//! and allocates nothing.

use crate::error::{Error, FormatError, ShapeError};
use crate::model::{Model, ObliviousTree, Verdict};
use crate::types::{Border, NanMode, narrow_to_f32};

impl Model {
    /// Score one feature vector.
    ///
    /// Features are in the model's flat feature order. The result is the raw
    /// value after `scale` and `bias`, before any link function.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::WrongLength`] when the row length differs from
    /// the length reported by [`Model::features`], and
    /// [`ShapeError::NanForbidden`] when a `NaN` reaches a feature whose mode
    /// is [`NanMode::Forbidden`].
    pub fn predict(&self, features: &[f64]) -> Result<f64, Error> {
        Ok(self.verdict(features)?.raw())
    }

    /// Score one feature vector and expose the probability when the loss has
    /// a link function.
    ///
    /// # Errors
    ///
    /// The same shape errors as [`Model::predict`].
    pub fn verdict(&self, features: &[f64]) -> Result<Verdict, Error> {
        let raw = self.sum_trees(features)?;
        let approx = self.scale_and_bias().apply(raw);
        Ok(Verdict::new(approx, self.loss().probability(approx)))
    }

    /// Score many rows with one output allocation.
    ///
    /// # Errors
    ///
    /// The row that fails is reported with the same shape errors as
    /// [`Model::predict`]; the rows before it have already been computed.
    pub fn predict_many(&self, rows: &[&[f64]]) -> Result<Vec<f64>, Error> {
        let mut scores = Vec::with_capacity(rows.len());
        for row in rows {
            scores.push(self.verdict(row)?.raw());
        }
        Ok(scores)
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
        check_length(features, self.features().len())?;
        let mut indexes = Vec::with_capacity(self.trees());
        for tree in self.tree_slices() {
            indexes.push(leaf_index(tree, features)?);
        }
        Ok(indexes)
    }

    fn sum_trees(&self, features: &[f64]) -> Result<f64, Error> {
        check_length(features, self.features().len())?;
        let mut raw = 0.0_f64;
        for tree in self.tree_slices() {
            let index = leaf_index(tree, features)?;
            let leaf = tree.leaf_values().get(index).copied().ok_or(FormatError::TreeShape)?;
            raw += leaf;
        }
        Ok(raw)
    }
}

const fn check_length(features: &[f64], expected: usize) -> Result<(), ShapeError> {
    if features.len() == expected {
        Ok(())
    } else {
        Err(ShapeError::WrongLength { expected, actual: features.len() })
    }
}

/// A split must point inside the feature map; both readers reject a model where it does not,
/// so a miss here is a model defect surfaced at predict time, not a caller mistake.
fn leaf_index(tree: &ObliviousTree, features: &[f64]) -> Result<usize, Error> {
    let mut index = 0_usize;
    for (position, split) in tree.splits().iter().enumerate() {
        let value = features.get(split.feature().get()).copied().ok_or(FormatError::TreeShape)?;
        if goes_right(value, split.nan_mode(), split.border())? {
            index |= 1_usize << position;
        }
    }
    Ok(index)
}

fn goes_right(value: f64, nan_mode: NanMode, border: Border) -> Result<bool, ShapeError> {
    if value.is_nan() {
        match nan_mode {
            NanMode::Min => Ok(false),
            NanMode::Max => Ok(true),
            NanMode::Forbidden => Err(ShapeError::NanForbidden),
        }
    } else {
        Ok(narrow_to_f32(value) > border.get())
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use super::Model;
    use crate::error::{FormatError, ShapeError};
    use crate::loss::Loss;
    use crate::model::{FeatureMap, ObliviousTree, ScaleAndBias, Split};
    use crate::types::{Border, FeatureIndex, NanMode};

    fn border(value: f64) -> Border {
        Border::new(value).expect("test borders are finite")
    }

    fn feature(value: usize) -> FeatureIndex {
        FeatureIndex::new(value).expect("test feature indices are in range")
    }

    fn split(feature_index: usize, border_value: f64, mode: NanMode) -> Split {
        Split::new(feature(feature_index), border(border_value), mode)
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
        let features = FeatureMap::new(vec![mode; feature_count]);
        let scale_and_bias = ScaleAndBias::new(scale, bias).expect("test scale is finite");
        Model::new(vec![tree], features, scale_and_bias, loss)
    }

    fn two_level(mode: NanMode) -> Model {
        let splits = vec![split(0, 0.5, mode), split(1, 1.5, mode)];
        model_with(splits, vec![10.0, 11.0, 12.0, 13.0], 2, mode, 1.0, 0.0, Loss::Rmse)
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
        // A value equal to the border belongs to the left branch: the comparison is `>`, not `>=`.
        assert_eq!(model.predict(&[0.5, 0.0]).expect("row is valid"), 10.0);
        let next = f32::from_bits(0.5_f32.to_bits() + 1);
        assert_eq!(model.predict(&[f64::from(next), 0.0]).expect("row is valid"), 11.0);
    }

    #[test]
    fn the_comparison_happens_after_narrowing_to_f32() {
        let model = two_level(NanMode::Min);
        // Exactly halfway between the border and its f32 successor: narrowing rounds to the
        // border, so CatBoost takes the left branch. Comparing in f64 would take the right.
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
        assert!(matches!(
            forbidden.predict(&[f64::NAN, 0.0]),
            Err(crate::Error::Shape(ShapeError::NanForbidden))
        ));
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
        let model = Model::new(
            vec![tree],
            FeatureMap::new(Vec::new()),
            ScaleAndBias::new(1.0, 0.0).expect("scale is finite"),
            Loss::Rmse,
        );
        assert_eq!(model.predict(&[]).expect("empty row is valid").to_bits(), 1.0_f64.to_bits());
        assert!(matches!(
            ObliviousTree::new(vec![split(0, 0.0, NanMode::Min)], vec![]),
            Err(FormatError::TreeShape)
        ));
    }
}
