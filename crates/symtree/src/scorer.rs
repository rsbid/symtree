//! A reusable single-row scorer.
//!
//! [`Model`] keeps prediction allocation-free for small models, but a model
//! whose quantized plan exceeds the inline buffers needs a heap scratch. A
//! [`Scorer`] owns that scratch once and reuses it for every row, so a hot loop
//! over single rows does not allocate after the buffers reach their size.

use crate::error::Error;
use crate::features::Features;
use crate::model::{Model, VectorVerdict, Verdict};
use crate::predict::RowScratch;

impl Model {
    /// A reusable single-row scorer for this model.
    ///
    /// The scorer borrows the model and keeps its row-local scratch buffers.
    /// Predictions are identical to the corresponding [`Model`] single-row
    /// methods, bit for bit, including on models whose scratch grows beyond the
    /// inline capacity.
    ///
    /// # Errors
    ///
    /// This call cannot fail for a model built by a reader; a model whose
    /// scratch cannot be prepared reports [`Error::Format`] from a scoring
    /// method.
    pub fn scorer(&self) -> Result<Scorer<'_>, Error> {
        Ok(Scorer::new(self))
    }
}

/// A reusable single-row scorer with one set of scratch buffers.
///
/// ```
/// use symtree::{Features, Model};
///
/// # fn score(model: &Model, rows: &[Features]) -> Result<(), symtree::Error> {
/// let mut scorer = model.scorer()?;
/// for row in rows {
///     let prediction = scorer.predict_features(row)?;
///     let _ = prediction;
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Scorer<'model> {
    model: &'model Model,
    scratch: RowScratch,
}

impl<'model> Scorer<'model> {
    fn new(model: &'model Model) -> Self {
        Self { model, scratch: RowScratch::default() }
    }

    /// Score one float feature vector.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Model::predict`](crate::Model::predict).
    pub fn predict(&self, features: &[f64]) -> Result<f64, Error> {
        self.model.predict(features)
    }

    /// Score one float feature vector and expose the probability when the loss
    /// has a link function.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Model::verdict`](crate::Model::verdict).
    pub fn verdict(&self, features: &[f64]) -> Result<Verdict, Error> {
        self.model.verdict(features)
    }

    /// Score one mixed row that may contain floats, categories and text.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Model::predict_features`](crate::Model::predict_features).
    pub fn predict_features(&mut self, features: &Features) -> Result<f64, Error> {
        self.model.predict_features_with(features, &mut self.scratch)
    }

    /// Score one mixed row and expose the probability when the loss has a link
    /// function.
    ///
    /// # Errors
    ///
    /// Returns the same errors as
    /// [`Model::verdict_features`](crate::Model::verdict_features).
    pub fn verdict_features(&mut self, features: &Features) -> Result<Verdict, Error> {
        self.model.verdict_features_with(features, &mut self.scratch)
    }

    /// Score one float feature vector and return one raw value per output.
    ///
    /// # Errors
    ///
    /// Returns the same errors as
    /// [`Model::predict_vector`](crate::Model::predict_vector).
    pub fn predict_vector(&self, features: &[f64]) -> Result<Vec<f64>, Error> {
        self.model.predict_vector(features)
    }

    /// Score one float feature vector and expose the per-class probability for
    /// a multiclass loss.
    ///
    /// # Errors
    ///
    /// Returns the same errors as
    /// [`Model::verdict_vector`](crate::Model::verdict_vector).
    pub fn verdict_vector(&self, features: &[f64]) -> Result<VectorVerdict, Error> {
        self.model.verdict_vector(features)
    }

    /// Score one mixed row and return one raw value per output.
    ///
    /// # Errors
    ///
    /// Returns the same errors as
    /// [`Model::predict_vector_features`](crate::Model::predict_vector_features).
    pub fn predict_vector_features(&mut self, features: &Features) -> Result<Vec<f64>, Error> {
        self.model.predict_vector_features_with(features, &mut self.scratch)
    }

    /// Score one mixed row and expose the per-class probability for a
    /// multiclass loss.
    ///
    /// # Errors
    ///
    /// Returns the same errors as
    /// [`Model::verdict_vector_features`](crate::Model::verdict_vector_features),
    /// plus [`crate::FormatError::NonFiniteValue`] when softmax has no defined
    /// result.
    pub fn verdict_vector_features(&mut self, features: &Features) -> Result<VectorVerdict, Error> {
        self.model.verdict_vector_features_with(features, &mut self.scratch)
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use crate::error::{Error, ShapeError};
    use crate::features::Features;
    use crate::hash::category_hash;
    use crate::loss::Loss;
    use crate::model::{FeatureMap, Model, ModelParts, ObliviousTree, ScaleAndBias, Split};
    use crate::types::{FeatureIndex, FeatureKind};

    fn mixed_model(dimension: usize) -> Model {
        let feature = FeatureIndex::new(0).expect("feature index");
        let split = Split::one_hot(feature, category_hash("a"));
        let leaves = match dimension {
            1 => vec![1.0, 2.0],
            _ => vec![1.0, 2.0, 3.0, 4.0],
        };
        let tree =
            ObliviousTree::with_dimension(vec![split], leaves, dimension).expect("tree is valid");
        let scale_and_bias = if dimension == 1 {
            ScaleAndBias::new(1.0, 0.0).expect("scale is finite")
        } else {
            ScaleAndBias::with_bias(1.0, vec![0.0, 0.0]).expect("scale is finite")
        };
        let loss = if dimension == 1 { Loss::Rmse } else { Loss::MultiClassOneVsAll };
        Model::new(ModelParts {
            trees: vec![tree],
            features: FeatureMap::new(vec![(FeatureKind::Category, None)]),
            scale_and_bias,
            loss,
            ctr_features: Vec::new(),
            ctr_tables: Vec::new(),
            estimated: Vec::new(),
            text: None,
        })
        .expect("model is valid")
    }

    #[test]
    fn scorer_matches_the_model_single_row_methods() {
        let model = mixed_model(1);
        let mut scorer = model.scorer().expect("scorer");
        for value in ["a", "b", "unseen"] {
            let row = Features::new().cat(value);
            let expected_score = model.predict_features(&row).expect("model score");
            let actual_score = scorer.predict_features(&row).expect("scorer score");
            assert_eq!(actual_score.to_bits(), expected_score.to_bits(), "scalar score");
            let expected_verdict = model.verdict_features(&row).expect("model verdict");
            let actual_verdict = scorer.verdict_features(&row).expect("scorer verdict");
            assert_eq!(
                actual_verdict.raw().to_bits(),
                expected_verdict.raw().to_bits(),
                "scalar raw"
            );
            assert_eq!(
                actual_verdict.probability().map(f64::to_bits),
                expected_verdict.probability().map(f64::to_bits),
                "scalar probability"
            );
        }
    }

    #[test]
    fn scorer_reuses_the_vector_scratch_and_reports_the_same_errors() {
        let model = mixed_model(2);
        let mut scorer = model.scorer().expect("scorer");
        let row = Features::new().cat("a");
        for _ in 0..3 {
            let expected_vector = model.predict_vector_features(&row).expect("model vector");
            let actual_vector = scorer.predict_vector_features(&row).expect("scorer vector");
            assert_eq!(
                actual_vector.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                expected_vector.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                "vector score"
            );
            let expected_verdict = model.verdict_vector_features(&row).expect("model verdict");
            let actual_verdict = scorer.verdict_vector_features(&row).expect("scorer verdict");
            assert_eq!(
                actual_verdict.raw().iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                expected_verdict.raw().iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                "vector raw"
            );
            assert_eq!(
                actual_verdict.probability().map(|values| {
                    values.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
                }),
                expected_verdict.probability().map(|values| {
                    values.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
                }),
                "vector probability"
            );
        }
        let error = scorer.predict_features(&row).expect_err("scalar call on a vector model");
        assert!(matches!(error, Error::Shape(ShapeError::ScalarOutput { dimension: 2 })));
    }
}
