//! Loss functions and the link from a raw prediction to a probability.
//!
//! CatBoost stores the loss name in the model metadata. A scalar loss applies a
//! sigmoid for classification and nothing for regression. A multiclass loss
//! produces one value per class: `MultiClass` is a softmax over the raw vector
//! and `MultiClassOneVsAll` and `MultiLogloss` use independent sigmoids, like the reference
//! `predict(..., prediction_type="Probability")`.

use crate::error::FormatError;

/// The CatBoost loss function recorded in the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Loss {
    /// Binary logloss; the probability is a sigmoid of the raw value.
    Logloss,
    /// Binary cross-entropy; the probability is a sigmoid of the raw value.
    CrossEntropy,
    /// Multiclass logloss; the probability is a softmax of the raw vector.
    MultiClass,
    /// One-vs-all multiclass logloss; the probability is a per-class sigmoid.
    MultiClassOneVsAll,
    /// Multi-label logloss; each target gets an independent sigmoid probability.
    MultiLogloss,
    /// Root mean squared error; the raw value is the prediction.
    Rmse,
    /// Mean absolute error; the raw value is the prediction.
    Mae,
    /// Quantile regression; the raw value is the prediction.
    Quantile,
    /// Mean absolute percentage error; the raw value is the prediction.
    Mape,
    /// A loss this crate does not specialise; the raw value is returned.
    Unknown,
}

impl Loss {
    /// The CatBoost name of the loss.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Logloss => "Logloss",
            Self::CrossEntropy => "CrossEntropy",
            Self::MultiClass => "MultiClass",
            Self::MultiClassOneVsAll => "MultiClassOneVsAll",
            Self::MultiLogloss => "MultiLogloss",
            Self::Rmse => "RMSE",
            Self::Mae => "MAE",
            Self::Quantile => "Quantile",
            Self::Mape => "MAPE",
            Self::Unknown => "Unknown",
        }
    }

    /// Resolve a CatBoost loss name, including parameter suffixes such as
    /// `Quantile:alpha=0.9`.
    pub(crate) fn from_name(name: &str) -> Self {
        let base = name.split_once(':').map_or(name, |(base, _suffix)| base);
        match base {
            "Logloss" | "LogLoss" => Self::Logloss,
            "CrossEntropy" => Self::CrossEntropy,
            "MultiClass" => Self::MultiClass,
            "MultiClassOneVsAll" => Self::MultiClassOneVsAll,
            "MultiLogloss" | "MultiLogLoss" => Self::MultiLogloss,
            "RMSE" | "Rmse" => Self::Rmse,
            "MAE" | "Mae" => Self::Mae,
            "Quantile" => Self::Quantile,
            "MAPE" | "Mape" => Self::Mape,
            _ => Self::Unknown,
        }
    }

    /// Whether the loss supports a vector of class or target probabilities.
    #[must_use]
    pub const fn is_multiclass(self) -> bool {
        matches!(self, Self::MultiClass | Self::MultiClassOneVsAll | Self::MultiLogloss)
    }

    /// Apply the scalar link function. `None` means "this loss has no scalar
    /// probability": regression and the vector losses.
    pub(crate) fn probability(self, raw: f64) -> Option<f64> {
        match self {
            Self::Logloss | Self::CrossEntropy => Some(sigmoid(raw)),
            Self::MultiClass
            | Self::MultiClassOneVsAll
            | Self::MultiLogloss
            | Self::Rmse
            | Self::Mae
            | Self::Quantile
            | Self::Mape
            | Self::Unknown => None,
        }
    }

    /// Apply the vector link function: one probability per output value.
    ///
    /// Binary classification yields one positive-class probability, matching
    /// the reference `prediction_type="Probability"`; a multiclass loss yields
    /// one probability per class. Regression and an unknown loss have no
    /// probability. Softmax can fail when the raw vector is not finite.
    pub(crate) fn vector_probability(self, raw: &[f64]) -> Result<Option<Vec<f64>>, FormatError> {
        match self {
            Self::Logloss | Self::CrossEntropy | Self::MultiClassOneVsAll | Self::MultiLogloss => {
                Ok(Some(raw.iter().map(|value| sigmoid(*value)).collect()))
            }
            Self::MultiClass => Ok(Some(softmax(raw)?)),
            Self::Rmse | Self::Mae | Self::Quantile | Self::Mape | Self::Unknown => Ok(None),
        }
    }
}

/// The logistic function, saturated at `±40` so `exp` never overflows.
pub(crate) fn sigmoid(value: f64) -> f64 {
    if value >= 40.0 {
        1.0
    } else if value <= -40.0 {
        0.0
    } else {
        1.0 / (1.0 + (-value).exp())
    }
}

/// The softmax of one raw prediction vector.
///
/// The maximum is subtracted before `exp`, so a large logit cannot overflow.
/// A vector whose values are all `-inf` has no defined distribution and is a
/// model error, not a silent `NaN`; `+inf` entries share the mass equally.
pub(crate) fn softmax(values: &[f64]) -> Result<Vec<f64>, FormatError> {
    if values.is_empty() || values.iter().any(|value| value.is_nan()) {
        return Err(FormatError::NonFiniteValue);
    }
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return Err(FormatError::NonFiniteValue);
    }
    let mut probabilities = Vec::with_capacity(values.len());
    let mut sum = 0.0_f64;
    for &value in values {
        let weight = if max == f64::INFINITY {
            if value == f64::INFINITY { 1.0_f64 } else { 0.0_f64 }
        } else {
            (value - max).exp()
        };
        sum += weight;
        probabilities.push(weight);
    }
    for probability in &mut probabilities {
        *probability /= sum;
    }
    Ok(probabilities)
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use super::{Loss, sigmoid, softmax};
    use crate::error::FormatError;

    #[test]
    fn loss_names_are_resolved() {
        assert_eq!(Loss::from_name("Logloss"), Loss::Logloss);
        assert_eq!(Loss::from_name("CrossEntropy"), Loss::CrossEntropy);
        assert_eq!(Loss::from_name("MultiClass"), Loss::MultiClass);
        assert_eq!(Loss::from_name("MultiLogloss"), Loss::MultiLogloss);
        assert_eq!(Loss::from_name("MultiLogLoss"), Loss::MultiLogloss);
        assert_eq!(Loss::from_name("MultiClassOneVsAll"), Loss::MultiClassOneVsAll);
        assert_eq!(Loss::from_name("RMSE"), Loss::Rmse);
        assert_eq!(Loss::from_name("Quantile:alpha=0.9"), Loss::Quantile);
        assert_eq!(Loss::from_name("MAPE"), Loss::Mape);
        assert_eq!(Loss::from_name("SomethingNew"), Loss::Unknown);
    }

    #[test]
    fn every_loss_has_a_name() {
        for loss in [
            Loss::Logloss,
            Loss::CrossEntropy,
            Loss::MultiClass,
            Loss::MultiClassOneVsAll,
            Loss::MultiLogloss,
            Loss::Rmse,
            Loss::Mae,
            Loss::Quantile,
            Loss::Mape,
            Loss::Unknown,
        ] {
            assert!(!loss.name().is_empty(), "{loss:?} has a name");
        }
        assert_eq!(Loss::MultiClassOneVsAll.name(), "MultiClassOneVsAll");
    }

    #[test]
    fn only_the_multiclass_losses_are_vector_losses() {
        assert!(Loss::MultiClass.is_multiclass());
        assert!(Loss::MultiClassOneVsAll.is_multiclass());
        assert!(Loss::MultiLogloss.is_multiclass());
        for loss in [
            Loss::Logloss,
            Loss::CrossEntropy,
            Loss::Rmse,
            Loss::Mae,
            Loss::Quantile,
            Loss::Mape,
            Loss::Unknown,
        ] {
            assert!(!loss.is_multiclass(), "{loss:?} is scalar");
        }
    }

    #[test]
    fn only_binary_classification_has_a_scalar_probability() {
        assert!(Loss::Logloss.probability(0.0).is_some());
        assert!(Loss::CrossEntropy.probability(0.0).is_some());
        assert!(Loss::MultiClass.probability(0.0).is_none());
        assert!(Loss::MultiClassOneVsAll.probability(0.0).is_none());
        assert!(Loss::MultiLogloss.probability(0.0).is_none());
        assert!(Loss::Rmse.probability(0.0).is_none());
        assert!(Loss::Mae.probability(0.0).is_none());
        assert!(Loss::Quantile.probability(0.0).is_none());
        assert!(Loss::Mape.probability(0.0).is_none());
        assert!(Loss::Unknown.probability(0.0).is_none());
    }

    #[test]
    fn classification_losses_have_a_vector_probability() {
        let raw = [0.5, -1.0, 2.0];
        let soft = Loss::MultiClass
            .vector_probability(&raw)
            .expect("finite values")
            .expect("MultiClass has a probability");
        assert!((soft.iter().sum::<f64>() - 1.0).abs() < 1.0e-15);
        let one_vs_all = Loss::MultiClassOneVsAll
            .vector_probability(&raw)
            .expect("sigmoid cannot fail")
            .expect("MultiClassOneVsAll has a probability");
        for (value, probability) in raw.iter().zip(&one_vs_all) {
            assert!((sigmoid(*value) - probability).abs() < f64::EPSILON);
        }
        let binary = Loss::Logloss
            .vector_probability(&[0.0])
            .expect("sigmoid cannot fail")
            .expect("Logloss has a probability");
        assert_eq!(binary, vec![0.5]);
        for loss in [Loss::Rmse, Loss::Mae, Loss::Quantile, Loss::Mape, Loss::Unknown] {
            assert!(
                loss.vector_probability(&raw).expect("no softmax is called").is_none(),
                "{loss:?} has no vector probability"
            );
        }
    }

    #[test]
    fn softmax_is_a_distribution_and_ignores_a_shift() {
        let values = [0.5, -1.0, 2.0];
        let probabilities = softmax(&values).expect("finite values have a softmax");
        let sum: f64 = probabilities.iter().sum();
        assert!((sum - 1.0).abs() < 1.0e-15, "softmax sums to one, got {sum}");
        assert!(probabilities.iter().all(|value| (0.0..=1.0).contains(value)));
        let shifted = softmax(&[100.5, 99.0, 102.0]).expect("a shifted vector is valid");
        for (left, right) in probabilities.iter().zip(&shifted) {
            assert!((left - right).abs() < 1.0e-12, "softmax is shift invariant");
        }
        let highest = probabilities
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index);
        assert_eq!(highest, Some(2), "the largest raw value has the largest probability");
    }

    #[test]
    fn softmax_handles_infinite_input_as_a_limit() {
        let positive = softmax(&[f64::INFINITY, 0.0]).expect("one infinite value is defined");
        assert_eq!(positive, vec![1.0, 0.0]);
        let shared = softmax(&[f64::INFINITY, f64::INFINITY]).expect("two infinite values share");
        assert_eq!(shared, vec![0.5, 0.5]);
        assert_eq!(
            softmax(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
            Err(FormatError::NonFiniteValue)
        );
        assert_eq!(softmax(&[]), Err(FormatError::NonFiniteValue));
    }

    #[test]
    fn sigmoid_saturates_at_forty() {
        assert_eq!(sigmoid(40.0), 1.0);
        assert_eq!(sigmoid(1.0e9), 1.0);
        assert_eq!(sigmoid(-40.0), 0.0);
        assert_eq!(sigmoid(-1.0e9), 0.0);
        assert_eq!(sigmoid(0.0), 0.5);
    }

    #[test]
    fn sigmoid_is_monotone() {
        let points = [-10.0, -1.0, -0.5, 0.0, 0.5, 1.0, 10.0];
        for pair in points.windows(2) {
            let left = pair.first().copied().expect("window has a first point");
            let right = pair.get(1).copied().expect("window has a second point");
            assert!(sigmoid(left) < sigmoid(right));
        }
    }

    #[test]
    fn sigmoid_stays_inside_the_unit_interval() {
        for value in [-100.0, -40.0, -1.0, 0.0, 1.0, 40.0, 100.0] {
            let probability = sigmoid(value);
            assert!((0.0..=1.0).contains(&probability));
        }
    }
}
