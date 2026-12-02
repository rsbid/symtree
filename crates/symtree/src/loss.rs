//! Loss functions and the link from a raw prediction to a probability.
//!
//! CatBoost stores the loss name in the model metadata. A scalar loss applies
//! a sigmoid for classification and nothing for regression. A multiclass loss
//! would produce a vector, which the current `predict`/`Verdict` shape cannot
//! represent, so it is rejected at load rather than truncated to one class.

use crate::error::UnsupportedError;

/// The CatBoost loss function recorded in the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Loss {
    /// Binary logloss; the probability is a sigmoid of the raw value.
    Logloss,
    /// Binary cross-entropy; the probability is a sigmoid of the raw value.
    CrossEntropy,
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
    /// Resolve a CatBoost loss name, including parameter suffixes such as
    /// `Quantile:alpha=0.9`.
    pub(crate) fn from_name(name: &str) -> Result<Self, UnsupportedError> {
        let base = name.split(':').next().unwrap_or(name);
        match base {
            "Logloss" | "LogLoss" => Ok(Self::Logloss),
            "CrossEntropy" => Ok(Self::CrossEntropy),
            "RMSE" | "Rmse" => Ok(Self::Rmse),
            "MAE" | "Mae" => Ok(Self::Mae),
            "Quantile" => Ok(Self::Quantile),
            "MAPE" | "Mape" => Ok(Self::Mape),
            "MultiClass" | "MultiClassOneVsAll" => Err(UnsupportedError::Loss),
            _ => Ok(Self::Unknown),
        }
    }

    /// Apply the link function. `None` means "this loss has no probability".
    pub(crate) fn probability(self, raw: f64) -> Option<f64> {
        match self {
            Self::Logloss | Self::CrossEntropy => Some(sigmoid(raw)),
            Self::Rmse | Self::Mae | Self::Quantile | Self::Mape | Self::Unknown => None,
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

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use super::{Loss, sigmoid};
    use crate::error::UnsupportedError;

    #[test]
    fn loss_names_are_resolved() {
        assert_eq!(Loss::from_name("Logloss"), Ok(Loss::Logloss));
        assert_eq!(Loss::from_name("CrossEntropy"), Ok(Loss::CrossEntropy));
        assert_eq!(Loss::from_name("RMSE"), Ok(Loss::Rmse));
        assert_eq!(Loss::from_name("Quantile:alpha=0.9"), Ok(Loss::Quantile));
        assert_eq!(Loss::from_name("MAPE"), Ok(Loss::Mape));
        assert_eq!(Loss::from_name("SomethingNew"), Ok(Loss::Unknown));
    }

    #[test]
    fn multiclass_is_unsupported() {
        assert_eq!(Loss::from_name("MultiClass"), Err(UnsupportedError::Loss));
        assert_eq!(Loss::from_name("MultiClassOneVsAll"), Err(UnsupportedError::Loss));
    }

    #[test]
    fn only_binary_classification_has_a_probability() {
        assert!(Loss::Logloss.probability(0.0).is_some());
        assert!(Loss::CrossEntropy.probability(0.0).is_some());
        assert!(Loss::Rmse.probability(0.0).is_none());
        assert!(Loss::Mae.probability(0.0).is_none());
        assert!(Loss::Quantile.probability(0.0).is_none());
        assert!(Loss::Mape.probability(0.0).is_none());
        assert!(Loss::Unknown.probability(0.0).is_none());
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
