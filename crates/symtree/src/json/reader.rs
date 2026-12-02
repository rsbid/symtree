//! CatBoost JSON export → validated in-memory model.
//!
//! The reader is a hostile-input surface. Every required key is checked, every
//! count is validated before its `Vec` is sized, duplicate flat feature
//! indices are rejected, and a split type or loss this reader does not support
//! is a typed error rather than a silent skip.

use crate::error::{Error, FormatError, UnsupportedError};
use crate::json::value::{Value, optional_field, parse, required_field};
use crate::limits::{MAX_DEPTH, MAX_FEATURES, MAX_TREES};
use crate::loss::Loss;
use crate::model::{FeatureMap, Model, ObliviousTree, ScaleAndBias, Split};
use crate::types::{Border, FeatureIndex, NanMode};

/// Read a CatBoost JSON export.
pub(crate) fn read(text: &str) -> Result<Model, Error> {
    let document = parse(text)?;
    let root = document.as_object()?;
    let features_info = required_field(root, "features_info")?.as_object()?;
    reject_unsupported_features(features_info)?;
    let float_features = parse_float_features(features_info)?;
    let loss = parse_loss(root)?;
    let scale_and_bias = parse_scale_and_bias(root)?;
    let trees = parse_trees(root, &float_features)?;
    let features = FeatureMap::new(float_features.iter().map(|feature| feature.mode).collect());
    Ok(Model::new(trees, features, scale_and_bias, loss))
}

/// A float feature's flat position and `NaN` behaviour.
#[derive(Debug, Clone, Copy)]
struct FloatFeatureMeta {
    flat: usize,
    mode: NanMode,
}

fn reject_unsupported_features(features_info: &[(String, Value)]) -> Result<(), Error> {
    for key in ["categorical_features", "text_features", "embedding_features"] {
        if let Some(value) = optional_field(features_info, key) {
            if !value.as_array()?.is_empty() {
                return Err(UnsupportedError::FeatureType.into());
            }
        }
    }
    if optional_field(features_info, "ctr_data").is_some() {
        return Err(UnsupportedError::CtrType.into());
    }
    Ok(())
}

fn parse_float_features(features_info: &[(String, Value)]) -> Result<Vec<FloatFeatureMeta>, Error> {
    let entries = required_field(features_info, "float_features")?.as_array()?;
    if entries.len() > MAX_FEATURES {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut features = Vec::with_capacity(entries.len());
    for entry in entries {
        let object = entry.as_object()?;
        let flat = required_field(object, "flat_feature_index")?.as_usize()?;
        if flat >= MAX_FEATURES {
            return Err(FormatError::LimitExceeded.into());
        }
        let treatment = required_field(object, "nan_value_treatment")?.as_str()?;
        let mode = parse_nan_mode(treatment)?;
        features.push(FloatFeatureMeta { flat, mode });
    }
    features.sort_unstable_by_key(|feature| feature.flat);
    reject_duplicate_or_gap(&features)?;
    Ok(features)
}

fn reject_duplicate_or_gap(features: &[FloatFeatureMeta]) -> Result<(), FormatError> {
    let mut previous: Option<usize> = None;
    for feature in features {
        if Some(feature.flat) == previous {
            return Err(FormatError::DuplicateKey);
        }
        previous = Some(feature.flat);
    }
    for (expected, feature) in features.iter().enumerate() {
        if expected != feature.flat {
            return Err(FormatError::MissingField);
        }
    }
    Ok(())
}

/// CatBoost records exactly three treatments (`AsIs`, `AsFalse`, `AsTrue`); `Forbidden` is a
/// training option and never reaches the model. An unknown name is unsupported, not guessed.
fn parse_nan_mode(treatment: &str) -> Result<NanMode, UnsupportedError> {
    match treatment {
        "AsIs" | "AsFalse" => Ok(NanMode::Min),
        "AsTrue" => Ok(NanMode::Max),
        _ => Err(UnsupportedError::FeatureType),
    }
}

fn parse_loss(root: &[(String, Value)]) -> Result<Loss, Error> {
    let Some(model_info) = optional_field(root, "model_info") else {
        return Ok(Loss::Unknown);
    };
    let model_info = model_info.as_object()?;
    let Some(params) = optional_field(model_info, "params") else {
        return Ok(Loss::Unknown);
    };
    loss_from_params(params.as_object()?)
}

/// Read the loss from a CatBoost params object.
///
/// The JSON export puts the same object under `model_info.params`; the `.cbm`
/// container stores it as the `params` metadata string. Keeping one parser
/// stops the two formats from drifting.
pub(crate) fn loss_from_params(params: &[(String, Value)]) -> Result<Loss, Error> {
    if let Some(loss_value) = optional_field(params, "loss_function") {
        let loss = loss_value.as_object()?;
        let name = required_field(loss, "type")?.as_str()?;
        return Ok(Loss::from_name(name)?);
    }
    if let Some(flat) = optional_field(params, "flat_params") {
        if let Some(name) = optional_field(flat.as_object()?, "loss_function") {
            return Ok(Loss::from_name(name.as_str()?)?);
        }
    }
    Ok(Loss::Unknown)
}

fn parse_scale_and_bias(root: &[(String, Value)]) -> Result<ScaleAndBias, Error> {
    let value = required_field(root, "scale_and_bias")?.as_array()?;
    let scale = value.first().ok_or(FormatError::UnexpectedType)?.as_f64()?;
    let bias = value.get(1).ok_or(FormatError::UnexpectedType)?;
    let bias = match bias {
        Value::Number { value: number, .. } => *number,
        Value::Array(values) => {
            if values.len() != 1 {
                return Err(UnsupportedError::Loss.into());
            }
            values.first().ok_or(FormatError::UnexpectedType)?.as_f64()?
        }
        Value::Null | Value::Bool(_) | Value::String(_) | Value::Object(_) => {
            return Err(FormatError::UnexpectedType.into());
        }
    };
    Ok(ScaleAndBias::new(scale, bias)?)
}

fn parse_trees(
    root: &[(String, Value)],
    float_features: &[FloatFeatureMeta],
) -> Result<Vec<ObliviousTree>, Error> {
    let entries = required_field(root, "oblivious_trees")?.as_array()?;
    if entries.len() > MAX_TREES {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut trees = Vec::with_capacity(entries.len());
    for entry in entries {
        trees.push(parse_tree(entry, float_features)?);
    }
    Ok(trees)
}

fn parse_tree(value: &Value, float_features: &[FloatFeatureMeta]) -> Result<ObliviousTree, Error> {
    let object = value.as_object()?;
    let split_entries = required_field(object, "splits")?.as_array()?;
    let depth = split_entries.len();
    if depth > MAX_DEPTH {
        return Err(FormatError::LimitExceeded.into());
    }
    let leaf_values = required_field(object, "leaf_values")?.as_array()?;
    let expected = 1_usize << depth;
    if leaf_values.len() != expected {
        return Err(FormatError::TreeShape.into());
    }
    let splits = parse_splits(split_entries, float_features)?;
    let leaves = parse_leaves(leaf_values)?;
    Ok(ObliviousTree::new(splits, leaves)?)
}

fn parse_splits(
    entries: &[Value],
    float_features: &[FloatFeatureMeta],
) -> Result<Vec<Split>, Error> {
    let mut splits = Vec::with_capacity(entries.len());
    for entry in entries {
        let object = entry.as_object()?;
        let split_type = required_field(object, "split_type")?.as_str()?;
        if split_type != "FloatFeature" {
            return Err(UnsupportedError::FeatureType.into());
        }
        let float_index = required_field(object, "float_feature_index")?.as_usize()?;
        let meta = float_features.get(float_index).copied().ok_or(FormatError::TreeShape)?;
        let border = Border::new(required_field(object, "border")?.as_f64()?)?;
        let feature = FeatureIndex::new(meta.flat)?;
        splits.push(Split::new(feature, border, meta.mode));
    }
    Ok(splits)
}

fn parse_leaves(entries: &[Value]) -> Result<Vec<f64>, FormatError> {
    let mut leaves = Vec::with_capacity(entries.len());
    for entry in entries {
        let value = entry.as_f64()?;
        if !value.is_finite() {
            return Err(FormatError::NonFiniteValue);
        }
        leaves.push(value);
    }
    Ok(leaves)
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use super::read;
    use crate::error::{Error, FormatError, UnsupportedError};
    use crate::loss::Loss;
    use crate::types::NanMode;

    const MINIMAL: &str = r#"{
        "features_info": {
            "float_features": [
                {"flat_feature_index": 0, "nan_value_treatment": "AsIs"}
            ]
        },
        "model_info": {"params": {"loss_function": {"type": "Logloss"}}},
        "oblivious_trees": [
            {
                "splits": [
                    {"split_type": "FloatFeature", "float_feature_index": 0, "border": 0.5}
                ],
                "leaf_values": [-1.0, 1.0]
            }
        ],
        "scale_and_bias": [1, [0]]
    }"#;

    fn model(text: &str) -> crate::Model {
        read(text).expect("test model is valid")
    }

    #[test]
    fn reads_a_float_model() {
        let model = model(MINIMAL);
        assert_eq!(model.trees(), 1);
        assert_eq!(model.features().len(), 1);
        assert_eq!(model.features().nan_modes(), &[NanMode::Min]);
        assert_eq!(model.loss(), Loss::Logloss);
        assert_eq!(model.predict(&[0.0]).expect("row is valid"), -1.0);
        assert_eq!(model.predict(&[1.0]).expect("row is valid"), 1.0);
        assert!(model.verdict(&[1.0]).expect("row is valid").probability().is_some());
    }

    #[test]
    fn a_missing_required_key_is_reported() {
        let text = MINIMAL.replace("\"features_info\"", "\"other\"");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::MissingField))));
        let other = MINIMAL.replace("\"flat_feature_index\": 0,", "");
        assert!(matches!(read(&other), Err(Error::Format(FormatError::MissingField))));
    }

    #[test]
    fn a_duplicate_flat_feature_index_is_rejected() {
        let text = MINIMAL.replace(
            r#"{"flat_feature_index": 0, "nan_value_treatment": "AsIs"}"#,
            r#"{"flat_feature_index": 0, "nan_value_treatment": "AsIs"},
               {"flat_feature_index": 0, "nan_value_treatment": "AsIs"}"#,
        );
        assert!(matches!(read(&text), Err(Error::Format(FormatError::DuplicateKey))));
    }

    #[test]
    fn a_non_float_split_is_unsupported() {
        let text = MINIMAL.replace("\"FloatFeature\"", "\"OneHotFeature\"");
        assert!(matches!(read(&text), Err(Error::Unsupported(UnsupportedError::FeatureType))));
    }

    #[test]
    fn a_multiclass_loss_is_unsupported() {
        let text = MINIMAL.replace("\"Logloss\"", "\"MultiClass\"");
        assert!(matches!(read(&text), Err(Error::Unsupported(UnsupportedError::Loss))));
    }

    #[test]
    fn categorical_and_ctr_models_are_unsupported() {
        let text = MINIMAL.replace(
            "\"float_features\"",
            "\"categorical_features\": [{\"flat_feature_index\": 1}], \"float_features\"",
        );
        assert!(matches!(read(&text), Err(Error::Unsupported(UnsupportedError::FeatureType))));
        let other =
            MINIMAL.replace("\"float_features\"", "\"ctr_data\": \"AAAA\", \"float_features\"");
        assert!(matches!(read(&other), Err(Error::Unsupported(UnsupportedError::CtrType))));
    }

    #[test]
    fn an_inconsistent_tree_is_rejected() {
        let text = MINIMAL.replace("[-1.0, 1.0]", "[-1.0]");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn a_border_that_overflows_f32_is_rejected() {
        let text = MINIMAL.replace("0.5", "1e300");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::NonFiniteValue))));
    }

    #[test]
    fn a_multiclass_bias_vector_is_unsupported() {
        let text = MINIMAL.replace("[1, [0]]", "[1, [0, 0]]");
        assert!(matches!(read(&text), Err(Error::Unsupported(UnsupportedError::Loss))));
    }

    #[test]
    fn an_unknown_loss_has_no_probability() {
        let text = MINIMAL.replace("\"Logloss\"", "\"SomethingNew\"");
        let model = model(&text);
        assert_eq!(model.loss(), Loss::Unknown);
        assert!(model.verdict(&[0.0]).expect("row is valid").probability().is_none());
    }

    #[test]
    fn nan_treatment_selects_the_branch() {
        let max = MINIMAL.replace("\"AsIs\"", "\"AsTrue\"");
        assert_eq!(model(&max).predict(&[f64::NAN]).expect("row is valid"), 1.0);
        let unknown = MINIMAL.replace("\"AsIs\"", "\"Something\"");
        assert!(matches!(read(&unknown), Err(Error::Unsupported(UnsupportedError::FeatureType))));
    }

    #[test]
    fn a_treatment_that_is_not_in_the_model_format_is_unsupported() {
        // `Forbidden` is a training option; CatBoost writes only AsIs, AsFalse and AsTrue.
        let forbidden = MINIMAL.replace("\"AsIs\"", "\"Forbidden\"");
        assert!(matches!(read(&forbidden), Err(Error::Unsupported(UnsupportedError::FeatureType))));
    }

    #[test]
    fn flat_feature_indices_must_be_contiguous_from_zero() {
        let text = MINIMAL.replace("\"flat_feature_index\": 0", "\"flat_feature_index\": 1");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::MissingField))));
    }

    #[test]
    fn a_split_must_point_at_a_declared_float_feature() {
        let text = MINIMAL.replace("\"float_feature_index\": 0", "\"float_feature_index\": 4");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn a_model_that_is_not_an_object_is_rejected() {
        assert!(matches!(read("[]"), Err(Error::Format(FormatError::UnexpectedType))));
    }

    #[test]
    fn a_missing_loss_is_unknown_not_an_error() {
        let text = MINIMAL
            .replace(r#""model_info": {"params": {"loss_function": {"type": "Logloss"}}},"#, "");
        assert_eq!(model(&text).loss(), Loss::Unknown);
    }
}
