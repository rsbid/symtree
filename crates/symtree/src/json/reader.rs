//! CatBoost JSON export → validated in-memory model.
//!
//! The reader is a hostile-input surface. Every required key is checked, every
//! count is validated before its `Vec` is sized, duplicate flat feature
//! indices are rejected, and a split, CTR or loss this reader does not support
//! is a typed error rather than a silent skip.

use crate::assemble::{
    self, CatSpec, CtrSpec, FeatureSpec, FloatSpec, OneHotSpec, RawForest, RawProjection, RawTree,
};
use crate::ctr::{CtrBaseKey, CtrTable, CtrType, CtrValues};
use crate::error::{Error, FormatError, UnsupportedError};
use crate::json::value::{Value, optional_field, parse_with_options, required_field};
use crate::limits::LoadOptions;
use crate::loss::Loss;
use crate::model::{Model, ModelFlatParts, ScaleAndBias, Split};
use crate::types::{Border, narrow_to_f32};

/// Read a CatBoost JSON export.
pub(crate) fn read(text: &str, options: &LoadOptions) -> Result<Model, Error> {
    let document = parse_with_options(text, options)?;
    let root = document.as_object()?;
    let model_info =
        optional_field(root, "model_info").map(Value::as_object).transpose()?.unwrap_or_default();
    let loss = parse_loss(model_info)?;
    let scale_and_bias = parse_scale_and_bias(root, options)?;
    let dimension = scale_and_bias.len();
    if dimension > options.max_approx_dimension() {
        return Err(FormatError::LimitExceeded.into());
    }
    if dimension > 1 {
        let params = optional_field(model_info, "class_params")
            .or_else(|| optional_field(model_info, "multiclass_params"));
        if let Some(params) = params {
            check_class_layout(params, dimension)?;
        }
    }
    let features_info = required_field(root, "features_info")?.as_object()?;
    reject_unsupported_features(features_info)?;
    let features = parse_features(features_info, options)?;
    let tables = parse_ctr_data(root, options)?;
    let layout = assemble::layout(&features, tables, None, options)?;
    let raw = parse_trees(root, &layout, dimension, options)?;
    let forest = assemble::build_trees(raw, &layout.bins, dimension)?;
    Model::from_flat(ModelFlatParts {
        trees: forest.trees,
        leaf_values: forest.leaves,
        features: layout.features,
        scale_and_bias,
        loss,
        ctr_features: layout.ctr_features,
        ctr_tables: layout.ctr_tables,
        estimated: Vec::new(),
        text: None,
        row_table_bytes: options.max_row_table_bytes(),
    })
}

/// Reject the feature kinds this crate deliberately does not read.
fn reject_unsupported_features(features_info: &[(String, Value)]) -> Result<(), Error> {
    for key in ["text_features", "embedding_features"] {
        if let Some(value) = optional_field(features_info, key) {
            if !value.as_array()?.is_empty() {
                return Err(UnsupportedError::FeatureType.into());
            }
        }
    }
    Ok(())
}

fn parse_features(
    features_info: &[(String, Value)],
    options: &LoadOptions,
) -> Result<FeatureSpec, Error> {
    let mut spec = FeatureSpec::default();
    if let Some(value) = optional_field(features_info, "float_features") {
        spec.floats = parse_float_features(value.as_array()?, options)?;
    }
    if let Some(value) = optional_field(features_info, "categorical_features") {
        let (cats, one_hots) = parse_cat_features(value.as_array()?, options)?;
        spec.cats = cats;
        spec.one_hots = one_hots;
    }
    if let Some(value) = optional_field(features_info, "ctrs") {
        spec.ctrs = parse_ctrs(value.as_array()?, options)?;
    }
    Ok(spec)
}

fn parse_float_features(entries: &[Value], options: &LoadOptions) -> Result<Vec<FloatSpec>, Error> {
    if entries.len() > options.max_features() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut features = Vec::with_capacity(entries.len());
    let mut total_borders = 0_usize;
    for entry in entries {
        let object = entry.as_object()?;
        let index = required_field(object, "feature_index")?.as_usize()?;
        let flat = required_field(object, "flat_feature_index")?.as_usize()?;
        if index >= options.max_features() || flat >= options.max_features() {
            return Err(FormatError::LimitExceeded.into());
        }
        let treatment = required_field(object, "nan_value_treatment")?.as_str()?;
        let mode = parse_nan_mode(treatment)?;
        let name = parse_feature_name(object)?;
        let borders = required_field(object, "borders")?.as_array()?;
        total_borders =
            total_borders.checked_add(borders.len()).ok_or(FormatError::LimitExceeded)?;
        if total_borders > options.max_borders() {
            return Err(FormatError::LimitExceeded.into());
        }
        let mut parsed = Vec::with_capacity(borders.len());
        for border in borders {
            parsed.push(Border::new(border.as_f64()?)?);
        }
        features.push(FloatSpec { index, flat, nan_mode: mode, name, borders: parsed });
    }
    Ok(features)
}

fn parse_feature_name(object: &[(String, Value)]) -> Result<Option<String>, FormatError> {
    let Some(value) = optional_field(object, "feature_id") else {
        return Ok(None);
    };
    let name = value.as_str()?;
    if name.is_empty() { Ok(None) } else { Ok(Some(name.to_owned())) }
}

fn parse_cat_features(
    entries: &[Value],
    options: &LoadOptions,
) -> Result<(Vec<CatSpec>, Vec<OneHotSpec>), Error> {
    if entries.len() > options.max_features() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut cats = Vec::with_capacity(entries.len());
    let mut one_hots = Vec::new();
    let mut total_values = 0_usize;
    for entry in entries {
        let object = entry.as_object()?;
        let index = required_field(object, "feature_index")?.as_usize()?;
        let flat = required_field(object, "flat_feature_index")?.as_usize()?;
        if index >= options.max_features() || flat >= options.max_features() {
            return Err(FormatError::LimitExceeded.into());
        }
        cats.push(CatSpec { index, flat, name: parse_feature_name(object)? });
        if let Some(values) = optional_field(object, "values") {
            let values = values.as_array()?;
            total_values =
                total_values.checked_add(values.len()).ok_or(FormatError::LimitExceeded)?;
            if total_values > options.max_categorical_values() {
                return Err(FormatError::LimitExceeded.into());
            }
            let mut hashes = Vec::with_capacity(values.len());
            for value in values {
                hashes.push(u32_bits(value.as_i32()?));
            }
            one_hots.push(OneHotSpec { cat_index: index, values: hashes });
        }
    }
    Ok((cats, one_hots))
}

/// Reinterpret the signed JSON value CatBoost writes as category hash bits.
const fn u32_bits(value: i32) -> u32 {
    u32::from_le_bytes(value.to_le_bytes())
}

fn parse_ctrs(entries: &[Value], options: &LoadOptions) -> Result<Vec<CtrSpec>, Error> {
    if entries.len() > options.max_ctr_features() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut ctrs = Vec::with_capacity(entries.len());
    let mut total_borders = 0_usize;
    for entry in entries {
        let object = entry.as_object()?;
        let projection = parse_projection(
            required_field(object, "elements")?.as_array()?,
            "combination_element",
        )?;
        let ctr_type = CtrType::from_name(required_field(object, "ctr_type")?.as_str()?)?;
        let target_border = required_field(object, "target_border_idx")?.as_usize()?;
        let prior_num = narrow_f32(required_field(object, "prior_numerator")?.as_f64()?)?;
        let prior_denom = narrow_f32(required_field(object, "prior_denomerator")?.as_f64()?)?;
        let shift = narrow_f32(required_field(object, "shift")?.as_f64()?)?;
        let scale = narrow_f32(required_field(object, "scale")?.as_f64()?)?;
        let borders = required_field(object, "borders")?.as_array()?;
        total_borders =
            total_borders.checked_add(borders.len()).ok_or(FormatError::LimitExceeded)?;
        if total_borders > options.max_borders() {
            return Err(FormatError::LimitExceeded.into());
        }
        let mut parsed = Vec::with_capacity(borders.len());
        for border in borders {
            parsed.push(Border::new(border.as_f64()?)?);
        }
        ctrs.push(CtrSpec {
            projection,
            ctr_type,
            target_classifier: 0,
            target_border,
            prior_num,
            prior_denom,
            shift,
            scale,
            borders: parsed,
        });
    }
    Ok(ctrs)
}

const fn narrow_f32(value: f64) -> Result<f32, FormatError> {
    let narrowed = narrow_to_f32(value);
    if narrowed.is_finite() { Ok(narrowed) } else { Err(FormatError::NonFiniteValue) }
}

/// Parse a projection element list. The identifier string in `ctr_data` uses
/// the same shape, so one parser serves both.
fn parse_projection(entries: &[Value], element_key: &str) -> Result<RawProjection, Error> {
    let mut projection =
        RawProjection { cats: Vec::new(), floats: Vec::new(), one_hots: Vec::new() };
    for entry in entries {
        let object = entry.as_object()?;
        match required_field(object, element_key)?.as_str()? {
            "cat_feature_value" => {
                projection.cats.push(required_field(object, "cat_feature_index")?.as_usize()?);
            }
            "float_feature" => {
                let index = required_field(object, "float_feature_index")?.as_usize()?;
                let border = Border::new(required_field(object, "border")?.as_f64()?)?;
                projection.floats.push((index, border));
            }
            "cat_feature_exact_value" => {
                let index = required_field(object, "cat_feature_index")?.as_usize()?;
                let value = u32_bits(required_field(object, "value")?.as_i32()?);
                projection.one_hots.push((index, value));
            }
            _ => return Err(FormatError::UnexpectedType.into()),
        }
    }
    Ok(projection)
}

/// CatBoost records exactly three treatments (`AsIs`, `AsFalse`, `AsTrue`); `Forbidden` is a
/// training option and never reaches the model. An unknown name is unsupported, not guessed.
fn parse_nan_mode(treatment: &str) -> Result<crate::NanMode, UnsupportedError> {
    match treatment {
        "AsIs" | "AsFalse" => Ok(crate::NanMode::Min),
        "AsTrue" => Ok(crate::NanMode::Max),
        _ => Err(UnsupportedError::FeatureType),
    }
}

fn parse_loss(model_info: &[(String, Value)]) -> Result<Loss, Error> {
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
        return Ok(Loss::from_name(name));
    }
    if let Some(flat) = optional_field(params, "flat_params") {
        if let Some(name) = optional_field(flat.as_object()?, "loss_function") {
            return Ok(Loss::from_name(name.as_str()?));
        }
    }
    Ok(Loss::Unknown)
}

/// CatBoost can expand or reorder the output using this metadata. Only layouts
/// whose external positions already match the internal vector are supported.
pub(crate) fn check_class_layout(params: &Value, dimension: usize) -> Result<(), Error> {
    let params = params.as_object()?;
    let count = optional_field(params, "classes_count").map(Value::as_usize).transpose()?;
    let names = optional_field(params, "class_names").map(Value::as_array).transpose()?;
    let positions = required_field(params, "class_to_label")?.as_array()?;
    let specified_count = count.unwrap_or_default().max(names.unwrap_or_default().len());
    if positions.len() != dimension || (specified_count != 0 && specified_count != dimension) {
        return Err(UnsupportedError::ClassLayout.into());
    }
    // Without declared classes, these numbers are labels in output order,
    // not external positions.
    if specified_count == 0 {
        for position in positions {
            let _label = position.as_f64()?;
        }
        return Ok(());
    }
    for (index, position) in positions.iter().enumerate() {
        if position.as_usize()? != index {
            return Err(UnsupportedError::ClassLayout.into());
        }
    }
    Ok(())
}

fn parse_scale_and_bias(
    root: &[(String, Value)],
    options: &LoadOptions,
) -> Result<ScaleAndBias, Error> {
    let value = required_field(root, "scale_and_bias")?.as_array()?;
    let scale = value.first().ok_or(FormatError::UnexpectedType)?.as_f64()?;
    let bias = value.get(1).ok_or(FormatError::UnexpectedType)?;
    match bias {
        Value::Number { value: number, .. } => Ok(ScaleAndBias::new(scale, *number)?),
        Value::Array(values) => {
            if values.len() > options.max_approx_dimension() {
                return Err(FormatError::LimitExceeded.into());
            }
            let mut vector = Vec::with_capacity(values.len());
            for entry in values {
                vector.push(entry.as_f64()?);
            }
            Ok(ScaleAndBias::with_bias(scale, vector)?)
        }
        Value::Null | Value::Bool(_) | Value::String(_) | Value::Object(_) => {
            Err(FormatError::UnexpectedType.into())
        }
    }
}

/// Parse `ctr_data`: a map from a CTR identifier to its hash table.
fn parse_ctr_data(
    root: &[(String, Value)],
    options: &LoadOptions,
) -> Result<Vec<(CtrBaseKey, CtrTable)>, Error> {
    let Some(value) = optional_field(root, "ctr_data") else {
        return Ok(Vec::new());
    };
    let entries = value.as_object()?;
    if entries.len() > options.max_ctr_tables() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut tables = Vec::with_capacity(entries.len());
    for (identifier, table) in entries {
        let key = parse_table_key(identifier, options)?;
        if tables.iter().any(|(stored, _table): &(CtrBaseKey, CtrTable)| *stored == key) {
            return Err(FormatError::DuplicateKey.into());
        }
        let parsed = parse_table(table, key.ctr_type, options)?;
        tables.push((key, parsed));
    }
    Ok(tables)
}

/// A `ctr_data` key is the model's text form of a CTR base: a projection and a
/// type. The JSON export omits the target classifier, so it is `0`.
fn parse_table_key(identifier: &str, options: &LoadOptions) -> Result<CtrBaseKey, Error> {
    let key = parse_with_options(identifier, options)?;
    let object = key.as_object()?;
    let projection =
        parse_projection(required_field(object, "identifier")?.as_array()?, "combination_element")?;
    let ctr_type = CtrType::from_name(required_field(object, "type")?.as_str()?)?;
    Ok(CtrBaseKey {
        cats: projection.cats,
        floats: projection
            .floats
            .iter()
            .map(|(index, border)| (*index, border.get().to_bits()))
            .collect(),
        one_hots: projection.one_hots,
        ctr_type,
        target_classifier: 0,
    })
}

fn parse_table(value: &Value, ctr_type: CtrType, options: &LoadOptions) -> Result<CtrTable, Error> {
    let object = value.as_object()?;
    let stride = required_field(object, "hash_stride")?.as_usize()?;
    if stride < 2_usize {
        return Err(FormatError::UnexpectedType.into());
    }
    let hashes = required_field(object, "hash_map")?.as_array()?;
    if hashes.len() % stride != 0 {
        return Err(FormatError::UnexpectedType.into());
    }
    let buckets = hashes.len() / stride;
    if buckets > options.max_ctr_buckets() {
        return Err(FormatError::LimitExceeded.into());
    }
    let counter_denominator = if ctr_type.is_counter() {
        required_field(object, "counter_denominator")?.as_i32()?
    } else {
        optional_field(object, "counter_denominator")
            .map(Value::as_i32)
            .transpose()?
            .unwrap_or(0_i32)
    };
    let values = parse_blob(hashes, stride, ctr_type)?;
    let mut entries = Vec::with_capacity(buckets);
    for bucket in 0_usize..buckets {
        let position = bucket.checked_mul(stride).ok_or(FormatError::LimitExceeded)?;
        let Some(hash) = hashes.get(position) else {
            return Err(FormatError::Truncated.into());
        };
        let hash = parse_hash(hash.as_str()?)?;
        // `ConvertCtrsToJson` writes one `u64::MAX` sentinel entry per table; it
        // can never be a real lookup key because the reference uses it as the
        // empty-bucket marker.
        if hash == u64::MAX {
            continue;
        }
        let index = u32::try_from(bucket).map_err(|_error| FormatError::LimitExceeded)?;
        entries.push((hash, index));
    }
    CtrTable::new(entries, values, counter_denominator).map_err(Error::from)
}

/// Decode the value columns of a `ctr_data` table.
fn parse_blob(hashes: &[Value], stride: usize, ctr_type: CtrType) -> Result<CtrValues, Error> {
    if ctr_type.is_mean() {
        if stride != 3_usize {
            return Err(FormatError::UnexpectedType.into());
        }
        let mut values = Vec::new();
        let mut position = 1_usize;
        while position < hashes.len() {
            let Some(sum) = hashes.get(position) else {
                return Err(FormatError::Truncated.into());
            };
            let Some(count) = hashes.get(position + 1) else {
                return Err(FormatError::Truncated.into());
            };
            values.push(crate::ctr::CtrMean {
                sum: narrow_f32(sum.as_f64()?)?,
                count: count.as_i32()?,
            });
            position = position.checked_add(3).ok_or(FormatError::LimitExceeded)?;
        }
        return Ok(CtrValues::Mean(values));
    }
    if ctr_type.is_counter() {
        if stride != 2_usize {
            return Err(FormatError::UnexpectedType.into());
        }
        let mut values = Vec::new();
        let mut position = 1_usize;
        while position < hashes.len() {
            let Some(count) = hashes.get(position) else {
                return Err(FormatError::Truncated.into());
            };
            values.push(count.as_i32()?);
            position = position.checked_add(2).ok_or(FormatError::LimitExceeded)?;
        }
        return Ok(CtrValues::Count(values));
    }
    let classes = stride.saturating_sub(1);
    if classes < 2_usize {
        return Err(FormatError::UnexpectedType.into());
    }
    let mut values = Vec::new();
    let mut position = 1_usize;
    while position < hashes.len() {
        for column in 0_usize..classes {
            let Some(count) = hashes.get(position + column) else {
                return Err(FormatError::Truncated.into());
            };
            values.push(count.as_i32()?);
        }
        position = position.checked_add(stride).ok_or(FormatError::LimitExceeded)?;
    }
    Ok(CtrValues::History { counts: values, classes })
}

fn parse_hash(text: &str) -> Result<u64, FormatError> {
    text.parse::<u64>().map_err(|_invalid_hash| FormatError::UnexpectedType)
}

struct TreeContext<'layout> {
    layout: &'layout assemble::Layout,
    dimension: usize,
    max_depth: usize,
    leaves: Vec<f64>,
}

fn parse_trees(
    root: &[(String, Value)],
    layout: &assemble::Layout,
    dimension: usize,
    options: &LoadOptions,
) -> Result<RawForest, Error> {
    let entries = required_field(root, "oblivious_trees")?.as_array()?;
    if entries.len() > options.max_trees() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut trees = Vec::with_capacity(entries.len());
    let mut context =
        TreeContext { layout, dimension, max_depth: options.max_depth(), leaves: Vec::new() };
    for entry in entries {
        trees.push(parse_tree(entry, &mut context)?);
    }
    Ok(RawForest { trees, leaves: context.leaves })
}

fn parse_tree(value: &Value, context: &mut TreeContext<'_>) -> Result<RawTree, Error> {
    let object = value.as_object()?;
    let split_entries = required_field(object, "splits")?.as_array()?;
    let depth = split_entries.len();
    if depth > context.max_depth {
        return Err(FormatError::LimitExceeded.into());
    }
    let leaf_values = required_field(object, "leaf_values")?.as_array()?;
    let expected =
        (1_usize << depth).checked_mul(context.dimension).ok_or(FormatError::LimitExceeded)?;
    if leaf_values.len() != expected {
        return Err(FormatError::TreeShape.into());
    }
    let splits = parse_splits(split_entries, context.layout)?;
    parse_leaves_into(leaf_values, &mut context.leaves)?;
    Ok(RawTree { splits })
}

fn parse_splits(entries: &[Value], layout: &assemble::Layout) -> Result<Vec<usize>, Error> {
    let mut splits = Vec::with_capacity(entries.len());
    for entry in entries {
        let object = entry.as_object()?;
        let index = required_field(object, "split_index")?.as_usize()?;
        let split = layout.bins.get(index).ok_or(FormatError::TreeShape)?;
        let split_type = required_field(object, "split_type")?.as_str()?;
        match split {
            Split::Float { feature, border, .. } => {
                if split_type != "FloatFeature" {
                    return Err(UnsupportedError::FeatureType.into());
                }
                let float_index = required_field(object, "float_feature_index")?.as_usize()?;
                let flat = layout.float_flats.get(float_index).ok_or(FormatError::TreeShape)?;
                let declared = Border::new(required_field(object, "border")?.as_f64()?)?;
                if feature.get() != *flat || border.get().to_bits() != declared.get().to_bits() {
                    return Err(FormatError::TreeShape.into());
                }
            }
            Split::OneHot { feature, value } => {
                if split_type != "OneHotFeature" {
                    return Err(UnsupportedError::FeatureType.into());
                }
                let cat_index = required_field(object, "cat_feature_index")?.as_usize()?;
                let flat = layout.cat_flats.get(cat_index).ok_or(FormatError::TreeShape)?;
                let declared = u32_bits(required_field(object, "value")?.as_i32()?);
                if feature.get() != *flat || *value != declared {
                    return Err(FormatError::TreeShape.into());
                }
            }
            Split::Estimated { .. } => return Err(UnsupportedError::FeatureType.into()),
            Split::Ctr { feature, border } => {
                if split_type != "OnlineCtr" {
                    return Err(UnsupportedError::FeatureType.into());
                }
                let ctr = layout
                    .ctr_features
                    .get(usize::try_from(*feature).map_err(|_error| FormatError::TreeShape)?)
                    .ok_or(FormatError::TreeShape)?;
                let declared_border = Border::new(required_field(object, "border")?.as_f64()?)?;
                let declared_target =
                    required_field(object, "ctr_target_border_idx")?.as_usize()?;
                if border.get().to_bits() != declared_border.get().to_bits()
                    || ctr.target_border != declared_target
                {
                    return Err(FormatError::TreeShape.into());
                }
            }
        }
        splits.push(index);
    }
    Ok(splits)
}

fn parse_leaves_into(entries: &[Value], leaves: &mut Vec<f64>) -> Result<(), FormatError> {
    for entry in entries {
        let value = entry.as_f64()?;
        if !value.is_finite() {
            return Err(FormatError::NonFiniteValue);
        }
        leaves.push(value);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are inferred from the API and a panic is a failed test"
    )]

    use super::{parse_blob, parse_ctr_data, parse_projection};
    use crate::ctr::{CtrMean, CtrType, CtrValues};
    use crate::error::{Error, FormatError, UnsupportedError};
    use crate::json::value::parse;
    use crate::limits::{LoadOptions, MAX_APPROX_DIMENSION};
    use crate::loss::Loss;
    use crate::types::FeatureKind;

    fn read(text: &str) -> Result<crate::Model, Error> {
        super::read(text, &LoadOptions::default())
    }

    const MINIMAL: &str = r#"{
        "features_info": {
            "float_features": [
                {"feature_index": 0, "flat_feature_index": 0, "nan_value_treatment": "AsIs", "borders": [0.5]}
            ]
        },
        "model_info": {"params": {"loss_function": {"type": "Logloss"}}},
        "oblivious_trees": [
            {
                "splits": [
                    {"split_type": "FloatFeature", "float_feature_index": 0, "border": 0.5, "split_index": 0}
                ],
                "leaf_values": [-1.0, 1.0]
            }
        ],
        "scale_and_bias": [1, [0]]
    }"#;

    const CAT: &str = r#"{
        "features_info": {
            "categorical_features": [
                {"feature_index": 0, "flat_feature_index": 0, "values": [605890862]}
            ]
        },
        "model_info": {"params": {"loss_function": {"type": "Logloss"}}},
        "oblivious_trees": [
            {
                "splits": [
                    {"split_type": "OneHotFeature", "cat_feature_index": 0, "value": 605890862, "split_index": 0}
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
        assert!(matches!(model.features().kinds().first(), Some(FeatureKind::Float(_))));
        assert_eq!(model.loss(), Loss::Logloss);
        assert_eq!(model.predict(&[0.0]).expect("row is valid"), -1.0);
        assert_eq!(model.predict(&[1.0]).expect("row is valid"), 1.0);
        assert!(model.verdict(&[1.0]).expect("row is valid").probability().is_some());
    }

    #[test]
    fn reads_feature_names_from_the_export() {
        let named = MINIMAL.replace(
            r#""nan_value_treatment": "AsIs""#,
            r#""feature_id": "age", "nan_value_treatment": "AsIs""#,
        );
        let named_model = model(&named);
        assert_eq!(named_model.features().name(0), Some("age"));
        assert_eq!(named_model.features().index_of("age"), Some(0));

        let unnamed = MINIMAL.replace(
            r#""nan_value_treatment": "AsIs""#,
            r#""feature_id": "", "nan_value_treatment": "AsIs""#,
        );
        assert_eq!(model(&unnamed).features().name(0), None);
    }

    #[test]
    fn reads_a_categorical_feature_name() {
        let named = CAT.replace(
            r#""feature_index": 0, "flat_feature_index": 0, "values""#,
            r#""feature_id": "city", "feature_index": 0, "flat_feature_index": 0, "values""#,
        );
        let model = model(&named);
        assert_eq!(model.features().name(0), Some("city"));
    }

    #[test]
    fn a_non_string_feature_name_is_rejected() {
        let broken = MINIMAL.replace(
            r#""nan_value_treatment": "AsIs""#,
            r#""feature_id": 7, "nan_value_treatment": "AsIs""#,
        );
        assert!(matches!(read(&broken), Err(Error::Format(FormatError::UnexpectedType))));
    }

    #[test]
    fn reads_a_one_hot_model() {
        let model = model(CAT);
        let hit = crate::Features::new().cat("Moscow");
        let miss = crate::Features::new().cat("other");
        assert_eq!(model.predict_features(&hit).expect("row is valid"), 1.0);
        assert_eq!(model.predict_features(&miss).expect("row is valid"), -1.0);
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
        let text = CAT.replace(
            r#"{"feature_index": 0, "flat_feature_index": 0, "values": [605890862]}"#,
            r#"{"feature_index": 0, "flat_feature_index": 0, "values": [605890862]},
               {"feature_index": 1, "flat_feature_index": 0, "values": [605890862]}"#,
        );
        assert!(matches!(read(&text), Err(Error::Format(FormatError::DuplicateKey))));
    }

    #[test]
    fn an_unknown_split_type_is_unsupported() {
        let text = MINIMAL.replace("\"FloatFeature\"", "\"Something\"");
        assert!(matches!(read(&text), Err(Error::Unsupported(UnsupportedError::FeatureType))));
    }

    #[test]
    fn reads_a_multiclass_model_and_rejects_the_scalar_api() {
        let text = MINIMAL
            .replace("\"Logloss\"", "\"MultiClass\"")
            .replace(
                "\"leaf_values\": [-1.0, 1.0]",
                "\"leaf_values\": [-1.0, 0.0, 1.0, 1.0, 0.0, -1.0]",
            )
            .replace("[1, [0]]", "[1, [0, 0, 0]]");
        let model = model(&text);
        assert_eq!(model.loss(), Loss::MultiClass);
        assert_eq!(model.dimension(), 3);
        assert_eq!(model.bias().values(), &[0.0, 0.0, 0.0]);
        assert_eq!(model.predict_vector(&[0.0]).expect("row is valid"), vec![-1.0, 0.0, 1.0]);
        assert_eq!(model.predict_vector(&[1.0]).expect("row is valid"), vec![1.0, 0.0, -1.0]);
        let verdict = model.verdict_vector(&[1.0]).expect("row is valid");
        assert_eq!(verdict.argmax().map(crate::OutputIndex::get), Some(0));
        let probability = verdict.probability().expect("MultiClass has a probability");
        assert!((probability.iter().sum::<f64>() - 1.0).abs() < 1.0e-15);
        assert!(matches!(
            model.predict(&[1.0]),
            Err(Error::Shape(crate::ShapeError::ScalarOutput { dimension: 3 }))
        ));
    }

    const CTR: &str = r#"{
        "features_info": {
            "categorical_features": [
                {"feature_index": 0, "flat_feature_index": 0}
            ],
            "ctrs": [
                {
                    "identifier": "{\"identifier\":[{\"cat_feature_index\":0,\"combination_element\":\"cat_feature_value\"}],\"type\":\"Counter\"}",
                    "elements": [{"cat_feature_index": 0, "combination_element": "cat_feature_value"}],
                    "ctr_type": "Counter",
                    "prior_numerator": 0,
                    "prior_denomerator": 1,
                    "shift": 0,
                    "scale": 1,
                    "target_border_idx": 0,
                    "borders": [0.5]
                }
            ]
        },
        "ctr_data": {
            "{\"identifier\":[{\"cat_feature_index\":0,\"combination_element\":\"cat_feature_value\"}],\"type\":\"Counter\"}": {
                "hash_stride": 2,
                "counter_denominator": 2,
                "hash_map": ["16670418538649264618", 2]
            }
        },
        "model_info": {"params": {"loss_function": {"type": "Logloss"}}},
        "oblivious_trees": [
            {
                "splits": [
                    {"split_type": "OnlineCtr", "split_index": 0, "border": 0.5, "ctr_target_border_idx": 0}
                ],
                "leaf_values": [-1.0, 1.0]
            }
        ],
        "scale_and_bias": [1, [0]]
    }"#;

    #[test]
    fn reads_a_ctr_model() {
        let model = model(CTR);
        let hit = crate::Features::new().cat("a");
        let miss = crate::Features::new().cat("zzz");
        assert_eq!(model.predict_features(&hit).expect("row is valid"), 1.0);
        assert_eq!(model.predict_features(&miss).expect("row is valid"), -1.0);
    }

    #[test]
    fn a_missing_ctr_table_is_rejected() {
        let (before, rest) = CTR.split_once("\"ctr_data\"").expect("key is present");
        let (_table, after) = rest.split_once("\"model_info\"").expect("next key is present");
        let broken = format!("{before}\"ctr_data\": {{}},\n        \"model_info\"{after}");
        assert!(matches!(read(&broken), Err(Error::Format(FormatError::MissingField))));
    }

    #[test]
    fn a_counter_table_requires_the_denominator() {
        let text = CTR.replace("\"counter_denominator\": 2,", "");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::MissingField))));
    }

    #[test]
    fn a_ctr_stride_that_does_not_fit_the_blob_is_rejected() {
        let text = CTR.replace("\"hash_stride\": 2", "\"hash_stride\": 3");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::UnexpectedType))));
    }

    #[test]
    fn text_features_are_unsupported() {
        let text = MINIMAL.replace(
            "\"float_features\"",
            "\"text_features\": [{\"flat_feature_index\": 1}], \"float_features\"",
        );
        assert!(matches!(read(&text), Err(Error::Unsupported(UnsupportedError::FeatureType))));
    }

    #[test]
    fn an_inconsistent_tree_is_rejected() {
        let text = MINIMAL.replace("[-1.0, 1.0]", "[-1.0]");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn a_split_index_that_does_not_fit_the_bin_table_is_rejected() {
        let text = MINIMAL.replace("\"split_index\": 0", "\"split_index\": 9");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn a_declared_border_must_match_the_feature_table() {
        let text = MINIMAL.replace("\"border\": 0.5", "\"border\": 0.25");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn a_border_that_overflows_f32_is_rejected() {
        let text = MINIMAL.replace("[0.5]", "[1e300]");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::NonFiniteValue))));
    }

    #[test]
    fn a_bias_vector_must_match_the_leaf_dimension() {
        let text = MINIMAL.replace("[1, [0]]", "[1, [0, 0]]");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn the_json_dimension_limit_is_inclusive_and_precedes_bias_decoding() {
        let values = vec!["0"; MAX_APPROX_DIMENSION].join(",");
        let text = MINIMAL
            .replace("\"Logloss\"", "\"MultiClass\"")
            .replace("[-1.0, 1.0]", &format!("[{values},{values}]"))
            .replace("[1, [0]]", &format!("[1, [{values}]]"));
        assert_eq!(model(&text).dimension(), MAX_APPROX_DIMENSION);
        let oversized = text.replace(&format!("[1, [{values}]]"), &format!("[1, [null,{values}]]"));
        assert!(matches!(read(&oversized), Err(Error::Format(FormatError::LimitExceeded))));
    }

    #[test]
    fn a_multiclass_model_with_missing_classes_is_rejected() {
        let text = MINIMAL
            .replace("\"Logloss\"", "\"MultiClass\"")
            .replace("[-1.0, 1.0]", "[-1.0, 1.0, 1.0, -1.0]")
            .replace("[1, [0]]", "[1, [0, 0]]")
            .replace(
                r#""model_info": {"params""#,
                r#""model_info": {
                "class_params": {"classes_count": 3, "class_names": [], "class_to_label": [0, 2]},
                "params""#,
            );
        for export in [&text, &text.replace("\"class_params\"", "\"multiclass_params\"")] {
            assert!(matches!(read(export), Err(Error::Unsupported(UnsupportedError::ClassLayout))));
        }
        let inferred = text.replace("\"classes_count\": 3", "\"classes_count\": 0");
        assert_eq!(model(&inferred).dimension(), 2);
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

    #[test]
    fn model_info_without_params_has_an_unknown_loss() {
        let text = MINIMAL.replace(
            r#""model_info": {"params": {"loss_function": {"type": "Logloss"}}}"#,
            r#""model_info": {}"#,
        );
        assert_eq!(model(&text).loss(), Loss::Unknown);
    }

    #[test]
    fn the_loss_is_read_from_flat_params() {
        let text = MINIMAL.replace(
            r#"{"params": {"loss_function": {"type": "Logloss"}}}"#,
            r#"{"params": {"flat_params": {"loss_function": "Logloss"}}}"#,
        );
        assert_eq!(model(&text).loss(), Loss::Logloss);
        let unnamed = MINIMAL.replace(
            r#"{"params": {"loss_function": {"type": "Logloss"}}}"#,
            r#"{"params": {"flat_params": {}}}"#,
        );
        assert_eq!(model(&unnamed).loss(), Loss::Unknown);
    }

    #[test]
    fn a_bias_is_a_scalar_or_a_single_element_vector() {
        let scalar = MINIMAL.replace("[1, [0]]", "[1, 0]");
        let model = model(&scalar);
        assert_eq!(model.predict(&[1.0]).expect("row is valid"), 1.0);
        let broken = MINIMAL.replace("[1, [0]]", r#"[1, "zero"]"#);
        assert!(matches!(read(&broken), Err(Error::Format(FormatError::UnexpectedType))));
    }

    #[test]
    fn a_one_hot_split_must_be_declared_as_one_hot() {
        let text = CAT.replace("\"OneHotFeature\"", "\"FloatFeature\"");
        assert!(matches!(read(&text), Err(Error::Unsupported(UnsupportedError::FeatureType))));
    }

    #[test]
    fn a_one_hot_split_must_match_the_declared_value() {
        let text = CAT.replace("\"value\": 605890862", "\"value\": 7");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn a_ctr_split_must_be_declared_as_online_ctr() {
        let text = CTR.replace("\"OnlineCtr\"", "\"FloatFeature\"");
        assert!(matches!(read(&text), Err(Error::Unsupported(UnsupportedError::FeatureType))));
    }

    #[test]
    fn a_ctr_split_must_match_the_table_border() {
        let text = CTR.replace(
            r#""border": 0.5, "ctr_target_border_idx": 0"#,
            r#""border": 0.25, "ctr_target_border_idx": 0"#,
        );
        assert!(matches!(read(&text), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn a_non_finite_leaf_is_rejected() {
        let text = MINIMAL.replace("[-1.0, 1.0]", "[-1.0, 1e400]");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::NonFiniteValue))));
    }

    #[test]
    fn a_ctr_table_needs_at_least_two_columns() {
        let text = CTR.replace("\"hash_stride\": 2", "\"hash_stride\": 1");
        assert!(matches!(read(&text), Err(Error::Format(FormatError::UnexpectedType))));
    }

    #[test]
    fn a_counter_blob_needs_two_columns() {
        let document = parse("[1, 2, 3]").expect("test JSON is valid");
        let hashes = document.as_array().expect("the value is an array");
        assert!(matches!(
            parse_blob(hashes, 3, CtrType::Counter),
            Err(Error::Format(FormatError::UnexpectedType))
        ));
    }

    #[test]
    fn mean_and_history_blobs_are_decoded() {
        let mean_document = parse("[0, 4, 2]").expect("test JSON is valid");
        let mean_hashes = mean_document.as_array().expect("the value is an array");
        let mean = parse_blob(mean_hashes, 3, CtrType::BinarizedTargetMeanValue)
            .expect("mean blob is valid");
        assert_eq!(mean, CtrValues::Mean(vec![CtrMean { sum: 4.0, count: 2 }]));

        let history_document = parse("[1, 2, 3, 4, 5, 6]").expect("test JSON is valid");
        let history_hashes = history_document.as_array().expect("the value is an array");
        let history =
            parse_blob(history_hashes, 3, CtrType::Borders).expect("history blob is valid");
        assert_eq!(history, CtrValues::History { counts: vec![2, 3, 5, 6], classes: 2 });
    }

    #[test]
    fn a_blob_that_does_not_fit_its_stride_is_rejected() {
        let short_mean = parse("[1, 2]").expect("test JSON is valid");
        let short_mean = short_mean.as_array().expect("the value is an array");
        assert!(matches!(
            parse_blob(short_mean, 3, CtrType::BinarizedTargetMeanValue),
            Err(Error::Format(FormatError::Truncated))
        ));

        let narrow_mean = parse("[1, 2, 3, 4]").expect("test JSON is valid");
        let narrow_mean = narrow_mean.as_array().expect("the value is an array");
        assert!(matches!(
            parse_blob(narrow_mean, 2, CtrType::BinarizedTargetMeanValue),
            Err(Error::Format(FormatError::UnexpectedType))
        ));

        let short_history = parse("[1, 2]").expect("test JSON is valid");
        let short_history = short_history.as_array().expect("the value is an array");
        assert!(matches!(
            parse_blob(short_history, 3, CtrType::Borders),
            Err(Error::Format(FormatError::Truncated))
        ));

        let one_class = parse("[1, 2]").expect("test JSON is valid");
        let one_class = one_class.as_array().expect("the value is an array");
        assert!(matches!(
            parse_blob(one_class, 2, CtrType::Borders),
            Err(Error::Format(FormatError::UnexpectedType))
        ));
    }

    #[test]
    fn a_projection_reads_one_hot_values_and_rejects_unknown_kinds() {
        let document = parse(
            r#"[{"combination_element": "cat_feature_exact_value", "cat_feature_index": 2, "value": 7}]"#,
        )
        .expect("test JSON is valid");
        let elements = document.as_array().expect("the value is an array");
        let projection = parse_projection(elements, "combination_element").expect("projection");
        assert_eq!(projection.one_hots, vec![(2, 7)]);
        assert!(projection.cats.is_empty() && projection.floats.is_empty());

        let unknown =
            parse(r#"[{"combination_element": "not_a_projection"}]"#).expect("test JSON is valid");
        let unknown = unknown.as_array().expect("the value is an array");
        assert!(matches!(
            parse_projection(unknown, "combination_element"),
            Err(Error::Format(FormatError::UnexpectedType))
        ));
    }

    #[test]
    fn duplicate_ctr_tables_are_rejected() {
        let text = r#"{"ctr_data": {
            "{\"identifier\":[{\"cat_feature_index\":0,\"combination_element\":\"cat_feature_value\"}],\"type\":\"Counter\"}": {"hash_stride": 2, "counter_denominator": 2, "hash_map": ["1", 2]},
            "{ \"identifier\": [ {\"cat_feature_index\": 0, \"combination_element\": \"cat_feature_value\"} ], \"type\": \"Counter\" }": {"hash_stride": 2, "counter_denominator": 2, "hash_map": ["1", 2]}
        }}"#;
        let document = parse(text).expect("test JSON is valid");
        let root = document.as_object().expect("the value is an object");
        assert!(matches!(
            parse_ctr_data(root, &LoadOptions::default()),
            Err(Error::Format(FormatError::DuplicateKey))
        ));
    }

    #[test]
    fn reads_a_mean_ctr_model() {
        let text = CTR
            .replace("Counter", "BinarizedTargetMeanValue")
            .replace("\"hash_stride\": 2", "\"hash_stride\": 3")
            .replace("[\"16670418538649264618\", 2]", "[\"16670418538649264618\", 4, 2]");
        let model = model(&text);
        let hit = crate::Features::new().cat("a");
        let miss = crate::Features::new().cat("zzz");
        assert_eq!(model.predict_features(&hit).expect("row is valid"), 1.0);
        assert_eq!(model.predict_features(&miss).expect("row is valid"), -1.0);
    }
}
