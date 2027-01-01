//! CatBoost `.cbm` container → validated in-memory model.
//!
//! The container is `CBM1`, a little-endian `u32` core length and one
//! `FlatBuffers` `TModelCore`. When the core names a `static_provider_v1` part,
//! the CTR tables follow the core as a `u32` table count and one length-prefixed
//! `FlatBuffers` table each. The reader is hand-written: the schema is not
//! generated and the build stays dependency-free. Every offset is bounds
//! checked, every count is validated before its `Vec` is sized, and a model
//! this reader does not support is a typed error rather than a silent skip.
//!
//! The binary core holds the trees, the feature table and the CTR descriptors;
//! the JSON metadata strings in `InfoMap` supply the loss and class layout. That split is
//! why the JSON parser is reused here instead of growing a second one.

mod flatbuffers;
mod text;

use self::flatbuffers::{Buffer, Table};
use crate::assemble::{
    self, CatSpec, CtrSpec, EstimatedSpec, FeatureSpec, FloatSpec, OneHotSpec, RawForest,
    RawProjection, RawTree, TextSpec,
};
use crate::ctr::{CtrBaseKey, CtrTable, CtrType, CtrValues};
use crate::error::{Error, FormatError, UnsupportedError};
use crate::json;
use crate::limits::LoadOptions;
use crate::loss::Loss;
use crate::model::{Model, ModelFlatParts, ScaleAndBias};
use crate::types::{Border, NanMode};

/// The only core layout this reader supports.
const FORMAT_VERSION: &str = "FlabuffersModel_v1";

/// The CatBoost container magic.
const SIGNATURE: &[u8] = b"CBM1";

/// The identifier of the CTR provider part in model metadata.
const CTR_PART: &str = "static_provider_v1";

/// The identifier of the text-processing part in model metadata. CatBoost
/// serializes the 16-byte `StringIdentifier`, including its trailing NUL.
const TEXT_PART: &str = "text_process_v2\0";

/// Read a CatBoost `.cbm` file.
pub(crate) fn read(bytes: &[u8], options: &LoadOptions) -> Result<Model, Error> {
    let (core, tail) = split(bytes, options)?;
    let buffer = Buffer::new(core);
    let root = buffer.root()?;
    check_version(buffer, root)?;
    let trees = buffer.table_field(root, 1)?.ok_or(FormatError::MissingField)?;
    let parts = read_part_ids(buffer, root)?;
    let dimension = read_dimension(buffer, trees, options)?;
    let info = read_model_info(buffer, root)?;
    let loss = parse_loss(info.params, options)?;
    if dimension > 1 {
        if let Some(params) = info.class_params.or(info.multiclass_params) {
            json::check_class_layout(
                &json::value::parse_with_options(params, options)?,
                dimension,
            )?;
        }
    }
    reject_unsupported_tables(buffer, trees)?;
    let features = read_features(buffer, trees, options)?;
    let parts = read_tables(&parts, tail, options)?;
    let layout = assemble::layout(&features, parts.ctr, parts.text, options)?;
    let raw = read_forest(buffer, trees, dimension, options)?;
    let forest = assemble::build_trees(raw, &layout.bins, dimension)?;
    let scale_and_bias = read_scale_and_bias(buffer, trees, dimension)?;
    Model::from_flat(ModelFlatParts {
        trees: forest.trees,
        leaf_values: forest.leaves,
        features: layout.features,
        scale_and_bias,
        loss,
        ctr_features: layout.ctr_features,
        ctr_tables: layout.ctr_tables,
        estimated: layout.estimated,
        text: layout.text,
        row_table_bytes: options.max_row_table_bytes(),
    })
}

/// Split `CBM1` from its `FlatBuffers` core, checking the declared core length.
fn split<'bytes>(
    bytes: &'bytes [u8],
    options: &LoadOptions,
) -> Result<(&'bytes [u8], &'bytes [u8]), Error> {
    if bytes.len() < 8_usize {
        return Err(FormatError::Truncated.into());
    }
    let signature = bytes.get(0_usize..4_usize).ok_or(FormatError::Truncated)?;
    if signature != SIGNATURE {
        return Err(FormatError::UnknownSignature.into());
    }
    let length = bytes.get(4_usize..8_usize).ok_or(FormatError::Truncated)?;
    let length: [u8; 4] = length.try_into().map_err(|_error| FormatError::Truncated)?;
    let length =
        usize::try_from(u32::from_le_bytes(length)).map_err(|_error| FormatError::LimitExceeded)?;
    if length > options.max_core_bytes() {
        return Err(FormatError::LimitExceeded.into());
    }
    let end = 8_usize.checked_add(length).ok_or(FormatError::LimitExceeded)?;
    let core = bytes.get(8_usize..end).ok_or(FormatError::Truncated)?;
    let tail = bytes.get(end..).ok_or(FormatError::Truncated)?;
    Ok((core, tail))
}

fn check_version(buffer: Buffer<'_>, root: Table) -> Result<(), Error> {
    let version = buffer.string(root, 0_usize)?.ok_or(FormatError::MissingField)?;
    if version == FORMAT_VERSION { Ok(()) } else { Err(UnsupportedError::ContainerVersion.into()) }
}

/// Model parts follow the core in the order this vector declares them.
fn read_part_ids(buffer: Buffer<'_>, root: Table) -> Result<Vec<&str>, Error> {
    let Some(vector) = buffer.vector(root, 3_usize, 4_usize)? else {
        return Ok(Vec::new());
    };
    if vector.len() > 3_usize {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut parts = Vec::with_capacity(vector.len());
    for index in 0_usize..vector.len() {
        parts.push(buffer.string_element(vector, index)?);
    }
    Ok(parts)
}

/// The model parts that follow the `FlatBuffers` core.
#[derive(Debug, Default)]
struct Parts {
    ctr: Vec<(CtrBaseKey, CtrTable)>,
    text: Option<crate::text::TextModel>,
}

/// Parse the declared model parts in order. An unknown part name is a model
/// this crate does not read, not a model to skip.
fn read_tables(parts: &[&str], tail: &[u8], options: &LoadOptions) -> Result<Parts, Error> {
    let mut position = 0_usize;
    let mut ctr: Option<Vec<(CtrBaseKey, CtrTable)>> = None;
    let mut text = None;
    for part in parts {
        let rest = tail.get(position..).ok_or(FormatError::Truncated)?;
        match *part {
            CTR_PART => {
                if ctr.is_some() {
                    return Err(FormatError::DuplicateKey.into());
                }
                let (tables, used) = read_ctr_data(rest, options)?;
                position = position.checked_add(used).ok_or(FormatError::LimitExceeded)?;
                ctr = Some(tables);
            }
            TEXT_PART => {
                if text.is_some() {
                    return Err(FormatError::DuplicateKey.into());
                }
                let (model, used) = text::read(rest, options)?;
                position = position.checked_add(used).ok_or(FormatError::LimitExceeded)?;
                text = Some(model);
            }
            _ => return Err(UnsupportedError::FeatureType.into()),
        }
    }
    if position != tail.len() {
        return Err(FormatError::TrailingBytes.into());
    }
    Ok(Parts { ctr: ctr.unwrap_or_default(), text })
}

fn read_ctr_data(
    tail: &[u8],
    options: &LoadOptions,
) -> Result<(Vec<(CtrBaseKey, CtrTable)>, usize), Error> {
    let (count, mut position) = read_u32(tail, 0_usize)?;
    let count = usize::try_from(count).map_err(|_error| FormatError::LimitExceeded)?;
    if count > options.max_ctr_tables() {
        return Err(FormatError::LimitExceeded.into());
    }
    let remaining = tail.len().checked_sub(position).ok_or(FormatError::Truncated)?;
    let minimum = count.checked_mul(4_usize).ok_or(FormatError::LimitExceeded)?;
    if remaining < minimum {
        return Err(FormatError::Truncated.into());
    }
    let mut tables = Vec::new();
    tables.try_reserve_exact(count).map_err(|_error| FormatError::LimitExceeded)?;
    for _table in 0_usize..count {
        let (size, next) = read_u32(tail, position)?;
        let size = usize::try_from(size).map_err(|_error| FormatError::LimitExceeded)?;
        let end = next.checked_add(size).ok_or(FormatError::LimitExceeded)?;
        let slice = tail.get(next..end).ok_or(FormatError::Truncated)?;
        position = end;
        let (key, table) = read_ctr_table(slice, options)?;
        tables.push((key, table));
    }
    Ok((tables, position))
}

fn read_u32(bytes: &[u8], position: usize) -> Result<(u32, usize), FormatError> {
    let end = position.checked_add(4).ok_or(FormatError::Truncated)?;
    let slice = bytes.get(position..end).ok_or(FormatError::Truncated)?;
    let array: [u8; 4] = slice.try_into().map_err(|_error| FormatError::Truncated)?;
    Ok((u32::from_le_bytes(array), end))
}

fn read_ctr_table(slice: &[u8], options: &LoadOptions) -> Result<(CtrBaseKey, CtrTable), Error> {
    let buffer = Buffer::new(slice);
    let root = buffer.root()?;
    let base = buffer.table_field(root, 0_usize)?.ok_or(FormatError::MissingField)?;
    let key = read_base_key(buffer, base, options)?;
    let indexes = buffer.vector(root, 1_usize, 1_usize)?;
    let indexes = match indexes {
        Some(vector) => buffer.raw_bytes(vector)?,
        None => &[],
    };
    if indexes.len() % 12_usize != 0 {
        return Err(FormatError::Truncated.into());
    }
    let entry_count = indexes.len() / 12;
    if entry_count > options.max_ctr_buckets() {
        return Err(FormatError::LimitExceeded.into());
    }
    let blob = buffer.vector(root, 2_usize, 1_usize)?;
    let blob = match blob {
        Some(vector) => buffer.raw_bytes(vector)?,
        None => &[],
    };
    let counter_denominator = buffer.i32_field(root, 3_usize)?.unwrap_or(0_i32);
    let classes = buffer.i32_field(root, 4_usize)?.unwrap_or(0_i32);
    let values = parse_blob(blob, key.ctr_type, classes, options.max_ctr_buckets())?;
    let mut entries = Vec::new();
    entries.try_reserve_exact(entry_count).map_err(|_error| FormatError::LimitExceeded)?;
    for chunk in indexes.chunks_exact(12) {
        let hash = chunk.get(0_usize..8_usize).ok_or(FormatError::Truncated)?;
        let hash: [u8; 8] = hash.try_into().map_err(|_error| FormatError::Truncated)?;
        let hash = u64::from_le_bytes(hash);
        if hash == u64::MAX {
            continue;
        }
        let index = chunk.get(8_usize..12_usize).ok_or(FormatError::Truncated)?;
        let index: [u8; 4] = index.try_into().map_err(|_error| FormatError::Truncated)?;
        entries.push((hash, u32::from_le_bytes(index)));
    }
    let table = CtrTable::new(entries, values, counter_denominator)?;
    Ok((key, table))
}

fn read_base_key(
    buffer: Buffer<'_>,
    base: Table,
    options: &LoadOptions,
) -> Result<CtrBaseKey, Error> {
    let combination = buffer.table_field(base, 0_usize)?.ok_or(FormatError::MissingField)?;
    let projection = read_projection(buffer, combination, options)?;
    let ctr_type = CtrType::from_u8(buffer.u8_field(base, 1_usize)?.unwrap_or(0_u8))?;
    let classifier = buffer.i32_field(base, 2_usize)?.unwrap_or(0_i32);
    let target_classifier =
        u32::try_from(classifier).map_err(|_error| FormatError::UnexpectedType)?;
    Ok(CtrBaseKey {
        cats: projection.cats,
        floats: projection
            .floats
            .iter()
            .map(|(index, border)| (*index, border.get().to_bits()))
            .collect(),
        one_hots: projection.one_hots,
        ctr_type,
        target_classifier,
    })
}

fn parse_blob(
    blob: &[u8],
    ctr_type: CtrType,
    classes: i32,
    max_buckets: usize,
) -> Result<CtrValues, Error> {
    if ctr_type.is_mean() {
        if blob.len() % 8_usize != 0 {
            return Err(FormatError::Truncated.into());
        }
        let buckets = blob.len() / 8;
        if buckets > max_buckets {
            return Err(FormatError::LimitExceeded.into());
        }
        let mut values = Vec::with_capacity(buckets);
        for chunk in blob.chunks_exact(8) {
            let sum = chunk.get(0_usize..4_usize).ok_or(FormatError::Truncated)?;
            let sum: [u8; 4] = sum.try_into().map_err(|_error| FormatError::Truncated)?;
            let count = chunk.get(4_usize..8_usize).ok_or(FormatError::Truncated)?;
            let count: [u8; 4] = count.try_into().map_err(|_error| FormatError::Truncated)?;
            let sum = f32::from_le_bytes(sum);
            if !sum.is_finite() {
                return Err(FormatError::NonFiniteValue.into());
            }
            values.push(crate::ctr::CtrMean { sum, count: i32::from_le_bytes(count) });
        }
        return Ok(CtrValues::Mean(values));
    }
    if ctr_type.is_counter() {
        if blob.len() % 4_usize != 0 {
            return Err(FormatError::Truncated.into());
        }
        let buckets = blob.len() / 4;
        if buckets > max_buckets {
            return Err(FormatError::LimitExceeded.into());
        }
        let mut values = Vec::with_capacity(buckets);
        for chunk in blob.chunks_exact(4) {
            let value: [u8; 4] = chunk.try_into().map_err(|_error| FormatError::Truncated)?;
            values.push(i32::from_le_bytes(value));
        }
        return Ok(CtrValues::Count(values));
    }
    if classes < 2_i32 {
        return Err(FormatError::TreeShape.into());
    }
    let classes = usize::try_from(classes).map_err(|_error| FormatError::LimitExceeded)?;
    let stride = classes.checked_mul(4).ok_or(FormatError::LimitExceeded)?;
    if stride == 0_usize || blob.len() % stride != 0 {
        return Err(FormatError::Truncated.into());
    }
    let buckets = blob.len() / stride;
    if buckets > max_buckets {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut counts = Vec::with_capacity(blob.len() / 4);
    for chunk in blob.chunks_exact(4) {
        let value: [u8; 4] = chunk.try_into().map_err(|_error| FormatError::Truncated)?;
        counts.push(i32::from_le_bytes(value));
    }
    Ok(CtrValues::History { counts, classes })
}

fn read_projection(
    buffer: Buffer<'_>,
    table: Table,
    options: &LoadOptions,
) -> Result<RawProjection, Error> {
    let mut projection =
        RawProjection { cats: Vec::new(), floats: Vec::new(), one_hots: Vec::new() };
    if let Some(vector) = buffer.vector(table, 0_usize, 4_usize)? {
        if vector.len() > options.max_features() {
            return Err(FormatError::LimitExceeded.into());
        }
        for index in 0_usize..vector.len() {
            let value = buffer.i32_element(vector, index)?;
            projection
                .cats
                .push(usize::try_from(value).map_err(|_error| FormatError::UnexpectedType)?);
        }
    }
    if let Some(vector) = buffer.vector(table, 1_usize, 8_usize)? {
        if vector.len() > options.max_features() {
            return Err(FormatError::LimitExceeded.into());
        }
        for index in 0_usize..vector.len() {
            let feature = buffer.struct_i32(vector, index, 0_usize)?;
            let border = buffer.struct_f32(vector, index, 4_usize)?;
            let feature = usize::try_from(feature).map_err(|_error| FormatError::UnexpectedType)?;
            projection.floats.push((feature, Border::new(f64::from(border))?));
        }
    }
    if let Some(vector) = buffer.vector(table, 2_usize, 8_usize)? {
        if vector.len() > options.max_features() {
            return Err(FormatError::LimitExceeded.into());
        }
        for index in 0_usize..vector.len() {
            let feature = buffer.struct_i32(vector, index, 0_usize)?;
            let value = buffer.struct_i32(vector, index, 4_usize)?;
            let feature = usize::try_from(feature).map_err(|_error| FormatError::UnexpectedType)?;
            projection.one_hots.push((feature, u32_bits(value)));
        }
    }
    Ok(projection)
}

const fn u32_bits(value: i32) -> u32 {
    u32::from_le_bytes(value.to_le_bytes())
}

#[derive(Default)]
struct ModelInfo<'input> {
    params: Option<&'input str>,
    class_params: Option<&'input str>,
    multiclass_params: Option<&'input str>,
}

fn read_model_info(buffer: Buffer<'_>, root: Table) -> Result<ModelInfo<'_>, Error> {
    let mut info = ModelInfo::default();
    let Some(vector) = buffer.vector(root, 2_usize, 4_usize)? else {
        return Ok(info);
    };
    for index in 0_usize..vector.len() {
        let entry = buffer.table_element(vector, index)?;
        let key = buffer.string(entry, 0_usize)?.ok_or(FormatError::MissingField)?;
        let value = buffer.string(entry, 1_usize)?.ok_or(FormatError::MissingField)?;
        info.insert(key, value)?;
    }
    Ok(info)
}

impl<'input> ModelInfo<'input> {
    fn insert(&mut self, key: &str, value: &'input str) -> Result<(), FormatError> {
        let slot = match key {
            "params" => &mut self.params,
            "class_params" => &mut self.class_params,
            "multiclass_params" => &mut self.multiclass_params,
            _ => return Ok(()),
        };
        if slot.is_some() {
            return Err(FormatError::DuplicateKey);
        }
        *slot = Some(value);
        Ok(())
    }
}

fn parse_loss(params: Option<&str>, options: &LoadOptions) -> Result<Loss, Error> {
    let Some(text) = params else {
        return Ok(Loss::Unknown);
    };
    let document = json::value::parse_with_options(text, options)?;
    json::loss_from_params(document.as_object()?)
}

/// `ApproxDimension` (field 0 of `TModelTrees`) is the number of values one
/// prediction produces. CatBoost defaults it to one.
fn read_dimension(buffer: Buffer<'_>, table: Table, options: &LoadOptions) -> Result<usize, Error> {
    let value = buffer.i32_field(table, 0_usize)?.unwrap_or(1_i32);
    let dimension = usize::try_from(value).map_err(|_error| FormatError::TreeShape)?;
    if dimension == 0 {
        return Err(FormatError::TreeShape.into());
    }
    if dimension > options.max_approx_dimension() {
        return Err(FormatError::LimitExceeded.into());
    }
    Ok(dimension)
}

/// Reject the structures this crate deliberately does not read, before any
/// feature vector is sized.
fn reject_unsupported_tables(buffer: Buffer<'_>, table: Table) -> Result<(), Error> {
    if non_empty_vector(buffer, table, 18_usize)? {
        return Err(UnsupportedError::FeatureType.into());
    }
    for index in [10_usize, 11_usize] {
        if non_empty_vector(buffer, table, index)? {
            return Err(UnsupportedError::TreeType.into());
        }
    }
    Ok(())
}

fn non_empty_vector(buffer: Buffer<'_>, table: Table, index: usize) -> Result<bool, Error> {
    Ok(buffer.vector(table, index, 4_usize)?.is_some_and(|vector| vector.len() > 0_usize))
}

fn read_features(
    buffer: Buffer<'_>,
    table: Table,
    options: &LoadOptions,
) -> Result<FeatureSpec, Error> {
    let floats = read_float_features(buffer, table, options)?;
    let cats = read_cat_features(buffer, table, options)?;
    let one_hots = read_one_hot_features(buffer, table, options)?;
    let ctrs = read_ctr_features(buffer, table, options)?;
    let texts = read_text_features(buffer, table, options)?;
    let estimated = read_estimated_features(buffer, table, options)?;
    Ok(FeatureSpec { floats, cats, one_hots, ctrs, texts, estimated })
}

fn read_text_features(
    buffer: Buffer<'_>,
    table: Table,
    options: &LoadOptions,
) -> Result<Vec<TextSpec>, Error> {
    let Some(vector) = buffer.vector(table, 12_usize, 4_usize)? else {
        return Ok(Vec::new());
    };
    if vector.len() > options.max_features() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut features = Vec::with_capacity(vector.len());
    for position in 0_usize..vector.len() {
        let feature = buffer.table_element(vector, position)?;
        let index = buffer.i32_field(feature, 0_usize)?.unwrap_or(-1_i32);
        let index = usize::try_from(index).map_err(|_error| FormatError::UnexpectedType)?;
        let flat = buffer.i32_field(feature, 1_usize)?.unwrap_or(-1_i32);
        let flat = usize::try_from(flat).map_err(|_error| FormatError::UnexpectedType)?;
        if index >= options.max_features() || flat >= options.max_features() {
            return Err(FormatError::LimitExceeded.into());
        }
        let name = feature_name(buffer, feature, 2_usize)?;
        features.push(TextSpec { index, flat, name });
    }
    Ok(features)
}

fn read_estimated_features(
    buffer: Buffer<'_>,
    table: Table,
    options: &LoadOptions,
) -> Result<Vec<EstimatedSpec>, Error> {
    let Some(vector) = buffer.vector(table, 13_usize, 4_usize)? else {
        return Ok(Vec::new());
    };
    if vector.len() > options.max_features() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut features = Vec::with_capacity(vector.len());
    let mut borders = BorderCounter::new(options.max_borders());
    for position in 0_usize..vector.len() {
        let feature = buffer.table_element(vector, position)?;
        let source = buffer.i32_field(feature, 0_usize)?.unwrap_or(-1_i32);
        let text_index = usize::try_from(source).map_err(|_error| FormatError::UnexpectedType)?;
        let guid = buffer.struct_field(feature, 1_usize, 16)?.ok_or(FormatError::MissingField)?;
        let calcer = crate::text::Guid::from_bytes(guid)?;
        let local = buffer.i32_field(feature, 2_usize)?.unwrap_or(-1_i32);
        let local_id = usize::try_from(local).map_err(|_error| FormatError::UnexpectedType)?;
        let source_type = buffer.u8_field(feature, 4_usize)?.unwrap_or(0_u8);
        if source_type != 0 {
            return Err(UnsupportedError::FeatureType.into());
        }
        let feature_borders = read_borders(buffer, feature, 3_usize, &mut borders)?;
        features.push(EstimatedSpec { text_index, calcer, local_id, borders: feature_borders });
    }
    Ok(features)
}

/// Read a feature's `FeatureId` field. CatBoost writes an empty string for an
/// unnamed feature, which the public map reports as `None`.
fn feature_name(
    buffer: Buffer<'_>,
    table: Table,
    field: usize,
) -> Result<Option<String>, FormatError> {
    Ok(buffer.string(table, field)?.filter(|name| !name.is_empty()).map(str::to_owned))
}

fn read_float_features(
    buffer: Buffer<'_>,
    table: Table,
    options: &LoadOptions,
) -> Result<Vec<FloatSpec>, Error> {
    let Some(vector) = buffer.vector(table, 5_usize, 4_usize)? else {
        return Ok(Vec::new());
    };
    if vector.len() > options.max_features() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut features = Vec::with_capacity(vector.len());
    let mut borders = BorderCounter::new(options.max_borders());
    for index in 0_usize..vector.len() {
        let feature = buffer.table_element(vector, index)?;
        let position = buffer.i32_field(feature, 1_usize)?.unwrap_or(-1_i32);
        let position = usize::try_from(position).map_err(|_error| FormatError::UnexpectedType)?;
        let flat = buffer.i32_field(feature, 2_usize)?.unwrap_or(-1_i32);
        let flat = usize::try_from(flat).map_err(|_error| FormatError::UnexpectedType)?;
        if position >= options.max_features() || flat >= options.max_features() {
            return Err(FormatError::LimitExceeded.into());
        }
        let treatment = buffer.u8_field(feature, 5_usize)?.unwrap_or(0_u8);
        let nan_mode = nan_mode(treatment)?;
        let name = feature_name(buffer, feature, 4_usize)?;
        let feature_borders = read_borders(buffer, feature, 3_usize, &mut borders)?;
        features.push(FloatSpec {
            index: position,
            flat,
            nan_mode,
            name,
            borders: feature_borders,
        });
    }
    Ok(features)
}

fn read_cat_features(
    buffer: Buffer<'_>,
    table: Table,
    options: &LoadOptions,
) -> Result<Vec<CatSpec>, Error> {
    let Some(vector) = buffer.vector(table, 4_usize, 4_usize)? else {
        return Ok(Vec::new());
    };
    if vector.len() > options.max_features() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut features = Vec::with_capacity(vector.len());
    for index in 0_usize..vector.len() {
        let feature = buffer.table_element(vector, index)?;
        let position = buffer.i32_field(feature, 0_usize)?.unwrap_or(-1_i32);
        let position = usize::try_from(position).map_err(|_error| FormatError::UnexpectedType)?;
        let flat = buffer.i32_field(feature, 1_usize)?.unwrap_or(-1_i32);
        let flat = usize::try_from(flat).map_err(|_error| FormatError::UnexpectedType)?;
        if position >= options.max_features() || flat >= options.max_features() {
            return Err(FormatError::LimitExceeded.into());
        }
        let name = feature_name(buffer, feature, 2_usize)?;
        features.push(CatSpec { index: position, flat, name });
    }
    Ok(features)
}

fn read_one_hot_features(
    buffer: Buffer<'_>,
    table: Table,
    options: &LoadOptions,
) -> Result<Vec<OneHotSpec>, Error> {
    let Some(vector) = buffer.vector(table, 6_usize, 4_usize)? else {
        return Ok(Vec::new());
    };
    if vector.len() > options.max_features() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut features = Vec::with_capacity(vector.len());
    let mut total_values = 0_usize;
    for index in 0_usize..vector.len() {
        let feature = buffer.table_element(vector, index)?;
        let cat_index = buffer.i32_field(feature, 0_usize)?.unwrap_or(-1_i32);
        let cat_index = usize::try_from(cat_index).map_err(|_error| FormatError::UnexpectedType)?;
        let Some(values) = buffer.vector(feature, 1_usize, 4_usize)? else {
            features.push(OneHotSpec { cat_index, values: Vec::new() });
            continue;
        };
        total_values = total_values.checked_add(values.len()).ok_or(FormatError::LimitExceeded)?;
        if total_values > options.max_categorical_values() {
            return Err(FormatError::LimitExceeded.into());
        }
        let mut hashes = Vec::with_capacity(values.len());
        for position in 0_usize..values.len() {
            hashes.push(u32_bits(buffer.i32_element(values, position)?));
        }
        features.push(OneHotSpec { cat_index, values: hashes });
    }
    Ok(features)
}

fn read_ctr_features(
    buffer: Buffer<'_>,
    table: Table,
    options: &LoadOptions,
) -> Result<Vec<CtrSpec>, Error> {
    let Some(vector) = buffer.vector(table, 7_usize, 4_usize)? else {
        return Ok(Vec::new());
    };
    if vector.len() > options.max_ctr_features() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut features = Vec::with_capacity(vector.len());
    let mut borders = BorderCounter::new(options.max_borders());
    for index in 0_usize..vector.len() {
        let feature = buffer.table_element(vector, index)?;
        let ctr = buffer.table_field(feature, 0_usize)?.ok_or(FormatError::MissingField)?;
        let base = buffer.table_field(ctr, 0_usize)?.ok_or(FormatError::MissingField)?;
        let combination = buffer.table_field(base, 0_usize)?.ok_or(FormatError::MissingField)?;
        let projection = read_projection(buffer, combination, options)?;
        let ctr_type = CtrType::from_u8(buffer.u8_field(base, 1_usize)?.unwrap_or(0_u8))?;
        let classifier = buffer.i32_field(base, 2_usize)?.unwrap_or(0_i32);
        let target_classifier =
            u32::try_from(classifier).map_err(|_error| FormatError::UnexpectedType)?;
        let target_border = buffer.i32_field(ctr, 1_usize)?.unwrap_or(0_i32);
        let target_border =
            usize::try_from(target_border).map_err(|_error| FormatError::UnexpectedType)?;
        let prior_num = buffer.f32_field(ctr, 2_usize)?.unwrap_or(0.0_f32);
        let prior_denom = buffer.f32_field(ctr, 3_usize)?.unwrap_or(1.0_f32);
        let shift = buffer.f32_field(ctr, 4_usize)?.unwrap_or(0.0_f32);
        let scale = buffer.f32_field(ctr, 5_usize)?.unwrap_or(1.0_f32);
        let feature_borders = read_borders(buffer, feature, 1_usize, &mut borders)?;
        features.push(CtrSpec {
            projection,
            ctr_type,
            target_classifier,
            target_border,
            prior_num,
            prior_denom,
            shift,
            scale,
            borders: feature_borders,
        });
    }
    Ok(features)
}

struct BorderCounter {
    total: usize,
    limit: usize,
}

impl BorderCounter {
    const fn new(limit: usize) -> Self {
        Self { total: 0, limit }
    }
}

fn read_borders(
    buffer: Buffer<'_>,
    table: Table,
    field: usize,
    counter: &mut BorderCounter,
) -> Result<Vec<Border>, Error> {
    let Some(vector) = buffer.vector(table, field, 4_usize)? else {
        return Ok(Vec::new());
    };
    counter.total = counter.total.checked_add(vector.len()).ok_or(FormatError::LimitExceeded)?;
    if counter.total > counter.limit {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut borders = Vec::with_capacity(vector.len());
    for index in 0_usize..vector.len() {
        let value = buffer.f32_element(vector, index)?;
        borders.push(Border::new(f64::from(value))?);
    }
    Ok(borders)
}

/// The model stores three treatments (`AsIs`, `AsFalse`, `AsTrue`). A value outside the enum
/// belongs to a newer CatBoost: the model is well formed but unsupported, not corrupt.
const fn nan_mode(treatment: u8) -> Result<NanMode, UnsupportedError> {
    match treatment {
        0_u8 | 1_u8 => Ok(NanMode::Min),
        2_u8 => Ok(NanMode::Max),
        _ => Err(UnsupportedError::FeatureType),
    }
}

struct Forest {
    sizes: Vec<usize>,
    offsets: Vec<usize>,
    splits: Vec<i32>,
    leaves: Vec<f64>,
}

fn read_forest(
    buffer: Buffer<'_>,
    table: Table,
    dimension: usize,
    options: &LoadOptions,
) -> Result<RawForest, Error> {
    let sizes = read_sizes(buffer, table, options)?;
    let offsets = read_offsets(buffer, table, &sizes, options)?;
    let splits = read_splits(buffer, table, &sizes)?;
    let leaves = read_leaves(buffer, table, &sizes, dimension)?;
    let forest = Forest { sizes, offsets, splits, leaves };
    build_forest(forest, dimension)
}

fn build_forest(forest: Forest, dimension: usize) -> Result<RawForest, Error> {
    let mut trees = Vec::with_capacity(forest.sizes.len());
    let mut leaf_offset = 0_usize;
    for (tree_index, depth) in forest.sizes.iter().copied().enumerate() {
        let start = *forest.offsets.get(tree_index).ok_or(FormatError::TreeShape)?;
        let mut splits = Vec::with_capacity(depth);
        for level in 0_usize..depth {
            let position = start.checked_add(level).ok_or(FormatError::TreeShape)?;
            let raw = *forest.splits.get(position).ok_or(FormatError::TreeShape)?;
            splits.push(usize::try_from(raw).map_err(|_error| FormatError::TreeShape)?);
        }
        let count = leaf_count(depth)?.checked_mul(dimension).ok_or(FormatError::LimitExceeded)?;
        leaf_offset = leaf_offset.checked_add(count).ok_or(FormatError::TreeShape)?;
        trees.push(RawTree { splits });
    }
    if leaf_offset != forest.leaves.len() {
        return Err(FormatError::TreeShape.into());
    }
    Ok(RawForest { trees, leaves: forest.leaves })
}

fn read_sizes(
    buffer: Buffer<'_>,
    table: Table,
    options: &LoadOptions,
) -> Result<Vec<usize>, Error> {
    let Some(vector) = buffer.vector(table, 2_usize, 4_usize)? else {
        return Ok(Vec::new());
    };
    if vector.len() > options.max_trees() {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut sizes = Vec::with_capacity(vector.len());
    for index in 0_usize..vector.len() {
        let value = buffer.i32_element(vector, index)?;
        let depth = usize::try_from(value).map_err(|_error| FormatError::TreeShape)?;
        if depth > options.max_depth() {
            return Err(FormatError::LimitExceeded.into());
        }
        sizes.push(depth);
    }
    Ok(sizes)
}

/// Tree start offsets are derivable from the sizes; the schema marks the stored vector as
/// optional ("unnecessary, but useful for zero copy"). Derive them and, when the vector is
/// present, require it to agree instead of trusting it.
fn read_offsets(
    buffer: Buffer<'_>,
    table: Table,
    sizes: &[usize],
    options: &LoadOptions,
) -> Result<Vec<usize>, Error> {
    let derived = derive_offsets(sizes)?;
    let values = read_i32_vector(buffer, table, 3_usize, options.max_trees())?;
    if values.is_empty() {
        return Ok(derived);
    }
    if values.len() != sizes.len() {
        return Err(FormatError::TreeShape.into());
    }
    for (value, offset) in values.iter().zip(&derived) {
        let declared = usize::try_from(*value).map_err(|_error| FormatError::TreeShape)?;
        if declared != *offset {
            return Err(FormatError::TreeShape.into());
        }
    }
    Ok(derived)
}

fn derive_offsets(sizes: &[usize]) -> Result<Vec<usize>, FormatError> {
    let mut offsets = Vec::with_capacity(sizes.len());
    let mut start = 0_usize;
    for depth in sizes {
        offsets.push(start);
        start = start.checked_add(*depth).ok_or(FormatError::LimitExceeded)?;
    }
    Ok(offsets)
}

fn read_i32_vector(
    buffer: Buffer<'_>,
    table: Table,
    index: usize,
    limit: usize,
) -> Result<Vec<i32>, Error> {
    let Some(vector) = buffer.vector(table, index, 4_usize)? else {
        return Ok(Vec::new());
    };
    if vector.len() > limit {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut values = Vec::with_capacity(vector.len());
    for position in 0_usize..vector.len() {
        values.push(buffer.i32_element(vector, position)?);
    }
    Ok(values)
}

fn read_splits(buffer: Buffer<'_>, table: Table, sizes: &[usize]) -> Result<Vec<i32>, Error> {
    let expected = sizes
        .iter()
        .try_fold(0_usize, |sum, depth| sum.checked_add(*depth))
        .ok_or(FormatError::LimitExceeded)?;
    let Some(vector) = buffer.vector(table, 1_usize, 4_usize)? else {
        return if expected == 0_usize {
            Ok(Vec::new())
        } else {
            Err(FormatError::TreeShape.into())
        };
    };
    if vector.len() != expected {
        return Err(FormatError::TreeShape.into());
    }
    let mut splits = Vec::with_capacity(expected);
    for position in 0_usize..vector.len() {
        splits.push(buffer.i32_element(vector, position)?);
    }
    Ok(splits)
}

fn read_leaves(
    buffer: Buffer<'_>,
    table: Table,
    sizes: &[usize],
    dimension: usize,
) -> Result<Vec<f64>, Error> {
    let expected = sizes.iter().try_fold(0_usize, |sum, depth| {
        let count = leaf_count(*depth)?.checked_mul(dimension).ok_or(FormatError::LimitExceeded)?;
        sum.checked_add(count).ok_or(FormatError::LimitExceeded)
    })?;
    let Some(vector) = buffer.vector(table, 8_usize, 8_usize)? else {
        return if expected == 0_usize {
            Ok(Vec::new())
        } else {
            Err(FormatError::TreeShape.into())
        };
    };
    if vector.len() != expected {
        return Err(FormatError::TreeShape.into());
    }
    let mut leaves = Vec::with_capacity(expected);
    for position in 0_usize..vector.len() {
        let value = buffer.f64_element(vector, position)?;
        if !value.is_finite() {
            return Err(FormatError::NonFiniteValue.into());
        }
        leaves.push(value);
    }
    Ok(leaves)
}

fn read_scale_and_bias(
    buffer: Buffer<'_>,
    table: Table,
    dimension: usize,
) -> Result<ScaleAndBias, Error> {
    let scale = buffer.f64_field(table, 14_usize)?.unwrap_or(1.0_f64);
    let fallback = buffer.f64_field(table, 15_usize)?.unwrap_or(0.0_f64);
    let multi_bias = buffer.vector(table, 16_usize, 8_usize)?;
    let bias = match multi_bias {
        Some(vector) if vector.len() > 0_usize => {
            if vector.len() != dimension {
                return Err(FormatError::TreeShape.into());
            }
            let mut bias = Vec::with_capacity(dimension);
            for index in 0_usize..dimension {
                bias.push(buffer.f64_element(vector, index)?);
            }
            bias
        }
        Some(_) | None => {
            if dimension != 1 && fallback != 0.0_f64 {
                return Err(FormatError::TreeShape.into());
            }
            vec![fallback; dimension]
        }
    };
    Ok(ScaleAndBias::with_bias(scale, bias)?)
}

fn leaf_count(depth: usize) -> Result<usize, FormatError> {
    let shift = u32::try_from(depth).map_err(|_error| FormatError::LimitExceeded)?;
    1_usize.checked_shl(shift).ok_or(FormatError::LimitExceeded)
}

#[cfg(test)]
mod tests {
    #![expect(clippy::expect_used, reason = "in tests a panic is a failed test")]

    use std::fs;

    use super::flatbuffers::Buffer;
    use super::{
        ModelInfo, derive_offsets, feature_name, nan_mode, parse_blob, read_ctr_data,
        read_dimension, read_tables, reject_unsupported_tables,
    };
    use crate::ctr::CtrType;
    use crate::error::{Error, FormatError, UnsupportedError};
    use crate::limits::{FLATBUFFERS_MAX_BUFFER_SIZE, LoadOptions, MAX_APPROX_DIMENSION};
    use crate::loss::Loss;
    use crate::types::NanMode;

    fn read(bytes: &[u8]) -> Result<crate::Model, Error> {
        super::read(bytes, &LoadOptions::default())
    }

    const FIXTURE: &str =
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1/float-shallow/model.cbm");
    const MULTICLASS: &str =
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1/multiclass/model.cbm");

    fn fixture() -> Vec<u8> {
        fs::read(FIXTURE).expect("fixture is readable")
    }

    fn element_position(bytes: &[u8], field: usize) -> usize {
        let core = bytes.get(8_usize..).expect("core is present");
        let buffer = Buffer::new(core);
        let root = buffer.root().expect("root is valid");
        let trees = buffer
            .table_field(root, 1_usize)
            .expect("trees are readable")
            .expect("trees are present");
        let vector = buffer
            .vector(trees, field, 4_usize)
            .expect("vector is readable")
            .expect("vector is present");
        vector.start().checked_add(8_usize).expect("core offset fits")
    }

    fn mutate_i32(bytes: &mut [u8], field: usize, index: usize, value: i32) {
        let start = element_position(bytes, field);
        let offset = index.checked_mul(4_usize).expect("element offset fits");
        let position = start.checked_add(offset).expect("element position fits");
        bytes
            .get_mut(position..position + 4)
            .expect("element is in range")
            .copy_from_slice(&value.to_le_bytes());
    }

    /// Rewrite the declared length of a `TModelTrees` vector; the elements behind it are ignored
    /// by a reader that rejects the length, so the value only has to fit the buffer.
    fn mutate_vector_length(bytes: &mut [u8], field: usize, element_size: usize, length: u32) {
        let core = bytes.get(8_usize..).expect("core is present");
        let buffer = Buffer::new(core);
        let root = buffer.root().expect("root is valid");
        let trees = buffer
            .table_field(root, 1_usize)
            .expect("trees are readable")
            .expect("trees are present");
        let vector = buffer
            .vector(trees, field, element_size)
            .expect("vector is readable")
            .expect("vector is present");
        let position = vector.start().checked_add(4_usize).expect("length field fits");
        bytes
            .get_mut(position..position + 4_usize)
            .expect("length field is in range")
            .copy_from_slice(&length.to_le_bytes());
    }

    /// Blank a `TModelTrees` field in its vtable so the reader sees the field as absent.
    fn blank_tree_field(bytes: &mut [u8], field: usize) {
        let core = bytes.get(8_usize..).expect("core is present");
        let buffer = Buffer::new(core);
        let root = buffer.root().expect("root is valid");
        let trees = buffer
            .table_field(root, 1_usize)
            .expect("trees are readable")
            .expect("trees are present");
        let entry =
            trees.vtable().checked_add(4_usize).and_then(|base| base.checked_add(field * 2_usize));
        let position =
            entry.expect("vtable entry fits").checked_add(8_usize).expect("file offset fits");
        bytes
            .get_mut(position..position + 2_usize)
            .expect("vtable entry is in range")
            .copy_from_slice(&0_u16.to_le_bytes());
    }

    fn mutate_f64(bytes: &mut [u8], field: usize, value: f64) {
        let start = element_position(bytes, field);
        bytes
            .get_mut(start..start + 8)
            .expect("element is in range")
            .copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn reads_a_float_model_from_the_container() {
        let model = read(&fixture()).expect("fixture is valid");
        assert_eq!(model.trees(), 20, "fixture has twenty trees");
        assert_eq!(model.features().len(), 5, "fixture has five features");
        assert_eq!(model.loss(), Loss::Logloss, "fixture loss is Logloss");
        assert_eq!(model.features().name(0), None, "the fixture has no feature names");
    }

    #[test]
    fn reads_a_feature_id_from_a_flatbuffer_table() {
        // A root table with field 4 holding a `uoffset` to the string "hi".
        let bytes = [
            20, 0, 0, 0, // root table at 20
            14, 0, 8, 0, // vtable: size 14, object size 8
            0, 0, 0, 0, 0, 0, 0, 0, // fields 0..3 absent
            4, 0, // field 4 at table + 4
            0, 0, // padding
            16, 0, 0, 0, // table soffset: 20 - 16 = 4
            4, 0, 0, 0, // field 4: string at 24 + 4 = 28
            2, 0, 0, 0, // string length
            b'h', b'i', 0, // string and terminator
        ];
        let buffer = Buffer::new(&bytes);
        let root = buffer.root().expect("root is valid");
        assert_eq!(feature_name(buffer, root, 4).expect("name is readable").as_deref(), Some("hi"));
        assert_eq!(feature_name(buffer, root, 0).expect("field is absent"), None);
    }

    #[test]
    fn a_short_container_is_truncated() {
        assert!(matches!(read(b""), Err(Error::Format(FormatError::Truncated))));
        assert!(matches!(read(b"CBM1"), Err(Error::Format(FormatError::Truncated))));
    }

    #[test]
    fn an_unknown_signature_is_rejected() {
        assert!(matches!(read(b"NOPE\0\0\0\0"), Err(Error::Format(FormatError::UnknownSignature))));
    }

    #[test]
    fn a_core_size_that_does_not_fit_is_truncated() {
        let mut bytes = fixture();
        let size = u32::try_from(bytes.len() + 1).expect("fixture length fits in u32");
        bytes
            .get_mut(4_usize..8_usize)
            .expect("header is present")
            .copy_from_slice(&size.to_le_bytes());
        assert!(matches!(read(&bytes), Err(Error::Format(FormatError::Truncated))));
    }

    #[test]
    fn a_core_size_above_the_limit_is_rejected() {
        let mut bytes = fixture();
        bytes
            .get_mut(4_usize..8_usize)
            .expect("header is present")
            .copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(read(&bytes), Err(Error::Format(FormatError::LimitExceeded))));
    }

    #[test]
    fn the_core_limit_is_the_flatbuffers_maximum() {
        let mut bytes = fixture();
        let over = u32::try_from(FLATBUFFERS_MAX_BUFFER_SIZE + 1_usize)
            .expect("one above the limit fits u32");
        bytes
            .get_mut(4_usize..8_usize)
            .expect("header is present")
            .copy_from_slice(&over.to_le_bytes());
        assert!(
            matches!(read(&bytes), Err(Error::Format(FormatError::LimitExceeded))),
            "one byte above the FlatBuffers maximum is rejected by the limit"
        );
        let at_limit =
            u32::try_from(FLATBUFFERS_MAX_BUFFER_SIZE).expect("the FlatBuffers maximum fits u32");
        bytes
            .get_mut(4_usize..8_usize)
            .expect("header is present")
            .copy_from_slice(&at_limit.to_le_bytes());
        assert!(
            matches!(read(&bytes), Err(Error::Format(FormatError::Truncated))),
            "the FlatBuffers maximum itself passes the limit and fails as truncated input"
        );
    }

    #[test]
    fn trailing_bytes_are_rejected() {
        let mut bytes = fixture();
        bytes.push(0);
        assert!(matches!(read(&bytes), Err(Error::Format(FormatError::TrailingBytes))));
    }

    #[test]
    fn an_unknown_core_version_is_unsupported() {
        let mut bytes = fixture();
        let needle = b"FlabuffersModel_v1";
        let position = bytes
            .windows(needle.len())
            .position(|window| window == needle)
            .expect("version string is present");
        let byte = bytes.get_mut(position).expect("version byte is in range");
        *byte = b'X';
        assert!(matches!(
            read(&bytes),
            Err(Error::Unsupported(UnsupportedError::ContainerVersion))
        ));
    }

    #[test]
    fn a_tree_deeper_than_the_limit_is_rejected() {
        let mut bytes = fixture();
        mutate_i32(&mut bytes, 2_usize, 0_usize, 17_i32);
        assert!(matches!(read(&bytes), Err(Error::Format(FormatError::LimitExceeded))));
    }

    #[test]
    fn a_split_count_that_disagrees_with_the_sizes_is_rejected() {
        let mut bytes = fixture();
        mutate_i32(&mut bytes, 2_usize, 0_usize, 1_i32);
        assert!(matches!(read(&bytes), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn a_split_outside_the_bin_table_is_rejected() {
        let mut bytes = fixture();
        mutate_i32(&mut bytes, 1_usize, 0_usize, i32::MAX);
        assert!(matches!(read(&bytes), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn a_non_finite_leaf_is_rejected() {
        let mut bytes = fixture();
        mutate_f64(&mut bytes, 8_usize, f64::NAN);
        assert!(matches!(read(&bytes), Err(Error::Format(FormatError::NonFiniteValue))));
    }

    #[test]
    fn a_non_symmetric_tree_is_unsupported() {
        let mut core = vec![0_u8; 48];
        core.get_mut(0_usize..4_usize)
            .expect("root field is in range")
            .copy_from_slice(&32_u32.to_le_bytes());
        core.get_mut(4_usize..6_usize)
            .expect("vtable size is in range")
            .copy_from_slice(&26_u16.to_le_bytes());
        core.get_mut(6_usize..8_usize)
            .expect("object size is in range")
            .copy_from_slice(&8_u16.to_le_bytes());
        core.get_mut(28_usize..30_usize)
            .expect("field entry is in range")
            .copy_from_slice(&4_u16.to_le_bytes());
        core.get_mut(32_usize..36_usize)
            .expect("table soffset is in range")
            .copy_from_slice(&28_i32.to_le_bytes());
        core.get_mut(36_usize..40_usize)
            .expect("table field is in range")
            .copy_from_slice(&4_u32.to_le_bytes());
        core.get_mut(40_usize..44_usize)
            .expect("vector length is in range")
            .copy_from_slice(&1_u32.to_le_bytes());
        let buffer = Buffer::new(&core);
        let root = buffer.root().expect("synthetic root is valid");
        assert!(matches!(
            reject_unsupported_tables(buffer, root),
            Err(Error::Unsupported(UnsupportedError::TreeType))
        ));
    }

    #[test]
    fn tree_start_offsets_are_optional() {
        let original = read(&fixture()).expect("fixture is valid");
        let mut bytes = fixture();
        blank_tree_field(&mut bytes, 3_usize);
        let derived = read(&bytes).expect("a model without the optional offsets still loads");
        assert_eq!(derived.trees(), original.trees(), "the derived offsets keep every tree");
        let row = [0.0_f64; 5];
        assert_eq!(
            derived.predict(&row).expect("row is valid").to_bits(),
            original.predict(&row).expect("row is valid").to_bits(),
            "the derived offsets select the same leaves"
        );
    }

    #[test]
    fn a_declared_offset_that_disagrees_with_the_sizes_is_rejected() {
        let mut bytes = fixture();
        mutate_i32(&mut bytes, 3_usize, 1_usize, 99_i32);
        assert!(matches!(read(&bytes), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn nan_treatments_map_to_the_two_catboost_modes() {
        assert_eq!(nan_mode(0_u8).expect("AsIs is supported"), NanMode::Min);
        assert_eq!(nan_mode(1_u8).expect("AsFalse is supported"), NanMode::Min);
        assert_eq!(nan_mode(2_u8).expect("AsTrue is supported"), NanMode::Max);
    }

    #[test]
    fn a_treatment_outside_the_model_enum_is_unsupported() {
        assert!(matches!(nan_mode(3_u8), Err(UnsupportedError::FeatureType)));
    }

    #[test]
    fn tree_start_offsets_are_derived_from_the_sizes() {
        assert_eq!(derive_offsets(&[2_usize, 0_usize, 3_usize]).expect("sizes fit"), vec![0, 2, 2]);
        assert_eq!(derive_offsets(&[]).expect("no trees"), Vec::<usize>::new());
    }

    #[test]
    fn a_repeated_metadata_key_is_rejected() {
        let mut info = ModelInfo::default();
        info.insert("other", "ignored").expect("an unrelated key is ignored");
        assert_eq!(info.params, None);
        assert_eq!(info.class_params, None);
        assert_eq!(info.multiclass_params, None);
        for key in ["params", "class_params", "multiclass_params"] {
            info.insert(key, "{}").expect("the first entry is kept");
            assert!(matches!(info.insert(key, "{}"), Err(FormatError::DuplicateKey)));
        }
    }

    #[test]
    fn a_non_identity_class_layout_is_rejected() {
        for (original, changed) in [
            (
                b"{\"classes_count\":3,\"class_names\":[]".as_slice(),
                b"{\"classes_count\":4,\"class_names\":[]".as_slice(),
            ),
            (b"\"class_to_label\":[0,1,2]", b"\"class_to_label\":[0,2,1]"),
        ] {
            let mut bytes = fs::read(MULTICLASS).expect("fixture is readable");
            let offset = bytes
                .windows(original.len())
                .position(|window| window == original)
                .expect("fixture contains class metadata");
            bytes
                .get_mut(offset..offset + original.len())
                .expect("metadata fits")
                .copy_from_slice(changed);
            assert!(matches!(read(&bytes), Err(Error::Unsupported(UnsupportedError::ClassLayout))));
        }
    }

    #[test]
    fn the_cbm_dimension_limit_is_inclusive() {
        let mut bytes = fs::read(MULTICLASS).expect("fixture is readable");
        let buffer = Buffer::new(bytes.get(8_usize..).expect("core is present"));
        let root = buffer.root().expect("root is valid");
        let trees = buffer
            .table_field(root, 1_usize)
            .expect("trees are readable")
            .expect("trees are present");
        let field = buffer
            .struct_field(trees, 0_usize, 4_usize)
            .expect("dimension is readable")
            .expect("dimension is present");
        let offset = field.as_ptr().addr() - bytes.as_ptr().addr();
        let max = i32::try_from(MAX_APPROX_DIMENSION).expect("limit fits the schema");
        for dimension in [max, max + 1_i32] {
            bytes
                .get_mut(offset..offset + 4_usize)
                .expect("dimension fits")
                .copy_from_slice(&dimension.to_le_bytes());
            if dimension == max {
                let mutated = Buffer::new(bytes.get(8_usize..).expect("core is present"));
                assert_eq!(
                    read_dimension(mutated, trees, &LoadOptions::default())
                        .expect("the limit is inclusive"),
                    MAX_APPROX_DIMENSION
                );
            } else {
                assert!(matches!(read(&bytes), Err(Error::Format(FormatError::LimitExceeded))));
            }
        }
    }

    #[test]
    fn a_bias_vector_must_match_the_approx_dimension() {
        let mut bytes = fixture();
        mutate_vector_length(&mut bytes, 16_usize, 8_usize, 2_u32);
        assert!(matches!(read(&bytes), Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn a_part_identifier_this_crate_does_not_read_is_unsupported() {
        assert!(matches!(
            read_tables(&["text_provider_v1"], &[], &LoadOptions::default()),
            Err(Error::Unsupported(UnsupportedError::FeatureType))
        ));
    }

    #[test]
    fn a_float_model_has_no_ctr_part() {
        let bytes = fixture();
        let (_, tail) = super::split(&bytes, &LoadOptions::default()).expect("fixture splits");
        assert!(tail.is_empty(), "the float fixture has no model parts");
        assert_eq!(
            read_tables(&[], tail, &LoadOptions::default())
                .expect("no parts and no tail")
                .ctr
                .len(),
            0
        );
    }

    #[test]
    fn a_history_blob_needs_at_least_two_classes() {
        let blob = 0_i32.to_le_bytes();
        for (ctr_type, classes) in [(CtrType::Borders, 1_i32), (CtrType::Buckets, 0_i32)] {
            assert!(matches!(
                parse_blob(&blob, ctr_type, classes, LoadOptions::default().max_ctr_buckets()),
                Err(Error::Format(FormatError::TreeShape))
            ));
        }
    }

    #[test]
    fn a_ctr_table_count_larger_than_the_tail_is_truncated_before_allocating() {
        let tail = 1_000_u32.to_le_bytes();
        assert!(matches!(
            read_ctr_data(&tail, &LoadOptions::default()),
            Err(Error::Format(FormatError::Truncated))
        ));
        let over_limit = u32::try_from(LoadOptions::default().max_ctr_tables() + 1_usize)
            .expect("limit fits u32")
            .to_le_bytes();
        assert!(matches!(
            read_ctr_data(&over_limit, &LoadOptions::default()),
            Err(Error::Format(FormatError::LimitExceeded))
        ));
    }

    #[test]
    fn every_blob_kind_enforces_the_bucket_limit_before_allocating() {
        let mean = [0_u8; 16];
        let counter = [0_u8; 8];
        let history = [0_u8; 16];
        for (blob, ctr_type, classes) in [
            (mean.as_slice(), CtrType::BinarizedTargetMeanValue, 0_i32),
            (counter.as_slice(), CtrType::Counter, 0_i32),
            (history.as_slice(), CtrType::Borders, 2_i32),
        ] {
            assert!(matches!(
                parse_blob(blob, ctr_type, classes, 1_usize),
                Err(Error::Format(FormatError::LimitExceeded))
            ));
            let _values =
                parse_blob(blob, ctr_type, classes, 2_usize).expect("two buckets fit the limit");
        }
    }
}
