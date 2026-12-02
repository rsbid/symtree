//! CatBoost `.cbm` container → validated in-memory model.
//!
//! The container is `CBM1`, a little-endian `u32` core length and one
//! `FlatBuffers` `TModelCore`. The reader is hand-written: the schema is not
//! generated and the build stays dependency-free. Every offset is bounds
//! checked, every count is validated before its `Vec` is sized, and a model
//! this reader does not support is a typed error rather than a silent skip.
//!
//! The binary core holds the trees and the feature/border table; the JSON
//! metadata string in `InfoMap` supplies the loss name. That split is why the
//! JSON parser is reused here instead of growing a second one.

mod flatbuffers;

use self::flatbuffers::{Buffer, Table, Vector};
use crate::error::{Error, FormatError, UnsupportedError};
use crate::json;
use crate::limits::{MAX_BORDERS, MAX_CORE_BYTES, MAX_DEPTH, MAX_FEATURES, MAX_TREES};
use crate::loss::Loss;
use crate::model::{FeatureMap, Model, ObliviousTree, ScaleAndBias, Split};
use crate::types::{Border, FeatureIndex, NanMode};

/// The only core layout this reader supports.
const FORMAT_VERSION: &str = "FlabuffersModel_v1";

/// The CatBoost container magic.
const SIGNATURE: &[u8] = b"CBM1";

/// Read a CatBoost `.cbm` file.
pub(crate) fn read(bytes: &[u8]) -> Result<Model, Error> {
    let core = core(bytes)?;
    let buffer = Buffer::new(core);
    let root = buffer.root()?;
    check_version(buffer, root)?;
    let trees = buffer.table_field(root, 1)?.ok_or(FormatError::MissingField)?;
    let parts = buffer.vector(root, 3, 4)?;
    if parts.is_some_and(|vector| vector.len() > 0_usize) {
        return Err(UnsupportedError::FeatureType.into());
    }
    let end = 8_usize.checked_add(core.len()).ok_or(FormatError::LimitExceeded)?;
    if end != bytes.len() {
        return Err(FormatError::TrailingBytes.into());
    }
    let loss = parse_loss(find_params(buffer, root)?)?;
    read_model(buffer, trees, loss)
}

/// Split `CBM1` from its `FlatBuffers` core, checking the declared core length.
fn core(bytes: &[u8]) -> Result<&[u8], Error> {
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
    if length > MAX_CORE_BYTES {
        return Err(FormatError::LimitExceeded.into());
    }
    let end = 8_usize.checked_add(length).ok_or(FormatError::LimitExceeded)?;
    if end > bytes.len() {
        return Err(FormatError::Truncated.into());
    }
    bytes.get(8_usize..end).ok_or_else(|| FormatError::Truncated.into())
}

fn check_version(buffer: Buffer<'_>, root: Table) -> Result<(), Error> {
    let version = buffer.string(root, 0_usize)?.ok_or(FormatError::MissingField)?;
    if version == FORMAT_VERSION { Ok(()) } else { Err(UnsupportedError::ContainerVersion.into()) }
}

fn find_params(buffer: Buffer<'_>, root: Table) -> Result<Option<&str>, Error> {
    let Some(vector) = buffer.vector(root, 2_usize, 4_usize)? else {
        return Ok(None);
    };
    let mut params = None;
    for index in 0_usize..vector.len() {
        let entry = buffer.table_element(vector, index)?;
        let key = buffer.string(entry, 0_usize)?.ok_or(FormatError::MissingField)?;
        let value = buffer.string(entry, 1_usize)?.ok_or(FormatError::MissingField)?;
        insert_param(&mut params, key, value)?;
    }
    Ok(params)
}

/// Keep the first `params` entry; a repeated key is a malformed `InfoMap`.
fn insert_param<'input>(
    params: &mut Option<&'input str>,
    key: &str,
    value: &'input str,
) -> Result<(), FormatError> {
    if key == "params" {
        if params.is_some() {
            return Err(FormatError::DuplicateKey);
        }
        *params = Some(value);
    }
    Ok(())
}

fn parse_loss(params: Option<&str>) -> Result<Loss, Error> {
    let Some(text) = params else {
        return Ok(Loss::Unknown);
    };
    let document = json::value::parse(text)?;
    json::loss_from_params(document.as_object()?)
}

fn read_model(buffer: Buffer<'_>, table: Table, loss: Loss) -> Result<Model, Error> {
    if buffer.i32_field(table, 0_usize)?.unwrap_or(1_i32) != 1_i32 {
        return Err(UnsupportedError::Loss.into());
    }
    reject_unsupported_tables(buffer, table)?;
    let float_features = read_float_features(buffer, table)?;
    let features = feature_map(&float_features)?;
    let forest = read_forest(buffer, table, &float_features)?;
    let scale_and_bias = read_scale_and_bias(buffer, table)?;
    let trees = build_trees(&forest)?;
    Ok(Model::new(trees, features, scale_and_bias, loss))
}

fn reject_unsupported_tables(buffer: Buffer<'_>, table: Table) -> Result<(), Error> {
    for index in [4_usize, 6_usize, 12_usize, 13_usize, 18_usize] {
        if non_empty_vector(buffer, table, index)? {
            return Err(UnsupportedError::FeatureType.into());
        }
    }
    if non_empty_vector(buffer, table, 7_usize)? {
        return Err(UnsupportedError::CtrType.into());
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

/// One float feature in `FloatFeatures` order.
struct FloatFeature {
    flat: usize,
    nan_mode: NanMode,
    borders: Vec<Border>,
}

fn read_float_features(buffer: Buffer<'_>, table: Table) -> Result<Vec<FloatFeature>, Error> {
    let Some(vector) = buffer.vector(table, 5_usize, 4_usize)? else {
        return Ok(Vec::new());
    };
    if vector.len() > MAX_FEATURES {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut features = Vec::with_capacity(vector.len());
    let mut total_borders = 0_usize;
    for index in 0_usize..vector.len() {
        let feature = buffer.table_element(vector, index)?;
        let flat = buffer.i32_field(feature, 2_usize)?.unwrap_or(-1_i32);
        let flat = usize::try_from(flat).map_err(|_error| FormatError::UnexpectedType)?;
        if flat >= MAX_FEATURES {
            return Err(FormatError::LimitExceeded.into());
        }
        let treatment = buffer.u8_field(feature, 5_usize)?.unwrap_or(0_u8);
        let nan_mode = nan_mode(treatment)?;
        let borders = read_borders(buffer, feature, &mut total_borders)?;
        features.push(FloatFeature { flat, nan_mode, borders });
    }
    Ok(features)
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

fn read_borders(
    buffer: Buffer<'_>,
    feature: Table,
    total: &mut usize,
) -> Result<Vec<Border>, Error> {
    let Some(vector) = buffer.vector(feature, 3_usize, 4_usize)? else {
        return Ok(Vec::new());
    };
    *total = total.checked_add(vector.len()).ok_or(FormatError::LimitExceeded)?;
    if *total > MAX_BORDERS {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut borders = Vec::with_capacity(vector.len());
    for index in 0_usize..vector.len() {
        let value = buffer.f32_element(vector, index)?;
        borders.push(Border::new(f64::from(value))?);
    }
    Ok(borders)
}

/// Require flat feature indices to be exactly `0..len`.
fn feature_map(features: &[FloatFeature]) -> Result<FeatureMap, Error> {
    let mut pairs: Vec<(usize, NanMode)> =
        features.iter().map(|feature| (feature.flat, feature.nan_mode)).collect();
    pairs.sort_unstable_by_key(|(flat, _mode)| *flat);
    let mut previous: Option<usize> = None;
    for (flat, _mode) in &pairs {
        if Some(*flat) == previous {
            return Err(FormatError::DuplicateKey.into());
        }
        previous = Some(*flat);
    }
    for (expected, (flat, _mode)) in pairs.iter().enumerate() {
        if expected != *flat {
            return Err(FormatError::MissingField.into());
        }
    }
    Ok(FeatureMap::new(pairs.into_iter().map(|(_flat, mode)| mode).collect()))
}

/// The bin table: one entry per border, in feature order, as `TreeSplits`
/// indexes it. Empty-border features contribute nothing.
fn bin_table(features: &[FloatFeature]) -> Result<Vec<Split>, Error> {
    let mut bins = Vec::new();
    for feature in features {
        if feature.borders.is_empty() {
            continue;
        }
        let index = FeatureIndex::new(feature.flat)?;
        for border in &feature.borders {
            bins.push(Split::new(index, *border, feature.nan_mode));
        }
    }
    Ok(bins)
}

struct Forest {
    sizes: Vec<usize>,
    offsets: Vec<usize>,
    splits: Vec<i32>,
    leaves: Vec<f64>,
    bins: Vec<Split>,
}

fn read_forest(
    buffer: Buffer<'_>,
    table: Table,
    features: &[FloatFeature],
) -> Result<Forest, Error> {
    let sizes = read_sizes(buffer, table)?;
    let offsets = read_offsets(buffer, table, &sizes)?;
    let splits = read_splits(buffer, table, &sizes)?;
    let leaves = read_leaves(buffer, table, &sizes)?;
    let bins = bin_table(features)?;
    Ok(Forest { sizes, offsets, splits, leaves, bins })
}

fn read_sizes(buffer: Buffer<'_>, table: Table) -> Result<Vec<usize>, Error> {
    let Some(vector) = buffer.vector(table, 2_usize, 4_usize)? else {
        return Ok(Vec::new());
    };
    if vector.len() > MAX_TREES {
        return Err(FormatError::LimitExceeded.into());
    }
    let mut sizes = Vec::with_capacity(vector.len());
    for index in 0_usize..vector.len() {
        let value = buffer.i32_element(vector, index)?;
        let depth = usize::try_from(value).map_err(|_error| FormatError::TreeShape)?;
        if depth > MAX_DEPTH {
            return Err(FormatError::LimitExceeded.into());
        }
        sizes.push(depth);
    }
    Ok(sizes)
}

/// Tree start offsets are derivable from the sizes; the schema marks the stored vector as
/// optional ("unnecessary, but useful for zero copy"). Derive them and, when the vector is
/// present, require it to agree instead of trusting it.
fn read_offsets(buffer: Buffer<'_>, table: Table, sizes: &[usize]) -> Result<Vec<usize>, Error> {
    let derived = derive_offsets(sizes)?;
    let values = read_i32_vector(buffer, table, 3_usize, MAX_TREES)?;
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

fn read_leaves(buffer: Buffer<'_>, table: Table, sizes: &[usize]) -> Result<Vec<f64>, Error> {
    let expected = sizes.iter().try_fold(0_usize, |sum, depth| {
        let shift = u32::try_from(*depth).map_err(|_error| FormatError::LimitExceeded)?;
        let count = 1_usize.checked_shl(shift).ok_or(FormatError::LimitExceeded)?;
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

fn read_scale_and_bias(buffer: Buffer<'_>, table: Table) -> Result<ScaleAndBias, Error> {
    let scale = buffer.f64_field(table, 14_usize)?.unwrap_or(1.0_f64);
    let fallback = buffer.f64_field(table, 15_usize)?.unwrap_or(0.0_f64);
    let multi_bias = buffer.vector(table, 16_usize, 8_usize)?;
    check_bias_length(multi_bias.map(Vector::len))?;
    let bias = match multi_bias {
        Some(vector) if vector.len() == 1_usize => buffer.f64_element(vector, 0_usize)?,
        Some(_) | None => fallback,
    };
    Ok(ScaleAndBias::new(scale, bias)?)
}

/// The scalar API exposes one bias; a longer `MultiBias` vector is a multiclass model.
const fn check_bias_length(length: Option<usize>) -> Result<(), UnsupportedError> {
    match length {
        None | Some(0_usize | 1_usize) => Ok(()),
        Some(_longer) => Err(UnsupportedError::Loss),
    }
}

fn build_trees(forest: &Forest) -> Result<Vec<ObliviousTree>, Error> {
    let mut trees = Vec::with_capacity(forest.sizes.len());
    let mut leaf_offset = 0_usize;
    for (tree_index, depth) in forest.sizes.iter().copied().enumerate() {
        let start = *forest.offsets.get(tree_index).ok_or(FormatError::TreeShape)?;
        let mut splits = Vec::with_capacity(depth);
        for level in 0_usize..depth {
            let position = start.checked_add(level).ok_or(FormatError::TreeShape)?;
            let raw = *forest.splits.get(position).ok_or(FormatError::TreeShape)?;
            let index = usize::try_from(raw).map_err(|_error| FormatError::TreeShape)?;
            splits.push(*forest.bins.get(index).ok_or(FormatError::TreeShape)?);
        }
        let end = leaf_offset.checked_add(leaf_count(depth)?).ok_or(FormatError::TreeShape)?;
        let leaves = forest.leaves.get(leaf_offset..end).ok_or(FormatError::TreeShape)?;
        trees.push(ObliviousTree::new(splits, leaves.to_vec())?);
        leaf_offset = end;
    }
    if leaf_offset != forest.leaves.len() {
        return Err(FormatError::TreeShape.into());
    }
    Ok(trees)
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
        FloatFeature, check_bias_length, derive_offsets, feature_map, insert_param, nan_mode, read,
        reject_unsupported_tables,
    };
    use crate::error::{Error, FormatError, UnsupportedError};
    use crate::loss::Loss;
    use crate::types::NanMode;

    const FIXTURE: &str =
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/v1/float-shallow/model.cbm");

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
        // A one-field table whose field 10 (`NonSymmetricStepNodes`) holds a
        // one-element vector. The tree fields are absent, so the rejection is
        // the tree-structure check, not a missing-field error.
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
        // A newer CatBoost could add a fourth treatment; old bytes are never reinterpreted.
        assert!(matches!(nan_mode(3_u8), Err(UnsupportedError::FeatureType)));
    }

    #[test]
    fn flat_feature_indices_must_be_contiguous_from_zero() {
        let feature =
            |flat: usize| FloatFeature { flat, nan_mode: NanMode::Min, borders: Vec::new() };
        let map = feature_map(&[feature(0_usize), feature(1_usize)]).expect("contiguous is valid");
        assert_eq!(map.len(), 2);
        assert!(matches!(
            feature_map(&[feature(0_usize), feature(0_usize)]),
            Err(Error::Format(FormatError::DuplicateKey))
        ));
        assert!(matches!(
            feature_map(&[feature(0_usize), feature(2_usize)]),
            Err(Error::Format(FormatError::MissingField))
        ));
    }

    #[test]
    fn tree_start_offsets_are_derived_from_the_sizes() {
        assert_eq!(derive_offsets(&[2_usize, 0_usize, 3_usize]).expect("sizes fit"), vec![0, 2, 2]);
        assert_eq!(derive_offsets(&[]).expect("no trees"), Vec::<usize>::new());
    }

    #[test]
    fn a_repeated_params_key_is_rejected() {
        let mut params = None;
        insert_param(&mut params, "other", "ignored").expect("an unrelated key is ignored");
        assert_eq!(params, None);
        insert_param(&mut params, "params", "{}").expect("the first entry is kept");
        assert!(matches!(
            insert_param(&mut params, "params", "{}"),
            Err(FormatError::DuplicateKey)
        ));
        assert_eq!(params, Some("{}"));
    }

    #[test]
    fn a_multiclass_bias_vector_is_rejected_at_load() {
        let mut bytes = fixture();
        mutate_vector_length(&mut bytes, 16_usize, 8_usize, 2_u32);
        assert!(matches!(read(&bytes), Err(Error::Unsupported(UnsupportedError::Loss))));
    }

    #[test]
    fn a_multiclass_bias_vector_is_unsupported() {
        assert!(matches!(check_bias_length(None), Ok(())));
        assert!(matches!(check_bias_length(Some(0_usize)), Ok(())));
        assert!(matches!(check_bias_length(Some(1_usize)), Ok(())));
        assert!(matches!(check_bias_length(Some(2_usize)), Err(UnsupportedError::Loss)));
    }
}
