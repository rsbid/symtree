//! Shared model assembly for the `.cbm` and JSON readers.
//!
//! The two formats disagree about how a feature table and a CTR table are
//! encoded, not about what they mean. Both readers decode their format into
//! [`FeatureSpec`] and [`CtrTable`] values; this module applies the same
//! validation, builds the bin table in CatBoost's order and resolves the CTR
//! projections into flat feature indices.
//!
//! Keeping one assembly path is what stops the readers from drifting: a split
//! index means the same thing on both sides because it is built in one place.

use crate::ctr::{CtrBaseKey, CtrFeature, CtrTable, CtrType, FloatSplit, OneHotSplit, Projection};
use crate::error::{Error, FormatError};
use crate::limits::LoadOptions;
use crate::model::{FeatureMap, Split, TreeLayout};
use crate::text::{Guid, TextModel};
use crate::types::{Border, FeatureIndex, FeatureKind, NanMode};

/// One float feature as the reader decoded it.
#[derive(Debug, Clone)]
pub(crate) struct FloatSpec {
    /// Position among float features; splits reference this.
    pub(crate) index: usize,
    /// Position in the flat input vector.
    pub(crate) flat: usize,
    pub(crate) nan_mode: NanMode,
    /// The `feature_id` recorded in the model, if it is not empty.
    pub(crate) name: Option<String>,
    /// Every border of the feature, in model order.
    pub(crate) borders: Vec<Border>,
}

/// One categorical feature as the reader decoded it.
#[derive(Debug, Clone)]
pub(crate) struct CatSpec {
    /// Position among categorical features.
    pub(crate) index: usize,
    /// Position in the flat input vector.
    pub(crate) flat: usize,
    /// The `feature_id` recorded in the model, if it is not empty.
    pub(crate) name: Option<String>,
}

/// One one-hot feature: the category hashes that make the value `1`.
#[derive(Debug, Clone)]
pub(crate) struct OneHotSpec {
    /// Categorical feature index this table belongs to.
    pub(crate) cat_index: usize,
    pub(crate) values: Vec<u32>,
}

/// One text feature as the reader decoded it.
#[derive(Debug, Clone)]
pub(crate) struct TextSpec {
    /// Position among text features; estimated features reference this.
    pub(crate) index: usize,
    /// Position in the flat input vector.
    pub(crate) flat: usize,
    /// The `feature_id` recorded in the model, if it is not empty.
    pub(crate) name: Option<String>,
}

/// One estimated feature: a text calcer output with its split borders.
#[derive(Debug, Clone)]
pub(crate) struct EstimatedSpec {
    /// Source text feature, by its internal index.
    pub(crate) text_index: usize,
    /// Calcer that produces the value.
    pub(crate) calcer: Guid,
    /// Output index inside the calcer.
    pub(crate) local_id: usize,
    /// Every border of the feature, in model order.
    pub(crate) borders: Vec<Border>,
}

/// A CTR projection before indices are resolved to flat positions.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RawProjection {
    /// Categorical feature indices.
    pub(crate) cats: Vec<usize>,
    /// Float feature index and the border compared against.
    pub(crate) floats: Vec<(usize, Border)>,
    /// Categorical feature index and the one-hot value.
    pub(crate) one_hots: Vec<(usize, u32)>,
}

/// One CTR feature as the reader decoded it.
#[derive(Debug, Clone)]
pub(crate) struct CtrSpec {
    pub(crate) projection: RawProjection,
    pub(crate) ctr_type: CtrType,
    /// Which target classifier the table belongs to; JSON exports imply `0`.
    pub(crate) target_classifier: u32,
    pub(crate) target_border: usize,
    pub(crate) prior_num: f32,
    pub(crate) prior_denom: f32,
    pub(crate) shift: f32,
    pub(crate) scale: f32,
    pub(crate) borders: Vec<Border>,
}

/// Everything a reader decoded from `features_info` / the `.cbm` core.
#[derive(Debug, Clone, Default)]
pub(crate) struct FeatureSpec {
    pub(crate) floats: Vec<FloatSpec>,
    pub(crate) cats: Vec<CatSpec>,
    pub(crate) one_hots: Vec<OneHotSpec>,
    pub(crate) ctrs: Vec<CtrSpec>,
    pub(crate) texts: Vec<TextSpec>,
    pub(crate) estimated: Vec<EstimatedSpec>,
}

/// The validated, prediction-ready feature layout.
#[derive(Debug)]
pub(crate) struct Layout {
    pub(crate) features: FeatureMap,
    /// One entry per split index, in CatBoost's `BinFeatures` order.
    pub(crate) bins: Vec<Split>,
    pub(crate) ctr_features: Vec<CtrFeature>,
    pub(crate) ctr_tables: Vec<CtrTable>,
    /// Float feature index → flat position.
    pub(crate) float_flats: Vec<usize>,
    /// Categorical feature index → flat position.
    pub(crate) cat_flats: Vec<usize>,
    /// Estimated feature index → output slot in the text calcer buffer.
    pub(crate) estimated: Vec<usize>,
    /// The text-processing runtime, when the model has text features.
    pub(crate) text: Option<TextModel>,
}

/// A tree as the reader found it: raw split indices.
#[derive(Debug, Clone)]
pub(crate) struct RawTree {
    pub(crate) splits: Vec<usize>,
}

/// Raw trees and their single flat leaf array, in model order.
#[derive(Debug, Clone)]
pub(crate) struct RawForest {
    pub(crate) trees: Vec<RawTree>,
    pub(crate) leaves: Vec<f64>,
}

/// Resolved tree layouts and the leaf array, moved without another copy.
pub(crate) struct BuiltForest {
    pub(crate) trees: Vec<TreeLayout>,
    pub(crate) leaves: Vec<f64>,
}

/// Validate the feature table, build the bin table and resolve the CTR tables.
///
/// # Errors
///
/// Returns [`FormatError`] for duplicate or missing flat/feature indices, a
/// split that points outside the bin table, a non-finite CTR parameter or a
/// CTR table that is absent or too short for its target border.
pub(crate) fn layout(
    features: &FeatureSpec,
    mut tables: Vec<(CtrBaseKey, CtrTable)>,
    mut text: Option<TextModel>,
    options: &LoadOptions,
) -> Result<Layout, Error> {
    if tables.len() > options.max_ctr_tables() {
        return Err(FormatError::LimitExceeded.into());
    }
    tables.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
    if tables.windows(2).any(|pair| match (pair.first(), pair.get(1)) {
        (Some((left, _)), Some((right, _))) => left == right,
        _ => false,
    }) {
        return Err(FormatError::DuplicateKey.into());
    }
    // CatBoost keeps a declared text feature in the core even when no tree uses
    // it, and then omits the `text_process_v2` part. That is a valid model: the
    // feature is still an input slot, it just has no estimator. A part without a
    // declared feature, or estimated features without a part, is malformed.
    if features.texts.is_empty() && text.is_some() {
        return Err(FormatError::MissingField.into());
    }
    if text.is_none() && !features.estimated.is_empty() {
        return Err(FormatError::MissingField.into());
    }
    let (float_flats, cat_flats, text_flats) = validate_indices(features, options.max_features())?;
    let map = build_map(features, &float_flats, &cat_flats, &text_flats)?;
    let (estimated, text) = match text.as_mut() {
        Some(model) => {
            model.attach_flats(&text_flats)?;
            let references: Vec<(usize, Guid, usize)> = features
                .estimated
                .iter()
                .map(|feature| (feature.text_index, feature.calcer, feature.local_id))
                .collect();
            (model.resolve_estimated(&references)?, text)
        }
        None => (Vec::new(), None),
    };
    let bins = build_bins(features, &float_flats, &cat_flats)?;
    let ctr_features = resolve_ctrs(features, &float_flats, &cat_flats, &tables)?;
    Ok(Layout {
        features: map,
        bins,
        ctr_features,
        ctr_tables: tables.into_iter().map(|(_key, table)| table).collect(),
        float_flats,
        cat_flats,
        estimated,
        text,
    })
}

/// Build trees from raw split indices and leaves.
///
/// # Errors
///
/// Returns [`FormatError::TreeShape`] when a split index is outside the bin
/// table or a tree's leaves do not match its depth.
pub(crate) fn build_trees(
    raw: RawForest,
    bins: &[Split],
    dimension: usize,
) -> Result<BuiltForest, Error> {
    let RawForest { trees: raw_trees, leaves } = raw;
    let mut expected = 0_usize;
    for tree in &raw_trees {
        let depth = tree.splits.len();
        let leaves_in_tree =
            (1_usize << depth).checked_mul(dimension).ok_or(FormatError::LimitExceeded)?;
        expected = expected.checked_add(leaves_in_tree).ok_or(FormatError::LimitExceeded)?;
    }
    if leaves.len() != expected {
        return Err(FormatError::TreeShape.into());
    }
    if leaves.iter().any(|value| !value.is_finite()) {
        return Err(FormatError::NonFiniteValue.into());
    }
    let mut trees = Vec::with_capacity(raw_trees.len());
    for tree in &raw_trees {
        let mut splits = Vec::with_capacity(tree.splits.len());
        for index in &tree.splits {
            splits.push(*bins.get(*index).ok_or(FormatError::TreeShape)?);
        }
        trees.push(TreeLayout::new(splits));
    }
    Ok(BuiltForest { trees, leaves })
}

/// Require feature indices to be exactly `0..len` and flat positions unique.
/// Flat index of every float, categorical and text feature, in that order.
type FlatIndices = (Vec<usize>, Vec<usize>, Vec<usize>);

fn validate_indices(
    features: &FeatureSpec,
    max_features: usize,
) -> Result<FlatIndices, FormatError> {
    let float_flats = contiguous(features.floats.iter().map(|f| (f.index, f.flat)))?;
    let cat_flats = contiguous(features.cats.iter().map(|c| (c.index, c.flat)))?;
    let text_flats = contiguous(features.texts.iter().map(|t| (t.index, t.flat)))?;
    let total = float_flats.len().saturating_add(cat_flats.len()).saturating_add(text_flats.len());
    if total > max_features {
        return Err(FormatError::LimitExceeded);
    }
    let mut seen = vec![false; total];
    for flat in float_flats.iter().chain(cat_flats.iter()).chain(text_flats.iter()) {
        let Some(entry) = seen.get_mut(*flat) else {
            return Err(FormatError::MissingField);
        };
        if *entry {
            return Err(FormatError::DuplicateKey);
        }
        *entry = true;
    }
    if seen.iter().any(|entry| !entry) {
        return Err(FormatError::MissingField);
    }
    Ok((float_flats, cat_flats, text_flats))
}

/// Map feature index → flat position, checking the indices are contiguous.
fn contiguous(pairs: impl Iterator<Item = (usize, usize)>) -> Result<Vec<usize>, FormatError> {
    let mut pairs: Vec<(usize, usize)> = pairs.collect();
    pairs.sort_unstable_by_key(|(index, _flat)| *index);
    for (expected, (index, _flat)) in pairs.iter().enumerate() {
        if *index != expected {
            return Err(FormatError::MissingField);
        }
    }
    let mut flats: Vec<usize> = pairs.iter().map(|(_index, flat)| *flat).collect();
    flats.sort_unstable();
    for pair in flats.windows(2) {
        if pair.first() == pair.get(1) {
            return Err(FormatError::DuplicateKey);
        }
    }
    Ok(pairs.into_iter().map(|(_index, flat)| flat).collect())
}

fn build_map(
    features: &FeatureSpec,
    float_flats: &[usize],
    cat_flats: &[usize],
    text_flats: &[usize],
) -> Result<FeatureMap, FormatError> {
    let length = float_flats.len().saturating_add(cat_flats.len()).saturating_add(text_flats.len());
    let mut slots: Vec<(FeatureKind, Option<String>)> = vec![(FeatureKind::Category, None); length];
    for feature in &features.floats {
        let slot = slots.get_mut(feature.flat).ok_or(FormatError::MissingField)?;
        *slot = (FeatureKind::Float(feature.nan_mode), feature.name.clone());
    }
    for feature in &features.cats {
        let slot = slots.get_mut(feature.flat).ok_or(FormatError::MissingField)?;
        slot.1.clone_from(&feature.name);
    }
    for feature in &features.texts {
        let slot = slots.get_mut(feature.flat).ok_or(FormatError::MissingField)?;
        *slot = (FeatureKind::Text, feature.name.clone());
    }
    if float_flats.len() != features.floats.len()
        || cat_flats.len() != features.cats.len()
        || text_flats.len() != features.texts.len()
    {
        return Err(FormatError::MissingField);
    }
    Ok(FeatureMap::new(slots))
}

/// CatBoost's `BinFeatures` order: float borders, one-hot values, CTR borders.
fn build_bins(
    features: &FeatureSpec,
    float_flats: &[usize],
    cat_flats: &[usize],
) -> Result<Vec<Split>, Error> {
    let mut bins = Vec::new();
    for feature in &features.floats {
        let flat = *float_flats.get(feature.index).ok_or(FormatError::MissingField)?;
        let index = FeatureIndex::new(flat)?;
        for border in &feature.borders {
            bins.push(Split::float(index, *border, feature.nan_mode));
        }
    }
    for (position, feature) in features.estimated.iter().enumerate() {
        let index = u32::try_from(position).map_err(|_error| FormatError::LimitExceeded)?;
        for border in &feature.borders {
            bins.push(Split::estimated(index, *border));
        }
    }
    for one_hot in &features.one_hots {
        let flat = *cat_flats.get(one_hot.cat_index).ok_or(FormatError::MissingField)?;
        let index = FeatureIndex::new(flat)?;
        for value in &one_hot.values {
            bins.push(Split::one_hot(index, *value));
        }
    }
    for (position, ctr) in features.ctrs.iter().enumerate() {
        let feature = u32::try_from(position).map_err(|_error| FormatError::LimitExceeded)?;
        for border in &ctr.borders {
            bins.push(Split::ctr(feature, *border));
        }
    }
    Ok(bins)
}

fn resolve_ctrs(
    features: &FeatureSpec,
    float_flats: &[usize],
    cat_flats: &[usize],
    tables: &[(CtrBaseKey, CtrTable)],
) -> Result<Vec<CtrFeature>, Error> {
    let mut resolved = Vec::with_capacity(features.ctrs.len());
    for ctr in &features.ctrs {
        validate_parameters(ctr)?;
        let key = CtrBaseKey {
            cats: ctr.projection.cats.clone(),
            floats: ctr
                .projection
                .floats
                .iter()
                .map(|(index, border)| (*index, border.get().to_bits()))
                .collect(),
            one_hots: ctr.projection.one_hots.clone(),
            ctr_type: ctr.ctr_type,
            target_classifier: ctr.target_classifier,
        };
        let table_index = tables
            .binary_search_by(|(stored, _table)| stored.cmp(&key))
            .map_err(|_error| FormatError::MissingField)?;
        let table = tables.get(table_index).map(|(_key, table)| table);
        let table = table.ok_or(FormatError::MissingField)?;
        table.validate_usage(ctr.ctr_type, ctr.target_border)?;
        let projection = resolve_projection(&ctr.projection, float_flats, cat_flats, features)?;
        resolved.push(CtrFeature {
            table: table_index,
            ctr_type: ctr.ctr_type,
            target_border: ctr.target_border,
            prior_num: ctr.prior_num,
            prior_denom: ctr.prior_denom,
            shift: ctr.shift,
            scale: ctr.scale,
            projection,
        });
    }
    Ok(resolved)
}

fn validate_parameters(ctr: &CtrSpec) -> Result<(), FormatError> {
    let finite = |value: f32| value.is_finite();
    if !finite(ctr.prior_num)
        || !finite(ctr.prior_denom)
        || !finite(ctr.shift)
        || !finite(ctr.scale)
    {
        return Err(FormatError::NonFiniteValue);
    }
    Ok(())
}

fn resolve_projection(
    projection: &RawProjection,
    float_flats: &[usize],
    cat_flats: &[usize],
    features: &FeatureSpec,
) -> Result<Projection, FormatError> {
    let mut cats = Vec::with_capacity(projection.cats.len());
    for index in &projection.cats {
        let flat = *cat_flats.get(*index).ok_or(FormatError::MissingField)?;
        cats.push(FeatureIndex::new(flat)?);
    }
    let mut floats = Vec::with_capacity(projection.floats.len());
    for (index, border) in &projection.floats {
        let flat = *float_flats.get(*index).ok_or(FormatError::MissingField)?;
        let feature = features.floats.get(*index).ok_or(FormatError::MissingField)?;
        floats.push(FloatSplit {
            feature: FeatureIndex::new(flat)?,
            border: *border,
            nan_mode: feature.nan_mode,
        });
    }
    let mut one_hots = Vec::with_capacity(projection.one_hots.len());
    for (index, value) in &projection.one_hots {
        let flat = *cat_flats.get(*index).ok_or(FormatError::MissingField)?;
        one_hots.push(OneHotSplit { feature: FeatureIndex::new(flat)?, value: *value });
    }
    Ok(Projection { cats, floats, one_hots })
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::shadow_unrelated,
        reason = "in tests a panic is a failed test and fixed fixtures are indexed directly"
    )]

    use super::{
        CatSpec, CtrSpec, EstimatedSpec, FeatureSpec, FloatSpec, Layout, OneHotSpec, RawForest,
        RawProjection, RawTree, TextSpec, build_trees,
    };
    use crate::ctr::{CtrBaseKey, CtrTable, CtrType, CtrValues};
    use crate::error::{Error, FormatError, UnsupportedError};
    use crate::limits::LoadOptions;
    use crate::model::{FeatureMap, Split};
    use crate::text::Guid;
    use crate::types::{Border, FeatureKind, NanMode};

    fn layout(
        features: &FeatureSpec,
        tables: Vec<(CtrBaseKey, CtrTable)>,
        text: Option<crate::text::TextModel>,
    ) -> Result<Layout, Error> {
        super::layout(features, tables, text, &LoadOptions::default())
    }

    fn border(value: f64) -> Border {
        Border::new(value).expect("border is finite")
    }

    fn float(index: usize, flat: usize) -> FloatSpec {
        FloatSpec { index, flat, nan_mode: NanMode::Min, name: None, borders: vec![border(0.5)] }
    }

    fn features() -> FeatureSpec {
        FeatureSpec {
            floats: vec![float(0, 0)],
            cats: vec![CatSpec { index: 0, flat: 1, name: None }],
            one_hots: vec![OneHotSpec { cat_index: 0, values: vec![7] }],
            ctrs: Vec::new(),
            texts: Vec::new(),
            estimated: Vec::new(),
        }
    }

    #[test]
    fn bins_follow_catboost_order() {
        let layout = layout(&features(), Vec::new(), None).expect("layout is valid");
        assert_eq!(layout.bins.len(), 2);
        assert!(matches!(layout.bins.first(), Some(Split::Float { .. })));
        assert!(matches!(layout.bins.get(1), Some(Split::OneHot { .. })));
        assert_eq!(layout.features.kinds()[1], FeatureKind::Category);
    }

    #[test]
    fn a_duplicate_flat_index_is_rejected() {
        let mut spec = features();
        spec.cats[0].flat = 0;
        assert!(matches!(
            layout(&spec, Vec::new(), None),
            Err(Error::Format(FormatError::DuplicateKey))
        ));
    }

    #[test]
    fn a_gap_in_the_flat_map_is_rejected() {
        let mut spec = features();
        spec.cats[0].flat = 2;
        assert!(matches!(
            layout(&spec, Vec::new(), None),
            Err(Error::Format(FormatError::MissingField))
        ));
    }

    #[test]
    fn a_missing_ctr_table_is_rejected() {
        let mut spec = features();
        spec.ctrs.push(CtrSpec {
            projection: RawProjection {
                cats: Vec::new(),
                floats: Vec::new(),
                one_hots: Vec::new(),
            },
            ctr_type: CtrType::Counter,
            target_classifier: 0,
            target_border: 0,
            prior_num: 0.0,
            prior_denom: 1.0,
            shift: 0.0,
            scale: 1.0,
            borders: vec![border(0.5)],
        });
        assert!(matches!(
            layout(&spec, Vec::new(), None),
            Err(Error::Format(FormatError::MissingField))
        ));
    }

    #[test]
    fn a_present_ctr_table_resolves_its_projection() {
        let mut spec = features();
        let projection = RawProjection { cats: vec![0], floats: Vec::new(), one_hots: Vec::new() };
        spec.ctrs.push(CtrSpec {
            projection,
            ctr_type: CtrType::Counter,
            target_classifier: 0,
            target_border: 0,
            prior_num: 0.0,
            prior_denom: 1.0,
            shift: 0.0,
            scale: 1.0,
            borders: vec![border(0.5)],
        });
        let key = CtrBaseKey {
            cats: vec![0],
            floats: Vec::new(),
            one_hots: Vec::new(),
            ctr_type: CtrType::Counter,
            target_classifier: 0,
        };
        let table =
            CtrTable::new(vec![(7, 0)], CtrValues::Count(vec![1]), 1).expect("table is valid");
        let layout = layout(&spec, vec![(key, table)], None).expect("layout is valid");
        assert_eq!(layout.ctr_features.len(), 1);
        assert_eq!(layout.ctr_features[0].projection.cats.len(), 1);
        assert_eq!(layout.ctr_features[0].projection.cats[0].get(), 1);
    }

    #[test]
    fn a_target_border_outside_the_table_is_rejected() {
        let mut spec = features();
        spec.ctrs.push(CtrSpec {
            projection: RawProjection {
                cats: Vec::new(),
                floats: Vec::new(),
                one_hots: Vec::new(),
            },
            ctr_type: CtrType::Borders,
            target_classifier: 0,
            target_border: 3,
            prior_num: 0.0,
            prior_denom: 1.0,
            shift: 0.0,
            scale: 1.0,
            borders: Vec::new(),
        });
        let key = CtrBaseKey {
            cats: Vec::new(),
            floats: Vec::new(),
            one_hots: Vec::new(),
            ctr_type: CtrType::Borders,
            target_classifier: 0,
        };
        let table =
            CtrTable::new(Vec::new(), CtrValues::History { counts: vec![1, 2], classes: 2 }, 0)
                .expect("table is valid");
        let result = layout(&spec, vec![(key, table)], None);
        assert!(matches!(result, Err(Error::Format(FormatError::TreeShape))));
    }

    #[test]
    fn a_non_finite_prior_is_rejected() {
        let mut spec = features();
        spec.ctrs.push(CtrSpec {
            projection: RawProjection {
                cats: Vec::new(),
                floats: Vec::new(),
                one_hots: Vec::new(),
            },
            ctr_type: CtrType::Counter,
            target_classifier: 0,
            target_border: 0,
            prior_num: f32::NAN,
            prior_denom: 1.0,
            shift: 0.0,
            scale: 1.0,
            borders: Vec::new(),
        });
        let result = layout(&spec, Vec::new(), None);
        assert!(matches!(result, Err(Error::Format(FormatError::NonFiniteValue))));
    }

    #[test]
    fn a_tree_split_must_address_the_bin_table() {
        let raw = RawForest { trees: vec![RawTree { splits: vec![0] }], leaves: vec![1.0, 2.0] };
        let layout = layout(&features(), Vec::new(), None).expect("layout is valid");
        assert_eq!(
            build_trees(raw, &layout.bins, 1).expect("a valid split builds one tree").trees.len(),
            1
        );
        let raw = RawForest { trees: vec![RawTree { splits: vec![9] }], leaves: vec![1.0, 2.0] };
        assert!(matches!(
            build_trees(raw, &layout.bins, 1),
            Err(Error::Format(FormatError::TreeShape))
        ));
    }

    #[test]
    fn a_layout_keeps_the_feature_map_consistent() {
        let layout: Layout = layout(&features(), Vec::new(), None).expect("layout is valid");
        let map: &FeatureMap = &layout.features;
        assert_eq!(map.len(), 2);
        assert!(matches!(map.kinds().first(), Some(FeatureKind::Float(NanMode::Min))));
        assert!(matches!(layout.float_flats.first(), Some(0_usize)));
        assert!(matches!(layout.cat_flats.first(), Some(1_usize)));
        assert!(UnsupportedError::CtrType.to_string().contains("CTR"));
    }

    #[test]
    fn an_unused_text_feature_without_a_part_is_a_valid_model() {
        let mut spec = features();
        spec.texts.push(TextSpec { index: 0, flat: 2, name: None });
        let layout: Layout = layout(&spec, Vec::new(), None)
            .expect("CatBoost omits the part when no tree uses text");
        assert!(layout.text.is_none());
        assert!(matches!(layout.features.kinds().get(2), Some(FeatureKind::Text)));
    }

    #[test]
    fn an_estimated_text_feature_without_a_part_is_rejected() {
        let mut spec = features();
        spec.texts.push(TextSpec { index: 0, flat: 2, name: None });
        spec.estimated.push(EstimatedSpec {
            text_index: 0,
            calcer: Guid::new([0, 0, 0, 0]),
            local_id: 0,
            borders: vec![border(0.5)],
        });
        assert!(matches!(
            layout(&spec, Vec::new(), None),
            Err(Error::Format(FormatError::MissingField))
        ));
    }
}
