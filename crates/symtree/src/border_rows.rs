//! Binarizing the float features of one row, several features at a time.
//!
//! A bin is the count of a feature's borders below its value. The first
//! borders of all features lie together, then the second ones, and so on, so
//! the compiler compares several values with a border of their own in one
//! instruction. The features are sorted by their number of borders: the later
//! rows of borders are shorter. A few features with many more borders than the
//! rest would leave those rows almost empty, so they are searched instead.

use crate::error::{Error, FormatError};
use crate::float_bins::comparable;
use crate::row::Row;
use crate::types::{FeatureIndex, NanMode};

/// Values compared together.
const LANES: usize = 16;

/// Chunks of values of a small and of a large row.
const SMALL: usize = 4;
const LARGE: usize = 64;

/// The time of one binary search, in comparisons of a chunk.
const SEARCH_COST: usize = 8;

/// The time to lay out the values and to copy the counts back, in the same
/// units. A model with few features does not return it.
const SETUP_COST: usize = 128;

/// One float feature and the column its bin is written to.
#[derive(Debug, Clone)]
pub(crate) struct FloatColumn {
    pub(crate) feature: FeatureIndex,
    pub(crate) nan_mode: NanMode,
    /// Sorted unique borders.
    pub(crate) borders: Vec<f32>,
    pub(crate) column: usize,
}

/// A counted feature; its borders are in the rows.
#[derive(Debug, Clone, Copy)]
struct Counted {
    feature: FeatureIndex,
    column: u16,
    nan_mode: NanMode,
}

/// The borders of a model by rows.
#[derive(Debug, Clone)]
pub(crate) struct BorderRows {
    searched: Vec<FloatColumn>,
    counted: Vec<Counted>,
    /// The rows one after another, each in whole chunks.
    chunks: Vec<[f32; LANES]>,
    /// Chunks of each row.
    widths: Vec<u8>,
}

impl BorderRows {
    /// Lay out the borders, or nothing when a bin does not fit a byte.
    pub(crate) fn new(mut columns: Vec<FloatColumn>) -> Option<Self> {
        columns.sort_by_key(|column| std::cmp::Reverse(column.borders.len()));
        if columns.first().is_some_and(|column| column.borders.len() > usize::from(u8::MAX)) {
            return None;
        }
        let searched = cheapest_split(&columns);
        Self::with_split(columns, searched)
    }

    /// Search the first `searched` columns and count the rest. The columns are
    /// sorted, the most borders first.
    fn with_split(mut columns: Vec<FloatColumn>, searched: usize) -> Option<Self> {
        let counted = columns.split_off(searched);
        let most = counted.first().map_or(0, |column| column.borders.len());
        let (mut chunks, mut widths) = (Vec::new(), Vec::with_capacity(most));
        for row in 0..most {
            let borders: Vec<f32> =
                counted.iter().map_while(|column| column.borders.get(row).copied()).collect();
            widths.push(u8::try_from(borders.len().div_ceil(LANES)).ok()?);
            chunks.extend(borders.chunks(LANES).map(padded));
        }
        let counted = counted.iter().map(Counted::new).collect::<Option<_>>()?;
        Some(Self { searched: columns, counted, chunks, widths })
    }

    /// Whether any feature is counted and not searched.
    pub(crate) fn counts(&self) -> bool {
        !self.widths.is_empty()
    }

    /// Write the bin of every feature of `row` to its column.
    pub(crate) fn fill(&self, row: &impl Row, cells: &mut [u8]) -> Result<(), Error> {
        for column in &self.searched {
            let value = comparable(row.float(column.feature)?, column.nan_mode)?;
            let bin = column.borders.partition_point(|border| *border < value);
            *cells.get_mut(column.column).ok_or(FormatError::TreeShape)? =
                u8::try_from(bin).map_err(|_error| FormatError::LimitExceeded)?;
        }
        if self.counted.is_empty() {
            return Ok(());
        }
        if self.counted.len() <= SMALL * LANES {
            return self.count::<SMALL>(row, cells);
        }
        self.count::<LARGE>(row, cells)
    }

    #[inline]
    fn count<const N: usize>(&self, row: &impl Row, cells: &mut [u8]) -> Result<(), Error> {
        let mut values = [[0.0_f32; LANES]; N];
        for (value, counted) in values.as_flattened_mut().iter_mut().zip(&self.counted) {
            *value = comparable(row.float(counted.feature)?, counted.nan_mode)?;
        }
        let bins = self.count_below(&values);
        for (bin, counted) in bins.as_flattened().iter().zip(&self.counted) {
            let cell = cells.get_mut(usize::from(counted.column)).ok_or(FormatError::TreeShape)?;
            *cell = *bin;
        }
        Ok(())
    }

    #[inline(never)]
    fn count_below<const N: usize>(&self, values: &[[f32; LANES]; N]) -> [[u8; LANES]; N] {
        let mut bins = [[0_u8; LANES]; N];
        let mut chunks = self.chunks.iter();
        for width in &self.widths {
            let places = bins.iter_mut().zip(values).take(usize::from(*width));
            for ((counts, compared), borders) in places.zip(&mut chunks) {
                *counts = count_chunk(*counts, compared, borders);
            }
        }
        bins
    }
}

#[inline]
fn count_chunk(
    mut counts: [u8; LANES],
    values: &[f32; LANES],
    borders: &[f32; LANES],
) -> [u8; LANES] {
    for ((count, value), border) in counts.iter_mut().zip(values).zip(borders) {
        *count += u8::from(*border < *value);
    }
    counts
}

/// A chunk of a row of borders; no value is above an infinity.
fn padded(borders: &[f32]) -> [f32; LANES] {
    let mut chunk = [f32::INFINITY; LANES];
    for (slot, border) in chunk.iter_mut().zip(borders) {
        *slot = *border;
    }
    chunk
}

impl Counted {
    fn new(column: &FloatColumn) -> Option<Self> {
        Some(Self {
            feature: column.feature,
            column: u16::try_from(column.column).ok()?,
            nan_mode: column.nan_mode,
        })
    }
}

/// How many of the features with the most borders to search, so that a row
/// takes the least time. No more are counted than a large row holds.
fn cheapest_split(columns: &[FloatColumn]) -> usize {
    // A row of borders has a chunk for every 16 features that reach it, so the
    // chunks of all rows are the borders of every 16th feature. One pass from
    // the end keeps such a sum for each of the 16 places to begin at: a model
    // file decides how many features there are.
    let mut chunks = [0_usize; LANES];
    let mut best = (columns.len().saturating_mul(SEARCH_COST), columns.len());
    for (searched, column) in columns.iter().enumerate().rev() {
        if columns.len() - searched > LARGE * LANES {
            break;
        }
        let Some(sum) = chunks.get_mut(searched % LANES) else { break };
        *sum = sum.saturating_add(column.borders.len());
        let cost = searched.saturating_mul(SEARCH_COST) + *sum + SETUP_COST;
        best = best.min((cost, searched));
    }
    best.1
}

#[cfg(test)]
mod tests {
    #![expect(clippy::expect_used, reason = "a panic in a test is a failed test")]

    use super::{
        BorderRows, FloatColumn, LANES, LARGE, SEARCH_COST, SETUP_COST, SMALL, cheapest_split,
    };
    use crate::error::{Error, ShapeError};
    use crate::row::FloatRow;
    use crate::types::{FeatureIndex, NanMode, narrow_to_f32};

    /// Features in reverse order of their columns, with borders at 0, 1, 2...
    fn columns(borders: &[u32], nan_mode: NanMode) -> Vec<FloatColumn> {
        borders
            .iter()
            .enumerate()
            .map(|(column, count)| FloatColumn {
                feature: FeatureIndex::new(borders.len() - 1 - column).expect("a small index"),
                nan_mode,
                borders: (0..*count)
                    .map(|border| f32::from(u16::try_from(border).expect("small")))
                    .collect(),
                column,
            })
            .collect()
    }

    fn check(borders: &[u32], nan_mode: NanMode) {
        let columns = columns(borders, nan_mode);
        let mut sorted = columns.clone();
        sorted.sort_by_key(|column| std::cmp::Reverse(column.borders.len()));
        let chosen = BorderRows::new(columns.clone()).expect("the borders fit");
        let counted = BorderRows::with_split(sorted, 0).expect("the borders fit");
        let special = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e300_f64,
            -1e300_f64,
            -0.0_f64,
            1e-50_f64,
        ];
        for shift in 0..300_u32 {
            let values: Vec<f64> = (0..borders.len())
                .map(|feature| {
                    let feature = u32::try_from(feature).expect("small") + shift;
                    let place = usize::try_from(feature % 97).expect("small");
                    special
                        .get(place)
                        .copied()
                        .unwrap_or_else(|| f64::from(feature % 520) / 2.0_f64)
                })
                .collect();
            let mut cells = vec![u8::MAX; borders.len()];
            chosen.fill(&FloatRow::new(&values), &mut cells).expect("the row is valid");
            let mut all_counted = vec![u8::MAX; borders.len()];
            counted.fill(&FloatRow::new(&values), &mut all_counted).expect("the row is valid");
            assert_eq!(cells, all_counted, "both ways give the same bins");
            for (cell, column) in cells.iter().zip(&columns) {
                let value = *values.get(column.feature.get()).expect("a value");
                assert_eq!(usize::from(*cell), bin(column, value), "{value} in {column:?}");
            }
        }
    }

    /// The definition of a bin.
    fn bin(column: &FloatColumn, value: f64) -> usize {
        match (value.is_nan(), column.nan_mode) {
            (true, NanMode::Min) => 0,
            (true, NanMode::Max | NanMode::Forbidden) => column.borders.len(),
            (false, _) => {
                let value = narrow_to_f32(value);
                column.borders.iter().filter(|border| value > **border).count()
            }
        }
    }

    #[test]
    fn every_bin_is_the_count_of_the_borders_below() {
        for features in [1, LANES - 1, LANES, LANES + 1, SMALL * LANES, SMALL * LANES + 1] {
            let borders: Vec<u32> = (0..features)
                .map(|index| u32::try_from(index * 37 % 256).expect("small"))
                .collect();
            check(&borders, NanMode::Min);
            check(&borders, NanMode::Max);
            check(&vec![3; features], NanMode::Max);
        }
        check(&vec![1; LARGE * LANES], NanMode::Min);
    }

    #[test]
    fn features_with_many_borders_are_searched_and_the_rest_is_counted() {
        let mut mixed = vec![255];
        mixed.extend([2; 40]);
        assert_eq!(cheapest_split(&columns(&mixed, NanMode::Min)), 1);
        assert_eq!(cheapest_split(&columns(&[2; 40], NanMode::Min)), 0);
        assert_eq!(cheapest_split(&columns(&[2; 8], NanMode::Min)), 8, "the setup costs more");
        assert_eq!(cheapest_split(&columns(&[255, 255], NanMode::Min)), 2);
        assert_eq!(cheapest_split(&columns(&[], NanMode::Min)), 0);
    }

    #[test]
    fn the_split_is_the_cheapest_of_all() {
        let cost = |borders: &[u32], searched: usize| {
            let counted = borders.iter().skip(searched).step_by(LANES);
            let chunks: usize = counted.map(|count| usize::try_from(*count).expect("small")).sum();
            let setup = if searched < borders.len() { SETUP_COST } else { 0 };
            searched * SEARCH_COST + chunks + setup
        };
        for features in [1, 15, 16, 17, 40, 130, 300] {
            for most in [1, 3, 30, 255] {
                let mut borders: Vec<u32> = (0..features).map(|place| place * 37 % most).collect();
                borders.sort_by_key(|count| std::cmp::Reverse(*count));
                let least = (0..=borders.len()).map(|searched| cost(&borders, searched)).min();
                let chosen = cheapest_split(&columns(&borders, NanMode::Min));
                assert_eq!(Some(cost(&borders, chosen)), least, "{features} features, {most}");
            }
        }
    }

    #[test]
    fn borders_past_a_byte_build_nothing_and_a_large_row_bounds_the_counted() {
        assert!(BorderRows::new(columns(&[256], NanMode::Min)).is_none());
        let wide = columns(&vec![1; LARGE * LANES + 3], NanMode::Min);
        assert_eq!(cheapest_split(&wide), 3);
        let rows = BorderRows::new(wide).expect("the borders fit");
        let mut cells = vec![u8::MAX; LARGE * LANES + 3];
        rows.fill(&FloatRow::new(&vec![1.0_f64; cells.len()]), &mut cells).expect("a valid row");
        assert!(cells.iter().all(|cell| *cell == 1), "searched and counted features alike");
    }

    #[test]
    fn a_forbidden_nan_is_an_error_in_both_parts() {
        let columns = columns(&[255, 2, 2], NanMode::Forbidden);
        let rows = BorderRows::with_split(columns, 1).expect("they fit");
        for place in 0..3_usize {
            let values: [f64; 3] =
                std::array::from_fn(|feature| if feature == place { f64::NAN } else { 1.0_f64 });
            let result = rows.fill(&FloatRow::new(&values), &mut [0; 3]);
            assert!(matches!(result, Err(Error::Shape(ShapeError::NanForbidden))), "{place}");
        }
    }
}
