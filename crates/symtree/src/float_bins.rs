//! Binarizing one float feature for a group of rows.
//!
//! Both batch kernels keep one byte column per float feature. They read the
//! rows in groups: the rows of a group stay in cache while every feature is
//! read from them, and the values of one feature become one array, so the
//! compiler compares several of them with a border in one instruction.

use crate::error::{Error, FormatError, ShapeError};
use crate::types::{NanMode, narrow_to_f32};

/// Rows whose features are read together.
pub(crate) const GROUP_ROWS: usize = 64;

/// Rows compared with a border together when there is no whole group.
pub(crate) const PART_ROWS: usize = 16;

/// Most borders a value is compared with one by one; past it a binary search
/// takes fewer steps than the vectorized count.
pub(crate) const COUNTED_BORDERS: usize = 64;

/// The cells of one float feature for up to [`GROUP_ROWS`] rows.
pub(crate) struct FloatCells<'cells> {
    pub(crate) nan_mode: NanMode,
    pub(crate) borders: &'cells [f32],
    pub(crate) cells: &'cells mut [u8],
}

impl FloatCells<'_> {
    /// Write the count of borders strictly below the value of each row.
    ///
    /// Fewer rows than a part are searched one by one without the buffer: a
    /// wide model would pay for it once per feature, and a small one for the
    /// zeros it starts with. So are the rows of a feature with many borders.
    #[inline]
    pub(crate) fn write<T>(
        self,
        rows: &[T],
        buffer: &mut Option<[f64; GROUP_ROWS]>,
        read: impl Fn(&T) -> Result<f64, ShapeError>,
    ) -> Result<(), Error> {
        if rows.len() >= PART_ROWS && self.borders.len() <= COUNTED_BORDERS {
            return self.write_counts(rows, buffer, read);
        }
        self.search(rows, read)
    }

    /// [`Self::write`] for fewer rows than [`PART_ROWS`].
    #[inline]
    pub(crate) fn search<T>(
        self,
        rows: &[T],
        read: impl Fn(&T) -> Result<f64, ShapeError>,
    ) -> Result<(), Error> {
        for (cell, row) in self.cells.iter_mut().zip(rows) {
            *cell = search(read(row)?, self.nan_mode, self.borders)?;
        }
        Ok(())
    }

    /// Read the values of many rows to `buffer` and count them together: a
    /// whole group at once, a shorter one in parts of [`PART_ROWS`]. The rows
    /// after the last part are searched one by one.
    fn write_counts<T>(
        self,
        rows: &[T],
        buffer: &mut Option<[f64; GROUP_ROWS]>,
        read: impl Fn(&T) -> Result<f64, ShapeError>,
    ) -> Result<(), Error> {
        let Self { nan_mode, borders, cells } = self;
        let buffer = buffer.get_or_insert([0.0_f64; GROUP_ROWS]);
        // The places after the last row keep what they held, and are not read.
        for (value, row) in buffer.iter_mut().zip(rows) {
            *value = read(row)?;
        }
        if let Ok(whole) = <&mut [u8; GROUP_ROWS]>::try_from(&mut *cells) {
            *whole = count_below(comparable_part(buffer, nan_mode)?, borders);
            return Ok(());
        }
        let mut value_parts = buffer.chunks_exact(PART_ROWS);
        let mut cell_parts = cells.chunks_exact_mut(PART_ROWS);
        for (cell_part, value_part) in (&mut cell_parts).zip(&mut value_parts) {
            let part: &[f64; PART_ROWS] =
                value_part.try_into().map_err(|_error| FormatError::TreeShape)?;
            cell_part.copy_from_slice(&count_below(comparable_part(part, nan_mode)?, borders));
        }
        let rest = value_parts.next().unwrap_or_default();
        for (cell, value) in cell_parts.into_remainder().iter_mut().zip(rest) {
            *cell = search(*value, nan_mode, borders)?;
        }
        Ok(())
    }
}

/// The count of borders strictly below one value.
#[inline]
fn search(value: f64, nan_mode: NanMode, borders: &[f32]) -> Result<u8, Error> {
    let value = comparable(value, nan_mode)?;
    let below = borders.partition_point(|border| *border < value);
    u8::try_from(below).map_err(|_error| FormatError::LimitExceeded.into())
}

/// The value the borders are compared with. A `NaN` is above no border as it
/// is, and an infinity is above every border, because borders are finite.
#[inline]
pub(crate) const fn comparable(value: f64, nan_mode: NanMode) -> Result<f32, ShapeError> {
    let narrowed = narrow_to_f32(value);
    if !narrowed.is_nan() {
        return Ok(narrowed);
    }
    match nan_mode {
        NanMode::Min => Ok(narrowed),
        NanMode::Max => Ok(f32::INFINITY),
        NanMode::Forbidden => Err(ShapeError::NanForbidden),
    }
}

/// [`comparable`] for many rows; with [`NanMode::Min`] it has nothing to check.
#[inline]
fn comparable_part<const ROWS: usize>(
    values: &[f64; ROWS],
    nan_mode: NanMode,
) -> Result<[f32; ROWS], ShapeError> {
    let mut narrowed = values.map(narrow_to_f32);
    if matches!(nan_mode, NanMode::Min) {
        return Ok(narrowed);
    }
    for (slot, value) in narrowed.iter_mut().zip(values) {
        *slot = comparable(*value, nan_mode)?;
    }
    Ok(narrowed)
}

/// The count of borders strictly below each value.
///
/// Every value is compared with every border, but the values are the inner
/// loop, so the compiler compares several of them in one instruction.
#[inline]
fn count_below<const ROWS: usize>(values: [f32; ROWS], borders: &[f32]) -> [u8; ROWS] {
    let mut counts = [0_u32; ROWS];
    for border in borders {
        for (count, value) in counts.iter_mut().zip(&values) {
            *count += u32::from(*border < *value);
        }
    }
    counts.map(|count| count.to_le_bytes()[0])
}
