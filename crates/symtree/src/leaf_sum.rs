//! Adding one tree's leaves to the sums of a row block.
//!
//! Every row reads the leaf its index selects. A loop over the rows is easy to
//! vectorize, and with AVX-512 enabled the compiler reads the leaves with a
//! gather instruction. Measured on an Ice Lake server, that loop took about
//! five times as long as one with separate loads. So the rows are added in
//! groups of a fixed size by a function that stays out of line: its loop is
//! unrolled before the vectorizer runs, and no loop over the rows is left to
//! turn into a gather.

use crate::error::FormatError;

/// Rows of one group.
const GROUP: usize = 8;

/// Add the leaf each index selects to the sum of its row.
///
/// With `leaves` of a fixed size that every index fits, the compiler drops the
/// check of the index.
pub(crate) fn add_leaves<T: AsRef<[f64]> + ?Sized, I: Copy + Default + Into<usize>>(
    leaves: &T,
    indexes: &[I],
    sums: &mut [f64],
) -> Result<(), FormatError> {
    let mut sum_groups = sums.chunks_exact_mut(GROUP);
    let mut index_groups = indexes.chunks_exact(GROUP);
    for (sum_group, index_group) in (&mut sum_groups).zip(&mut index_groups) {
        let sum_group = sum_group.try_into().map_err(|_error| FormatError::TreeShape)?;
        let index_group = index_group.try_into().map_err(|_error| FormatError::TreeShape)?;
        add_group(leaves, index_group, sum_group)?;
    }
    add_rest(leaves, index_groups.remainder(), sum_groups.into_remainder())
}

/// Add the rows after the last whole group, as a group padded with leaf 0.
fn add_rest<T: AsRef<[f64]> + ?Sized, I: Copy + Default + Into<usize>>(
    leaves: &T,
    indexes: &[I],
    sums: &mut [f64],
) -> Result<(), FormatError> {
    if sums.is_empty() {
        return Ok(());
    }
    let mut index_group = [I::default(); GROUP];
    let mut sum_group = [0.0_f64; GROUP];
    for (slot, index) in index_group.iter_mut().zip(indexes) {
        *slot = *index;
    }
    for (slot, sum) in sum_group.iter_mut().zip(&*sums) {
        *slot = *sum;
    }
    add_group(leaves, &index_group, &mut sum_group)?;
    for (sum, slot) in sums.iter_mut().zip(sum_group) {
        *sum = slot;
    }
    Ok(())
}

#[inline(never)]
fn add_group<T: AsRef<[f64]> + ?Sized, I: Copy + Into<usize>>(
    leaves: &T,
    indexes: &[I; GROUP],
    sums: &mut [f64; GROUP],
) -> Result<(), FormatError> {
    for (sum, index) in sums.iter_mut().zip(indexes) {
        *sum += *leaves.as_ref().get((*index).into()).ok_or(FormatError::TreeShape)?;
    }
    Ok(())
}

/// Add the `N` leaves each index selects to the `N` sums of its row.
pub(crate) fn add_leaf_vectors<const N: usize, I: Copy + Into<usize>>(
    leaves: &[f64],
    indexes: &[I],
    sums: &mut [f64],
) -> Result<(), FormatError> {
    let mut sum_groups = sums.chunks_exact_mut(GROUP * N);
    let mut index_groups = indexes.chunks_exact(GROUP);
    for (sum_group, index_group) in (&mut sum_groups).zip(&mut index_groups) {
        let index_group = index_group.try_into().map_err(|_error| FormatError::TreeShape)?;
        add_vector_group::<N, I>(leaves, index_group, sum_group)?;
    }
    let rows = sum_groups.into_remainder().chunks_exact_mut(N);
    for (row, index) in rows.zip(index_groups.remainder()) {
        add_vector::<N>(leaves, (*index).into(), row)?;
    }
    Ok(())
}

#[inline(never)]
fn add_vector_group<const N: usize, I: Copy + Into<usize>>(
    leaves: &[f64],
    indexes: &[I; GROUP],
    sums: &mut [f64],
) -> Result<(), FormatError> {
    for (row, index) in indexes.iter().enumerate() {
        let row = sums.get_mut(row * N..row * N + N).ok_or(FormatError::TreeShape)?;
        add_vector::<N>(leaves, (*index).into(), row)?;
    }
    Ok(())
}

#[inline]
fn add_vector<const N: usize>(
    leaves: &[f64],
    index: usize,
    row: &mut [f64],
) -> Result<(), FormatError> {
    let values = leaves.get(index * N..index * N + N).ok_or(FormatError::TreeShape)?;
    let values: &[f64; N] = values.try_into().map_err(|_error| FormatError::TreeShape)?;
    let row: &mut [f64; N] = row.try_into().map_err(|_error| FormatError::TreeShape)?;
    for (sum, value) in row.iter_mut().zip(values) {
        *sum += *value;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::default_numeric_fallback,
        clippy::expect_used,
        reason = "test literals are exact and a panic is a failed test"
    )]

    use super::{GROUP, add_leaf_vectors, add_leaves};
    use crate::error::FormatError;

    /// Leaf `k` is `0.1 * k`, so a wrong leaf or a wrong order changes bits.
    fn leaves(count: u32) -> Vec<f64> {
        (0..count).map(|leaf| 0.1 * f64::from(leaf)).collect()
    }

    fn indexes(rows: usize, leaves: u8) -> Vec<u8> {
        (0..=u8::MAX).cycle().map(|row| row.wrapping_mul(7) % leaves).take(rows).collect()
    }

    fn starts(count: usize) -> Vec<f64> {
        leaves(1_000).into_iter().skip(1).step_by(3).take(count).collect()
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    #[test]
    fn every_row_gets_its_leaf_whatever_the_rest_after_the_groups() {
        let table = leaves(16);
        for rows in 0..=GROUP * 3 {
            let rows_indexes = indexes(rows, 16);
            let mut sums = starts(rows);
            let expected: Vec<f64> = sums
                .iter()
                .zip(&rows_indexes)
                .map(|(sum, index)| sum + table.get(usize::from(*index)).expect("a leaf"))
                .collect();
            add_leaves(table.as_slice(), &rows_indexes, &mut sums).expect("indexes are in range");
            assert_eq!(bits(&sums), bits(&expected), "{rows} rows");
        }
    }

    #[test]
    fn every_row_gets_its_vector_whatever_the_rest_after_the_groups() {
        let table = leaves(3 * 16);
        for rows in 0..=GROUP * 3 {
            let rows_indexes = indexes(rows, 16);
            let mut sums = starts(3 * rows);
            let picked = rows_indexes.iter().flat_map(|index| {
                table.iter().skip(3 * usize::from(*index)).take(3).copied().collect::<Vec<_>>()
            });
            let expected: Vec<f64> =
                sums.iter().zip(picked).map(|(sum, leaf)| sum + leaf).collect();
            add_leaf_vectors::<3, u8>(&table, &rows_indexes, &mut sums).expect("in range");
            assert_eq!(bits(&sums), bits(&expected), "{rows} rows");
        }
    }

    #[test]
    fn an_index_past_the_leaves_is_an_error_in_a_group_and_after_it() {
        let table = leaves(4);
        for position in [0, GROUP - 1, GROUP, GROUP + 1] {
            let mut rows_indexes = vec![0_u8; GROUP + 2];
            *rows_indexes.get_mut(position).expect("a row") = 4;
            let mut sums = vec![0.0; GROUP + 2];
            let scalar = add_leaves(table.as_slice(), &rows_indexes, &mut sums);
            assert!(matches!(scalar, Err(FormatError::TreeShape)), "row {position}");
            let mut pairs = vec![0.0; 2 * (GROUP + 2)];
            let vector = add_leaf_vectors::<1, u8>(&table, &rows_indexes, &mut pairs);
            assert!(matches!(vector, Err(FormatError::TreeShape)), "vector row {position}");
        }
    }
}
