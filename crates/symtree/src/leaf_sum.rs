//! Adding one tree's leaves to the sums of a row block.
//!
//! Every row reads the leaf its index selects. A loop over the rows is easy to
//! vectorize, and with AVX-512 enabled the compiler reads the leaves with a
//! gather instruction. Measured on an Ice Lake server, that loop took about
//! five times as long as one with separate loads. So with AVX-512 the rows are
//! added in groups of a fixed size by a function that stays out of line: its
//! loop is unrolled before the vectorizer runs, and no loop over the rows is
//! left to turn into a gather. The rows after the last group are added by
//! smaller calls of the same kind. Without AVX-512 one output needs no groups;
//! several outputs are added by groups too, which took less time from
//! [`FEW`] rows on.

use crate::error::FormatError;

/// Rows of one group.
const GROUP: usize = 8;

/// Fewer rows than this are added to several outputs without a call.
const FEW: usize = 16;

/// Whether the compiler turns a plain loop over the rows into gathers, which
/// take longer than the loads they replace.
const GATHERS: bool = cfg!(target_feature = "avx512f");

/// Whether `rows` are few enough to add several outputs without a call.
#[inline]
pub(crate) const fn adds_without_calls(rows: usize) -> bool {
    rows < FEW && !GATHERS
}

/// Add the leaf each index selects to the sum of its row.
///
/// With `leaves` of a fixed size that every index fits, the compiler drops the
/// check of the index.
#[inline]
pub(crate) fn add_leaves<T: AsRef<[f64]> + ?Sized, I: Copy + Into<usize>>(
    leaves: &T,
    indexes: &[I],
    sums: &mut [f64],
) -> Result<(), FormatError> {
    if !GATHERS {
        let mut sum_groups = sums.chunks_exact_mut(4);
        let mut index_groups = indexes.chunks_exact(4);
        for (sum_group, index_group) in (&mut sum_groups).zip(&mut index_groups) {
            add_rows(leaves, index_group, sum_group)?;
        }
        return add_rows(leaves, index_groups.remainder(), sum_groups.into_remainder());
    }
    add_leaves_by_groups(leaves, indexes, sums)
}

/// [`add_leaves`] with no loop over the rows that a gather could replace.
fn add_leaves_by_groups<T: AsRef<[f64]> + ?Sized, I: Copy + Into<usize>>(
    leaves: &T,
    indexes: &[I],
    sums: &mut [f64],
) -> Result<(), FormatError> {
    let (rest, sum_rest) = add_groups::<GROUP, _, _>(leaves, indexes, sums)?;
    let (rest, sum_rest) = add_groups::<4, _, _>(leaves, rest, sum_rest)?;
    add_groups::<1, _, _>(leaves, rest, sum_rest).map(|_rest| ())
}

#[inline]
fn add_rows<T: AsRef<[f64]> + ?Sized, I: Copy + Into<usize>>(
    leaves: &T,
    indexes: &[I],
    sums: &mut [f64],
) -> Result<(), FormatError> {
    for (sum, index) in sums.iter_mut().zip(indexes) {
        *sum += *leaves.as_ref().get((*index).into()).ok_or(FormatError::TreeShape)?;
    }
    Ok(())
}

/// Add the whole groups of `ROWS` rows and return the rows after them.
#[inline]
fn add_groups<'rows, const ROWS: usize, T: AsRef<[f64]> + ?Sized, I: Copy + Into<usize>>(
    leaves: &T,
    indexes: &'rows [I],
    sums: &'rows mut [f64],
) -> Result<(&'rows [I], &'rows mut [f64]), FormatError> {
    let mut sum_groups = sums.chunks_exact_mut(ROWS);
    let mut index_groups = indexes.chunks_exact(ROWS);
    for (sum_group, index_group) in (&mut sum_groups).zip(&mut index_groups) {
        let sum_group: &mut [f64; ROWS] =
            sum_group.try_into().map_err(|_error| FormatError::TreeShape)?;
        let index_group = index_group.try_into().map_err(|_error| FormatError::TreeShape)?;
        add_group(leaves, index_group, sum_group)?;
    }
    Ok((index_groups.remainder(), sum_groups.into_remainder()))
}

#[inline(never)]
fn add_group<const ROWS: usize, T: AsRef<[f64]> + ?Sized, I: Copy + Into<usize>>(
    leaves: &T,
    indexes: &[I; ROWS],
    sums: &mut [f64; ROWS],
) -> Result<(), FormatError> {
    add_rows(leaves, indexes, sums)
}

/// Add the `N` leaves each index selects to the `N` sums of its row. As in
/// [`add_leaves`], `leaves` of a fixed size need no check of the index.
#[inline]
pub(crate) fn add_leaf_vectors<const N: usize, T: AsRef<[f64]> + ?Sized, I: Copy + Into<usize>>(
    leaves: &T,
    indexes: &[I],
    sums: &mut [f64],
) -> Result<(), FormatError> {
    if adds_without_calls(indexes.len()) {
        for (row, index) in sums.chunks_exact_mut(N).zip(indexes) {
            add_vector::<N>(leaves.as_ref(), (*index).into(), row)?;
        }
        return Ok(());
    }
    let mut sum_groups = sums.chunks_exact_mut(GROUP * N);
    let mut index_groups = indexes.chunks_exact(GROUP);
    for (sum_group, index_group) in (&mut sum_groups).zip(&mut index_groups) {
        let index_group = index_group.try_into().map_err(|_error| FormatError::TreeShape)?;
        add_vector_group::<N, T, I>(leaves, index_group, sum_group)?;
    }
    let rows = sum_groups.into_remainder().chunks_exact_mut(N);
    for (row, index) in rows.zip(index_groups.remainder()) {
        add_vector::<N>(leaves.as_ref(), (*index).into(), row)?;
    }
    Ok(())
}

#[inline(never)]
fn add_vector_group<const N: usize, T: AsRef<[f64]> + ?Sized, I: Copy + Into<usize>>(
    leaves: &T,
    indexes: &[I; GROUP],
    sums: &mut [f64],
) -> Result<(), FormatError> {
    for (row, index) in indexes.iter().enumerate() {
        let row = sums.get_mut(row * N..row * N + N).ok_or(FormatError::TreeShape)?;
        add_vector::<N>(leaves.as_ref(), (*index).into(), row)?;
    }
    Ok(())
}

/// The leaves of a tree with three outputs that a byte selects, and one value
/// more: the last leaf is read as four values too.
pub(crate) const TRIPLE_WINDOW: usize = 256 * 3 + 1;

/// Add the three leaves each index selects, and the value after them, to the
/// four sums of its row. The fourth sum means nothing.
pub(crate) fn add_leaf_triples(
    leaves: &[f64; TRIPLE_WINDOW],
    indexes: &[u8],
    sums: &mut [[f64; 4]],
) -> Result<(), FormatError> {
    let mut sum_groups = sums.chunks_exact_mut(GROUP);
    let mut index_groups = indexes.chunks_exact(GROUP);
    for (sum_group, index_group) in (&mut sum_groups).zip(&mut index_groups) {
        let sum_group = sum_group.try_into().map_err(|_error| FormatError::TreeShape)?;
        let index_group: &[u8; GROUP] =
            index_group.try_into().map_err(|_error| FormatError::TreeShape)?;
        add_triple_group(leaves, *index_group, sum_group)?;
    }
    add_rest_triples(leaves, index_groups.remainder(), sum_groups.into_remainder())
}

#[inline(never)]
fn add_triple_group(
    leaves: &[f64; TRIPLE_WINDOW],
    indexes: [u8; GROUP],
    sums: &mut [[f64; 4]; GROUP],
) -> Result<(), FormatError> {
    for (row, index) in sums.iter_mut().zip(indexes) {
        let start = usize::from(index) * 3;
        let values = leaves.get(start..start + 4).ok_or(FormatError::TreeShape)?;
        let values: &[f64; 4] = values.try_into().map_err(|_error| FormatError::TreeShape)?;
        for (sum, value) in row.iter_mut().zip(values) {
            *sum += *value;
        }
    }
    Ok(())
}

/// [`add_leaf_triples`] for leaves with no value after the last one.
pub(crate) fn add_rest_triples(
    leaves: &[f64],
    indexes: &[u8],
    sums: &mut [[f64; 4]],
) -> Result<(), FormatError> {
    for (row, index) in sums.iter_mut().zip(indexes) {
        let start = usize::from(*index) * 3;
        let values = leaves.get(start..start + 3).ok_or(FormatError::TreeShape)?;
        for (sum, value) in row.iter_mut().zip(values) {
            *sum += *value;
        }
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

    use super::{
        GROUP, TRIPLE_WINDOW, add_leaf_triples, add_leaf_vectors, add_leaves, add_leaves_by_groups,
        add_rest_triples,
    };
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
            let mut grouped = sums.clone();
            add_leaves(table.as_slice(), &rows_indexes, &mut sums).expect("indexes are in range");
            assert_eq!(bits(&sums), bits(&expected), "{rows} rows");
            add_leaves_by_groups(table.as_slice(), &rows_indexes, &mut grouped).expect("in range");
            assert_eq!(bits(&grouped), bits(&expected), "{rows} rows by groups");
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
            add_leaf_vectors::<3, _, u8>(table.as_slice(), &rows_indexes, &mut sums)
                .expect("in range");
            assert_eq!(bits(&sums), bits(&expected), "{rows} rows");
        }
    }

    #[test]
    fn three_sums_kept_as_four_are_the_sums_of_three() {
        let table = leaves(u32::try_from(TRIPLE_WINDOW).expect("a small table"));
        let window = table.as_slice().try_into().expect("a whole window");
        for rows in 0..=GROUP * 3 {
            let mut rows_indexes = indexes(rows, u8::MAX);
            if let Some(last) = rows_indexes.last_mut() {
                *last = u8::MAX;
            }
            let mut expected = vec![0.0; 3 * rows];
            add_leaf_vectors::<3, _, u8>(table.as_slice(), &rows_indexes, &mut expected)
                .expect("in range");
            let (mut padded, mut rest) = (vec![[0.0; 4]; rows], vec![[0.0; 4]; rows]);
            add_leaf_triples(window, &rows_indexes, &mut padded).expect("in range");
            let exact = table.split_last().expect("a table").1;
            add_rest_triples(exact, &rows_indexes, &mut rest).expect("in range");
            for sums in [padded, rest] {
                let triples: Vec<f64> =
                    sums.iter().flat_map(|row| row.iter().take(3).copied()).collect();
                assert_eq!(bits(&triples), bits(&expected), "{rows} rows");
            }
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
            let grouped = add_leaves_by_groups(table.as_slice(), &rows_indexes, &mut sums);
            assert!(matches!(grouped, Err(FormatError::TreeShape)), "grouped row {position}");
            let mut pairs = vec![0.0; 2 * (GROUP + 2)];
            let vector = add_leaf_vectors::<1, _, u8>(table.as_slice(), &rows_indexes, &mut pairs);
            assert!(matches!(vector, Err(FormatError::TreeShape)), "vector row {position}");
        }
    }
}
