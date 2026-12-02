//! Small statistics helpers for timing samples.
//!
//! The benchmark reports a median and a p99 over repeated runs. The sample
//! count is small (a handful of repetitions), so the implementation sorts and
//! indexes instead of keeping a histogram.

/// Median of the samples, or `None` when the slice is empty.
pub fn median(values: &[f64]) -> Option<f64> {
    let sorted = sorted(values);
    let length = sorted.len();
    if length == 0 {
        return None;
    }
    if length % 2 == 1 {
        let index = length / 2;
        return sorted.get(index).copied();
    }
    let upper = length / 2;
    let lower = upper.checked_sub(1)?;
    let low = sorted.get(lower).copied()?;
    let high = sorted.get(upper).copied()?;
    Some(f64::midpoint(low, high))
}

/// Nearest-rank percentile, or `None` when the slice is empty.
///
/// `percent` is clamped to `1..=100`; p99 over five samples is the maximum,
/// which is the intended conservative reading for a short run.
pub fn percentile(values: &[f64], percent: u32) -> Option<f64> {
    let sorted = sorted(values);
    let length = sorted.len();
    if length == 0 {
        return None;
    }
    let percent = percent.clamp(1, 100);
    let rank = (length * usize::try_from(percent).ok()?).div_ceil(100).max(1);
    let index = rank.min(length).checked_sub(1)?;
    sorted.get(index).copied()
}

fn sorted(values: &[f64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted
}

#[cfg(test)]
mod tests {
    use super::{median, percentile};

    #[test]
    fn median_of_odd_and_even_samples() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), Some(2.5));
        assert_eq!(median(&[]), None);
    }

    #[test]
    fn percentile_uses_the_nearest_rank() {
        let samples = [10.0, 20.0, 30.0, 40.0, 50.0];
        assert_eq!(percentile(&samples, 50), Some(30.0));
        assert_eq!(percentile(&samples, 99), Some(50.0));
        assert_eq!(percentile(&samples, 1), Some(10.0));
        assert_eq!(percentile(&[], 99), None);
    }
}
