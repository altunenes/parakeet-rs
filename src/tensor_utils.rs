#[cfg(feature = "ort")]
use crate::error::{Error, Result};
#[cfg(feature = "ort")]
use ndarray::{Array1, Array3, Array4};
#[cfg(feature = "ort")]
use ort::value::DynValue;

/// Extract a tensor as a flat `Array1<f32>` regardless of its ONNX shape.
/// Used for joint-network logits, which arrive as `[1, 1, 1, vocab]`.
#[cfg(feature = "ort")]
pub(crate) fn extract_flat_f32(value: &DynValue, name: &str) -> Result<Array1<f32>> {
    let (_, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|e| Error::Model(format!("Failed to extract {name}: {e}")))?;
    Ok(Array1::from_vec(data.to_vec()))
}

#[cfg(feature = "ort")]
pub(crate) fn extract_3d_f32(value: &DynValue, name: &str) -> Result<Array3<f32>> {
    let (shape, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|e| Error::Model(format!("Failed to extract {name}: {e}")))?;
    let dims = shape.as_ref();
    if dims.len() != 3 {
        return Err(Error::Model(format!(
            "Expected 3D tensor for {name}, got shape: {dims:?}"
        )));
    }
    Array3::from_shape_vec(
        (dims[0] as usize, dims[1] as usize, dims[2] as usize),
        data.to_vec(),
    )
    .map_err(|e| Error::Model(format!("Failed to reshape {name}: {e}")))
}

#[cfg(feature = "ort")]
pub(crate) fn extract_4d_f32(value: &DynValue, name: &str) -> Result<Array4<f32>> {
    let (shape, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|e| Error::Model(format!("Failed to extract {name}: {e}")))?;
    let dims = shape.as_ref();
    if dims.len() != 4 {
        return Err(Error::Model(format!(
            "Expected 4D tensor for {name}, got shape: {dims:?}"
        )));
    }
    Array4::from_shape_vec(
        (
            dims[0] as usize,
            dims[1] as usize,
            dims[2] as usize,
            dims[3] as usize,
        ),
        data.to_vec(),
    )
    .map_err(|e| Error::Model(format!("Failed to reshape {name}: {e}")))
}

#[cfg(feature = "ort")]
pub(crate) fn extract_1d_i64(value: &DynValue, name: &str) -> Result<Array1<i64>> {
    let (shape, data) = value
        .try_extract_tensor::<i64>()
        .map_err(|e| Error::Model(format!("Failed to extract {name}: {e}")))?;
    let dims = shape.as_ref();
    if dims.len() != 1 {
        return Err(Error::Model(format!(
            "Expected 1D tensor for {name}, got shape: {dims:?}"
        )));
    }
    Ok(Array1::from_vec(data.to_vec()))
}

#[cfg(feature = "ort")]
pub(crate) fn extract_scalar_i64(value: &DynValue, name: &str) -> Result<i64> {
    let (_, data) = value
        .try_extract_tensor::<i64>()
        .map_err(|e| Error::Model(format!("Failed to extract {name}: {e}")))?;
    data.first()
        .copied()
        .ok_or_else(|| Error::Model(format!("Empty tensor for {name}")))
}

/// Log-softmax of `row` at `idx`. `max` is the row's max, which callers often
/// already have from the argmax, so this is one pass.
pub(crate) fn log_softmax_at(row: &[f32], idx: usize, max: f32) -> f32 {
    let sum: f32 = row.iter().map(|x| (x - max).exp()).sum();
    row[idx] - max - sum.ln()
}

/// Log-softmax of a whole row of logits.
#[cfg(feature = "cohere")]
pub(crate) fn log_softmax(row: impl Iterator<Item = f32> + Clone) -> Vec<f32> {
    let max = row.clone().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = row.clone().map(|x| (x - max).exp()).sum();
    let log_sum = sum.ln();
    row.map(|x| x - max - log_sum).collect()
}

/// Greedy argmax over f32 logits: index and value of the first maximum
pub(crate) fn argmax_f32(values: impl IntoIterator<Item = f32>) -> (usize, f32) {
    let mut max_idx = 0;
    let mut max_val = f32::NEG_INFINITY;
    for (i, v) in values.into_iter().enumerate() {
        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }
    (max_idx, max_val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_picks_first_maximum() {
        assert_eq!(argmax_f32([0.1, 0.5, 0.3, 0.9, 0.2]).0, 3);
        assert_eq!(argmax_f32([1.0, 0.0, 1.0]).0, 0);
        assert_eq!(argmax_f32([f32::NAN, 0.5, 0.3]).0, 1);
        assert_eq!(argmax_f32([]), (0, f32::NEG_INFINITY));
    }

    const LOGITS: [f32; 5] = [2.0, -1.0, 0.5, 3.5, -4.0];

    #[test]
    fn log_softmax_at_is_a_log_prob() {
        let max = argmax_f32(LOGITS).1;
        let probs: Vec<f32> = (0..LOGITS.len())
            .map(|i| log_softmax_at(&LOGITS, i, max))
            .collect();
        assert!(probs.iter().all(|&p| p.is_finite() && p <= 0.0));
        assert_eq!(argmax_f32(probs.iter().copied()).0, 3);
        let total: f32 = probs.iter().map(|p| p.exp()).sum();
        assert!((total - 1.0).abs() < 1e-5, "sums to {total}");
    }

    #[cfg(feature = "cohere")]
    #[test]
    fn log_softmax_matches_log_softmax_at() {
        let max = argmax_f32(LOGITS).1;
        let row = log_softmax(LOGITS.into_iter());
        for (i, &p) in row.iter().enumerate() {
            assert_eq!(p, log_softmax_at(&LOGITS, i, max));
        }
    }
}
