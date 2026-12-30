use burn::prelude::*;

/// A contiguous token stream used for next-token prediction.
///
/// Sample `i` consists of `input = tokens[i..i + block_size]` and
/// `target = tokens[i + 1..i + block_size + 1]`, i.e. every target token is
/// the input token shifted left by one position.
#[derive(Debug, Clone)]
pub struct LanguageModelDataset {
    tokens: Vec<usize>,
    block_size: usize,
}

impl LanguageModelDataset {
    pub fn new(tokens: Vec<usize>, block_size: usize) -> Self {
        assert!(block_size > 0, "block_size must be positive");
        assert!(
            tokens.len() > block_size,
            "need more than block_size={block_size} tokens, got {}",
            tokens.len()
        );
        Self { tokens, block_size }
    }

    /// Number of valid starting offsets in the token stream.
    pub fn len(&self) -> usize {
        self.tokens.len() - self.block_size
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }

    /// Return the `(input, target)` token sequences for sample `index`.
    pub fn get(&self, index: usize) -> (Vec<usize>, Vec<usize>) {
        assert!(
            index < self.len(),
            "sample index {index} out of range (dataset has {} samples)",
            self.len()
        );
        let input = self.tokens[index..index + self.block_size].to_vec();
        let target = self.tokens[index + 1..index + self.block_size + 1].to_vec();
        (input, target)
    }

    /// Gather samples by index into a pair of `[batch_size, block_size]` tensors.
    pub fn batch<B: Backend>(
        &self,
        indices: &[usize],
        device: &B::Device,
    ) -> (Tensor<B, 2, Int>, Tensor<B, 2, Int>) {
        let samples: Vec<_> = indices.iter().map(|&i| self.get(i)).collect();
        collate(&samples, device)
    }
}

/// Split a token stream into train/validation parts.
pub fn train_val_split(tokens: Vec<usize>, val_ratio: f64) -> (Vec<usize>, Vec<usize>) {
    assert!(
        val_ratio > 0.0 && val_ratio < 1.0,
        "val_ratio must be in (0, 1), got {val_ratio}"
    );
    let total = tokens.len();
    let val_len = ((total as f64) * val_ratio).round().max(1.0) as usize;
    assert!(
        val_len < total,
        "not enough tokens ({total}) for validation split"
    );
    let split_at = total - val_len;
    let mut tokens = tokens;
    let val = tokens.split_off(split_at);
    (tokens, val)
}

/// Stack `(input, target)` samples into `[batch_size, block_size]` int tensors.
pub fn collate<B: Backend>(
    samples: &[(Vec<usize>, Vec<usize>)],
    device: &B::Device,
) -> (Tensor<B, 2, Int>, Tensor<B, 2, Int>) {
    let batch_size = samples.len();
    assert!(batch_size > 0, "cannot collate an empty batch");
    let block_size = samples[0].0.len();
    assert!(block_size > 0, "block_size must be positive");

    let mut inputs = Vec::with_capacity(batch_size * block_size);
    let mut targets = Vec::with_capacity(batch_size * block_size);
    for (input, target) in samples {
        assert_eq!(input.len(), block_size, "inconsistent input lengths");
        assert_eq!(target.len(), block_size, "inconsistent target lengths");
        inputs.extend(input.iter().map(|&id| to_int::<B>(id)));
        targets.extend(target.iter().map(|&id| to_int::<B>(id)));
    }

    let shape = [batch_size, block_size];
    let inputs = Tensor::<B, 2, Int>::from_data(TensorData::new(inputs, shape), device);
    let targets = Tensor::<B, 2, Int>::from_data(TensorData::new(targets, shape), device);
    (inputs, targets)
}

fn to_int<B: Backend>(value: usize) -> B::IntElem {
    (value as i64).elem::<B::IntElem>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray<f32, i32>;

    #[test]
    fn samples_are_shifted_by_one() {
        let dataset = LanguageModelDataset::new((0..10).collect(), 4);
        assert_eq!(dataset.len(), 6);
        assert_eq!(dataset.get(0), (vec![0, 1, 2, 3], vec![1, 2, 3, 4]));
        assert_eq!(dataset.get(5), (vec![5, 6, 7, 8], vec![6, 7, 8, 9]));
    }

    #[test]
    fn batch_has_expected_shape_and_values() {
        let device = Default::default();
        let dataset = LanguageModelDataset::new((0..10).collect(), 4);
        let (inputs, targets) = dataset.batch::<TestBackend>(&[0, 2], &device);

        assert_eq!(inputs.dims(), [2, 4]);
        assert_eq!(targets.dims(), [2, 4]);
        assert_eq!(
            inputs.into_data().to_vec::<i32>().unwrap(),
            vec![0, 1, 2, 3, 2, 3, 4, 5]
        );
        assert_eq!(
            targets.into_data().to_vec::<i32>().unwrap(),
            vec![1, 2, 3, 4, 3, 4, 5, 6]
        );
    }

    #[test]
    fn train_val_split_keeps_contiguous_tails() {
        let tokens: Vec<usize> = (0..10).collect();
        let (train, val) = train_val_split(tokens, 0.2);
        assert_eq!(train, (0..8).collect::<Vec<_>>());
        assert_eq!(val, vec![8, 9]);
    }

    #[test]
    #[should_panic(expected = "need more than block_size")]
    fn rejects_too_short_token_stream() {
        let _ = LanguageModelDataset::new(vec![1, 2, 3], 4);
    }
}
