use burn::{
    module::Module,
    nn::{
        Dropout, Embedding, EmbeddingConfig, Initializer, LayerNorm, LayerNormConfig, Linear,
        LinearConfig,
    },
    prelude::*,
};

use super::transformer::{TransformerBlock, TransformerBlockConfig};

#[derive(Module, Debug)]
pub struct SimpleGptModel<B: Backend> {
    tok_emb: Embedding<B>,
    pos_emb: Embedding<B>,
    drop_emb: Dropout,
    trf_blocks: Vec<TransformerBlock<B>>,
    final_norm: LayerNorm<B>,
    out_head: Linear<B>,
}

impl<B: Backend> SimpleGptModel<B> {
    pub fn forward(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let [batch_size, seq_len] = input.shape().dims();
        let tok_embeds = self.tok_emb.forward(input.clone());
        let pos_indices = Tensor::<B, 1, Int>::arange(0..seq_len as i64, &input.device());

        let pos_embeds = self
            .pos_emb
            .forward(pos_indices.unsqueeze().repeat(&[batch_size, 0]));

        let mut x = tok_embeds + pos_embeds;
        x = self.drop_emb.forward(x);
        for block in &self.trf_blocks {
            x = block.forward(x);
        }
        x = self.final_norm.forward(x);
        self.out_head.forward(x)
    }

    /// Number of trainable scalar parameters in the model.
    pub fn num_params(&self) -> usize {
        let mut total = 0usize;
        self.visit(&mut ParamCounter(&mut total));
        total
    }

    /// Maximum sequence length the model was built for.
    pub fn max_context(&self) -> usize {
        let [context_len, _] = self.pos_emb.weight.dims();
        context_len
    }
}

struct ParamCounter<'a>(&'a mut usize);

impl<'a, B: Backend> burn::module::ModuleVisitor<B> for ParamCounter<'a> {
    fn visit_float<const D: usize>(&mut self, _id: burn::module::ParamId, tensor: &Tensor<B, D>) {
        *self.0 += tensor.dims().iter().product::<usize>();
    }
}

#[derive(Config, Debug)]
pub struct SimpleGptConfig {
    pub vocab_size: usize,
    pub emb_dim: usize,
    #[config(default = 256)]
    pub context_len: usize,
    #[config(default = 0.1)]
    pub drop_rate: f64,
    #[config(default = 12)]
    pub n_layers: usize,
    #[config(default = 12)]
    pub n_heads: usize,
    #[config(default = false)]
    pub bias: bool,
}

impl SimpleGptConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> SimpleGptModel<B> {
        let initializer = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        };

        let mut trf_blocks = Vec::new();
        for _ in 0..self.n_layers {
            trf_blocks.push(
                TransformerBlockConfig::new(
                    self.emb_dim,
                    self.emb_dim,
                    self.context_len,
                    self.n_heads,
                    self.drop_rate,
                    self.bias,
                )
                .init(device),
            );
        }

        SimpleGptModel {
            tok_emb: EmbeddingConfig::new(self.vocab_size, self.emb_dim)
                .with_initializer(initializer.clone())
                .init(device),
            pos_emb: EmbeddingConfig::new(self.context_len, self.emb_dim)
                .with_initializer(initializer.clone())
                .init(device),
            drop_emb: burn::nn::DropoutConfig::new(self.drop_rate).init(),
            trf_blocks,
            final_norm: LayerNormConfig::new(self.emb_dim).init(device),
            out_head: LinearConfig::new(self.emb_dim, self.vocab_size)
                .with_bias(self.bias)
                .with_initializer(initializer)
                .init(device),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;
    use burn::tensor::TensorData;

    type TestBackend = NdArray<f32, i32>;

    fn test_config() -> SimpleGptConfig {
        SimpleGptConfig::new(32, 16)
            .with_context_len(8)
            .with_drop_rate(0.0)
            .with_n_layers(2)
            .with_n_heads(4)
            .with_bias(false)
    }

    fn int_tensor<const D: usize>(
        values: Vec<i32>,
        shape: [usize; D],
        device: &burn::tensor::Device<TestBackend>,
    ) -> Tensor<TestBackend, D, Int> {
        Tensor::from_data(TensorData::new(values, shape), device)
    }

    #[test]
    fn forward_outputs_vocab_logits() {
        let device = Default::default();
        let model = test_config().init::<TestBackend>(&device);
        let input = int_tensor(vec![0, 1, 2, 3, 4, 5], [2, 3], &device);

        let logits = model.forward(input);

        assert_eq!(logits.dims(), [2, 3, 32]);
    }

    #[test]
    fn future_tokens_do_not_affect_past_logits() {
        let device = Default::default();
        let model = test_config().init::<TestBackend>(&device);

        let prefix = vec![1i32, 2, 3, 4, 5];
        let mut a = prefix.clone();
        a.push(6);
        let mut b = prefix;
        b.push(9);

        let logits_a = model.forward(int_tensor(a, [1, 6], &device));
        let logits_b = model.forward(int_tensor(b, [1, 6], &device));

        let past_a = logits_a.clone().slice([0..1, 0..5]);
        let past_b = logits_b.clone().slice([0..1, 0..5]);
        assert!(
            past_a.all_close(past_b, None, None),
            "causal mask leaked future tokens into earlier positions"
        );

        let last_a = logits_a.slice([0..1, 5..6]);
        let last_b = logits_b.slice([0..1, 5..6]);
        assert!(
            !last_a.all_close(last_b, None, None),
            "last position should depend on the last input token"
        );
    }

    #[test]
    fn forward_works_with_full_context() {
        let device = Default::default();
        let model = test_config().init::<TestBackend>(&device);
        let input = int_tensor((0..8).collect(), [1, 8], &device);
        let logits = model.forward(input);
        assert_eq!(logits.dims(), [1, 8, 32]);
    }
}
