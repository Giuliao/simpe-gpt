use burn::{
    nn::{Dropout, DropoutConfig, Initializer, Linear, LinearConfig},
    prelude::*,
    tensor::{activation::softmax, Tensor},
};

/// Cached keys and values for one attention layer.
///
/// Shapes are `[batch, num_heads, cached_len, head_dim]`.
#[derive(Debug, Clone)]
pub struct LayerKvCache<B: Backend> {
    pub key: Tensor<B, 4>,
    pub value: Tensor<B, 4>,
}

#[derive(Module, Debug)]
pub struct MultiHeadAttention<B: Backend> {
    w_query: Linear<B>,
    w_key: Linear<B>,
    w_value: Linear<B>,
    out_proj: Linear<B>,
    dropout: Dropout,
    mask: Tensor<B, 2, Bool>,
    num_heads: usize,
    head_dim: usize,
}

impl<B: Backend> MultiHeadAttention<B> {
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [b, num_tokens, _] = x.shape().dims();

        let keys =
            self.w_key
                .forward(x.clone())
                .reshape([b, num_tokens, self.num_heads, self.head_dim]);
        let queries =
            self.w_query
                .forward(x.clone())
                .reshape([b, num_tokens, self.num_heads, self.head_dim]);
        let values =
            self.w_value
                .forward(x)
                .reshape([b, num_tokens, self.num_heads, self.head_dim]);

        let keys = keys.swap_dims(1, 2);
        let queries = queries.swap_dims(1, 2);
        let values = values.swap_dims(1, 2);

        let mut attn_scores = queries.matmul(keys.swap_dims(2, 3));
        attn_scores = attn_scores.mask_fill(
            self.mask
                .clone()
                .slice([0..num_tokens, 0..num_tokens])
                .unsqueeze()
                .repeat(&[b, 0]),
            f64::NEG_INFINITY,
        );

        let mut attn_weights = softmax(attn_scores.div_scalar((self.head_dim as f64).sqrt()), 3);
        attn_weights = self.dropout.forward(attn_weights);
        let context_vec = attn_weights.matmul(values).swap_dims(1, 2).reshape([
            b,
            num_tokens,
            self.num_heads * self.head_dim,
        ]);

        self.out_proj.forward(context_vec)
    }

    /// Forward pass for incremental decoding using a per-layer K/V cache.
    ///
    /// `x` contains only the new tokens `[batch, num_new, d_model]` and
    /// `position_offset` is the number of tokens already cached. The cache is
    /// updated in place with the newly computed keys and values.
    pub fn forward_with_cache(
        &self,
        x: Tensor<B, 3>,
        cache: &mut Option<LayerKvCache<B>>,
        position_offset: usize,
    ) -> Tensor<B, 3> {
        let [b, num_new, _] = x.shape().dims();

        let queries = self
            .w_query
            .forward(x.clone())
            .reshape([b, num_new, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let keys = self
            .w_key
            .forward(x.clone())
            .reshape([b, num_new, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let values = self
            .w_value
            .forward(x)
            .reshape([b, num_new, self.num_heads, self.head_dim])
            .swap_dims(1, 2);

        let (keys, values) = match cache.take() {
            Some(prev) => (
                Tensor::cat(vec![prev.key, keys], 2),
                Tensor::cat(vec![prev.value, values], 2),
            ),
            None => (keys, values),
        };
        let total_len = keys.dims()[2];
        assert!(
            position_offset + num_new <= self.mask.dims()[0],
            "cached sequence length {} exceeds context length {}",
            position_offset + num_new,
            self.mask.dims()[0]
        );
        *cache = Some(LayerKvCache {
            key: keys.clone(),
            value: values.clone(),
        });

        let mut attn_scores = queries.matmul(keys.swap_dims(2, 3));
        // Queries sit at absolute positions `position_offset..position_offset + num_new`
        // and attend to all cached keys `0..total_len`.
        attn_scores = attn_scores.mask_fill(
            self.mask
                .clone()
                .slice([position_offset..position_offset + num_new, 0..total_len])
                .unsqueeze::<4>()
                .repeat(&[b, 0, 0, 0]),
            f64::NEG_INFINITY,
        );

        let mut attn_weights = softmax(attn_scores.div_scalar((self.head_dim as f64).sqrt()), 3);
        attn_weights = self.dropout.forward(attn_weights);
        let context_vec = attn_weights.matmul(values).swap_dims(1, 2).reshape([
            b,
            num_new,
            self.num_heads * self.head_dim,
        ]);

        self.out_proj.forward(context_vec)
    }
}

#[derive(Config, Debug)]
pub struct MultiHeadAttentionConfig {
    d_in: usize,
    d_out: usize,
    context_length: usize,
    dropout: f64,
    num_heads: usize,
    qkv_bias: bool,
}

impl MultiHeadAttentionConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> MultiHeadAttention<B> {
        assert!(
            self.d_out % self.num_heads == 0,
            "d_out must be divisible by num_heads"
        );
        let initializer = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        };

        MultiHeadAttention {
            num_heads: self.num_heads,
            head_dim: self.d_out / self.num_heads,
            w_query: LinearConfig::new(self.d_in, self.d_out)
                .with_bias(self.qkv_bias)
                .with_initializer(initializer.clone())
                .init(device),
            w_key: LinearConfig::new(self.d_in, self.d_out)
                .with_bias(self.qkv_bias)
                .with_initializer(initializer.clone())
                .init(device),
            w_value: LinearConfig::new(self.d_in, self.d_out)
                .with_bias(self.qkv_bias)
                .with_initializer(initializer.clone())
                .init(device),
            out_proj: LinearConfig::new(self.d_out, self.d_out)
                .with_bias(self.qkv_bias)
                .with_initializer(initializer)
                .init(device),
            dropout: DropoutConfig::new(self.dropout).init(),
            mask: Tensor::<B, 2>::ones(
                Shape::new([self.context_length, self.context_length]),
                device,
            )
            .triu(1)
            .bool(),
        }
    }
}
