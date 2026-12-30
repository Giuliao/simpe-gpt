use std::cmp::Ordering;

use anyhow::{bail, Result};
use burn::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::model::gpt::SimpleGptModel;
use crate::tokenizer::CharTokenizer;

/// Decoding parameters for autoregressive sampling.
#[derive(Debug, Clone)]
pub struct SamplingConfig {
    /// Sampling temperature. `0.0` means greedy decoding.
    pub temperature: f64,
    /// Keep only the `top_k` most likely tokens. `0` disables top-k filtering.
    pub top_k: usize,
    /// Nucleus sampling threshold in `(0, 1]`. `1.0` disables top-p filtering.
    pub top_p: f64,
    /// Seed for the sampling RNG.
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 0,
            top_p: 0.9,
            seed: 42,
        }
    }
}

impl SamplingConfig {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
        }
    }
}

/// Sample one token id from raw logits.
pub fn sample_token<R: Rng>(logits: &[f32], config: &SamplingConfig, rng: &mut R) -> usize {
    assert!(!logits.is_empty(), "logits must not be empty");
    if config.temperature <= 0.0 {
        return argmax(logits);
    }

    let inv_temperature = 1.0 / config.temperature;
    let mut scored: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(id, &logit)| (id, logit as f64 * inv_temperature))
        .collect();

    if config.top_k > 0 && config.top_k < scored.len() {
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        scored.truncate(config.top_k);
    }

    let max_score = scored
        .iter()
        .map(|(_, score)| *score)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut probs: Vec<(usize, f64)> = scored
        .into_iter()
        .map(|(id, score)| (id, (score - max_score).exp()))
        .collect();
    normalize(&mut probs);

    if config.top_p > 0.0 && config.top_p < 1.0 {
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        let mut cumulative = 0.0;
        let mut keep = 0;
        for (_, prob) in &probs {
            cumulative += *prob;
            keep += 1;
            if cumulative >= config.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        normalize(&mut probs);
    }

    let mut threshold = rng.gen::<f64>();
    let mut last = probs[0].0;
    for (id, prob) in probs {
        last = id;
        if threshold < prob {
            return id;
        }
        threshold -= prob;
    }
    last
}

fn normalize(probs: &mut [(usize, f64)]) {
    let sum: f64 = probs.iter().map(|(_, prob)| *prob).sum();
    if sum > 0.0 && sum.is_finite() {
        for (_, prob) in probs.iter_mut() {
            *prob /= sum;
        }
    } else {
        let uniform = 1.0 / probs.len() as f64;
        for (_, prob) in probs.iter_mut() {
            *prob = uniform;
        }
    }
}

fn argmax(logits: &[f32]) -> usize {
    let mut best = 0;
    for (id, &logit) in logits.iter().enumerate().skip(1) {
        if logit > logits[best] {
            best = id;
        }
    }
    best
}

/// Autoregressively generate text starting from `prompt`.
///
/// The returned string contains the prompt followed by up to `max_new_tokens`
/// generated characters.
pub fn generate<B: Backend>(
    model: &SimpleGptModel<B>,
    tokenizer: &CharTokenizer,
    prompt: &str,
    max_new_tokens: usize,
    sampling: &SamplingConfig,
    device: &B::Device,
) -> Result<String> {
    let mut tokens = tokenizer
        .encode(prompt)
        .map_err(|err| anyhow::anyhow!("failed to encode prompt: {err}"))?;
    if tokens.is_empty() && max_new_tokens > 0 {
        bail!("prompt must contain at least one character");
    }

    let mut rng = StdRng::seed_from_u64(sampling.seed);
    let context_len = model.max_context();

    for _ in 0..max_new_tokens {
        let start = tokens.len().saturating_sub(context_len);
        let window = &tokens[start..];
        let seq_len = window.len();
        let ids: Vec<B::IntElem> = window
            .iter()
            .map(|&id| (id as i64).elem::<B::IntElem>())
            .collect();
        let input = Tensor::<B, 2, Int>::from_data(TensorData::new(ids, [1, seq_len]), device);

        let logits = model.forward(input);
        let [_, _, vocab_size] = logits.dims();
        let last_logits = logits
            .slice([0..1, seq_len - 1..seq_len])
            .reshape([vocab_size])
            .into_data()
            .convert::<f32>();
        let logits_vec = last_logits
            .to_vec::<f32>()
            .map_err(|err| anyhow::anyhow!("failed to read logits: {err:?}"))?;

        let next = sample_token(&logits_vec, sampling, &mut rng);
        tokens.push(next);
    }

    tokenizer
        .decode(&tokens)
        .map_err(|err| anyhow::anyhow!("failed to decode generated tokens: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = NdArray<f32, i32>;

    #[test]
    fn greedy_picks_largest_logit() {
        let cfg = SamplingConfig::greedy();
        let mut rng = StdRng::seed_from_u64(0);
        assert_eq!(sample_token(&[0.1, 2.0, -1.0, 1.5], &cfg, &mut rng), 1);
    }

    #[test]
    fn top_k_one_matches_greedy() {
        let cfg = SamplingConfig {
            temperature: 1.5,
            top_k: 1,
            top_p: 1.0,
            seed: 7,
        };
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..20 {
            assert_eq!(sample_token(&[0.2, 0.1, 3.0, 0.5], &cfg, &mut rng), 2);
        }
    }

    #[test]
    fn top_p_tiny_keeps_most_likely_token() {
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.01,
            seed: 3,
        };
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..20 {
            assert_eq!(sample_token(&[0.0, 0.1, 5.0, 0.2], &cfg, &mut rng), 2);
        }
    }

    #[test]
    fn sampled_ids_stay_in_vocab_and_are_deterministic() {
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: 3,
            top_p: 0.95,
            seed: 123,
        };
        let logits = [0.1f32, 0.2, 0.3, 0.4, 0.5];
        let mut rng_a = StdRng::seed_from_u64(cfg.seed);
        let mut rng_b = StdRng::seed_from_u64(cfg.seed);
        let a: Vec<usize> = (0..50)
            .map(|_| sample_token(&logits, &cfg, &mut rng_a))
            .collect();
        let b: Vec<usize> = (0..50)
            .map(|_| sample_token(&logits, &cfg, &mut rng_b))
            .collect();
        assert_eq!(a, b);
        assert!(a.iter().all(|&id| id < logits.len()));
        // top_k=3 means only the three highest-logit tokens (2, 3, 4) can appear.
        assert!(a.iter().all(|&id| id >= 2));
    }

    #[test]
    fn generate_from_trained_artifact() {
        use crate::checkpoint::load_artifact;
        use crate::model::gpt::SimpleGptConfig;
        use crate::train::{train, TrainConfig};

        type TrainBackend = Autodiff<NdArray<f32, i32>>;

        let device = Default::default();
        let text = "the quick brown fox jumps over the lazy dog. ".repeat(16);
        let vocab_size = CharTokenizer::from_text(&text).vocab_size();
        let config = TrainConfig {
            model: SimpleGptConfig::new(vocab_size, 16)
                .with_context_len(8)
                .with_drop_rate(0.0)
                .with_n_layers(1)
                .with_n_heads(2)
                .with_bias(false),
            batch_size: 2,
            block_size: 4,
            max_steps: 4,
            eval_interval: 2,
            eval_batches: 1,
            learning_rate: 1e-2,
            min_learning_rate: 1e-3,
            warmup_steps: 2,
            weight_decay: 0.0,
            grad_clip_norm: 1.0,
            val_ratio: 0.2,
            seed: 42,
        };
        let dir =
            std::env::temp_dir().join(format!("simple_gpt_generate_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        train::<TrainBackend>(&config, &text, &dir, &device).unwrap();

        let artifact = load_artifact::<TestBackend>(&dir, &device).unwrap();
        assert_eq!(
            artifact.tokenizer.vocab_size(),
            artifact.config.model.vocab_size
        );
        assert_eq!(artifact.model.max_context(), 8);

        let greedy = generate(
            &artifact.model,
            &artifact.tokenizer,
            "the ",
            12,
            &SamplingConfig::greedy(),
            &device,
        )
        .unwrap();
        assert!(greedy.starts_with("the "));
        assert_eq!(greedy.chars().count(), 4 + 12);

        let sampled_cfg = SamplingConfig {
            temperature: 0.8,
            top_k: 5,
            top_p: 0.9,
            seed: 99,
        };
        let a = generate(
            &artifact.model,
            &artifact.tokenizer,
            "the ",
            6,
            &sampled_cfg,
            &device,
        )
        .unwrap();
        let b = generate(
            &artifact.model,
            &artifact.tokenizer,
            "the ",
            6,
            &sampled_cfg,
            &device,
        )
        .unwrap();
        assert_eq!(a, b);

        std::fs::remove_dir_all(&dir).ok();
    }
}
