use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use burn::grad_clipping::GradientClippingConfig;
use burn::module::AutodiffModule;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::checkpoint::{save_model, CONFIG_FILE, TOKENIZER_FILE};
use crate::data::{train_val_split, LanguageModelDataset};
use crate::model::gpt::{SimpleGptConfig, SimpleGptModel};
use crate::tokenizer::CharTokenizer;

/// Full configuration for a training run.
///
/// Saved next to the model weights as `config.json` so that generation can
/// reconstruct the exact model architecture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub model: SimpleGptConfig,
    pub batch_size: usize,
    pub block_size: usize,
    pub max_steps: usize,
    pub eval_interval: usize,
    pub eval_batches: usize,
    pub learning_rate: f64,
    pub min_learning_rate: f64,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub val_ratio: f64,
    pub seed: u64,
}

impl TrainConfig {
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path.as_ref(), json)
            .with_context(|| format!("failed to write {}", path.as_ref().display()))
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = fs::read_to_string(path.as_ref())
            .with_context(|| format!("failed to read {}", path.as_ref().display()))?;
        Ok(serde_json::from_str(&content)?)
    }
}

#[derive(Debug, Clone)]
pub struct TrainSummary {
    pub final_val_loss: f32,
    pub final_val_perplexity: f64,
    pub elapsed_secs: f64,
    pub tokens_per_sec: f64,
}

/// Learning rate at a given step: linear warmup followed by cosine decay.
pub fn learning_rate_at(
    step: usize,
    max_steps: usize,
    warmup_steps: usize,
    max_lr: f64,
    min_lr: f64,
) -> f64 {
    if warmup_steps > 0 && step < warmup_steps {
        return max_lr * (step + 1) as f64 / warmup_steps as f64;
    }
    let decay_steps = max_steps.saturating_sub(warmup_steps).max(1);
    let progress = (step.saturating_sub(warmup_steps) as f64 / decay_steps as f64).clamp(0.0, 1.0);
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
}

fn random_batch<B: Backend>(
    dataset: &LanguageModelDataset,
    batch_size: usize,
    rng: &mut StdRng,
    device: &B::Device,
) -> (Tensor<B, 2, Int>, Tensor<B, 2, Int>) {
    let indices: Vec<usize> = (0..batch_size)
        .map(|_| rng.gen_range(0..dataset.len()))
        .collect();
    dataset.batch::<B>(&indices, device)
}

fn forward_loss<B: Backend>(
    model: &SimpleGptModel<B>,
    criterion: &burn::nn::loss::CrossEntropyLoss<B>,
    inputs: Tensor<B, 2, Int>,
    targets: Tensor<B, 2, Int>,
) -> Tensor<B, 1> {
    let logits = model.forward(inputs);
    let [batch_size, seq_len, vocab_size] = logits.dims();
    let logits = logits.reshape([batch_size * seq_len, vocab_size]);
    let targets = targets.reshape([batch_size * seq_len]);
    criterion.forward(logits, targets)
}

/// Evaluate mean cross-entropy loss over a fixed set of random validation batches.
pub fn evaluate<B: Backend>(
    model: &SimpleGptModel<B>,
    dataset: &LanguageModelDataset,
    batch_size: usize,
    num_batches: usize,
    seed: u64,
    device: &B::Device,
) -> f32 {
    let criterion = CrossEntropyLossConfig::new().init::<B>(device);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut total = 0.0f64;
    let batches = num_batches.max(1);

    for _ in 0..batches {
        let (inputs, targets) = random_batch::<B>(dataset, batch_size, &mut rng, device);
        let loss = forward_loss(model, &criterion, inputs, targets);
        total += loss.into_scalar().elem::<f32>() as f64;
    }
    (total / batches as f64) as f32
}

/// Train a GPT model from raw text and write a checkpoint to `artifact_dir`.
///
/// The artifact directory will contain:
/// - `config.json`: [`TrainConfig`] including the model config
/// - `tokenizer.json`: the character vocabulary
/// - `model.mpk`: model weights
pub fn train<B: AutodiffBackend>(
    config: &TrainConfig,
    text: &str,
    artifact_dir: &Path,
    device: &B::Device,
) -> Result<TrainSummary> {
    if config.batch_size == 0 {
        bail!("batch_size must be positive");
    }
    if config.max_steps == 0 {
        bail!("max_steps must be positive");
    }
    if config.block_size > config.model.context_len {
        bail!(
            "block_size ({}) must not exceed model context_len ({})",
            config.block_size,
            config.model.context_len
        );
    }
    if config.model.vocab_size == 0 {
        bail!("vocabulary is empty");
    }

    let tokenizer = CharTokenizer::from_text(text);
    let tokens = tokenizer
        .encode(text)
        .map_err(|err| anyhow::anyhow!("failed to tokenize corpus: {err}"))?;
    let (train_tokens, val_tokens) = train_val_split(tokens, config.val_ratio);
    let train_dataset = LanguageModelDataset::new(train_tokens, config.block_size);
    let val_dataset = LanguageModelDataset::new(val_tokens, config.block_size);

    fs::create_dir_all(artifact_dir)
        .with_context(|| format!("failed to create {}", artifact_dir.display()))?;
    config.save(artifact_dir.join(CONFIG_FILE))?;
    tokenizer.save(artifact_dir.join(TOKENIZER_FILE))?;

    B::seed(config.seed);
    let mut rng = StdRng::seed_from_u64(config.seed);

    let mut model = config.model.init::<B>(device);
    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(config.weight_decay)
        .with_grad_clipping(Some(GradientClippingConfig::Norm(config.grad_clip_norm)))
        .init::<B, SimpleGptModel<B>>();
    let criterion = CrossEntropyLossConfig::new().init::<B>(device);

    let started = Instant::now();

    println!(
        "training on {} train tokens / {} val tokens, vocab={}, params={}",
        train_dataset.tokens().len(),
        val_dataset.tokens().len(),
        tokenizer.vocab_size(),
        model.num_params()
    );

    for step in 1..=config.max_steps {
        let lr = learning_rate_at(
            step - 1,
            config.max_steps,
            config.warmup_steps,
            config.learning_rate,
            config.min_learning_rate,
        );

        let (inputs, targets) =
            random_batch::<B>(&train_dataset, config.batch_size, &mut rng, device);
        let loss = forward_loss(&model, &criterion, inputs, targets);
        let loss_value: f32 = loss.clone().into_scalar().elem::<f32>();

        let grads = loss.backward();
        let grads = GradientsParams::from_grads(grads, &model);
        model = optimizer.step(lr, model, grads);

        let is_eval_step =
            step == 1 || step == config.max_steps || step % config.eval_interval.max(1) == 0;
        if is_eval_step {
            let valid_model = model.valid();
            let val_loss = evaluate::<B::InnerBackend>(
                &valid_model,
                &val_dataset,
                config.batch_size,
                config.eval_batches,
                config.seed.wrapping_add(1),
                device,
            );
            let elapsed = started.elapsed().as_secs_f64();
            let tokens_per_sec =
                (step * config.batch_size * config.block_size) as f64 / elapsed.max(1e-9);
            println!(
                "step {step:>6}/{:<6} | train loss {loss_value:.4} | val loss {val_loss:.4} | ppl {:.2} | lr {lr:.2e} | {tokens_per_sec:.0} tok/s",
                config.max_steps,
                val_loss.exp()
            );
        }
    }

    // Final validation pass (same fixed batches as during training) and checkpointing.
    let valid_model = model.valid();
    let final_val_loss = evaluate::<B::InnerBackend>(
        &valid_model,
        &val_dataset,
        config.batch_size,
        config.eval_batches,
        config.seed.wrapping_add(1),
        device,
    );
    save_model(&valid_model, artifact_dir)?;

    let elapsed_secs = started.elapsed().as_secs_f64();
    let tokens_per_sec =
        (config.max_steps * config.batch_size * config.block_size) as f64 / elapsed_secs.max(1e-9);

    println!("saved checkpoint to {}", artifact_dir.display());
    println!(
        "done: val loss {:.4} | ppl {:.2} | {:.1} tok/s | {:.1}s",
        final_val_loss,
        final_val_loss.exp(),
        tokens_per_sec,
        elapsed_secs
    );

    Ok(TrainSummary {
        final_val_loss,
        final_val_perplexity: final_val_loss.exp() as f64,
        elapsed_secs,
        tokens_per_sec,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::MODEL_FILE;
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = Autodiff<NdArray<f32, i32>>;

    fn tiny_config() -> TrainConfig {
        TrainConfig {
            model: SimpleGptConfig::new(8, 16)
                .with_context_len(8)
                .with_drop_rate(0.0)
                .with_n_layers(1)
                .with_n_heads(2)
                .with_bias(false),
            batch_size: 2,
            block_size: 4,
            max_steps: 6,
            eval_interval: 2,
            eval_batches: 2,
            learning_rate: 1e-2,
            min_learning_rate: 1e-3,
            warmup_steps: 2,
            weight_decay: 0.01,
            grad_clip_norm: 1.0,
            val_ratio: 0.2,
            seed: 42,
        }
    }

    #[test]
    fn lr_schedule_warms_up_then_decays() {
        let lrs: Vec<f64> = (0..10)
            .map(|step| learning_rate_at(step, 10, 2, 1.0, 0.1))
            .collect();
        assert!((lrs[0] - 0.5).abs() < 1e-12);
        assert!((lrs[1] - 1.0).abs() < 1e-12);
        for pair in lrs[1..].windows(2) {
            assert!(
                pair[1] <= pair[0] + 1e-12,
                "lr should not increase after warmup: {lrs:?}"
            );
        }
        assert!(lrs[9] >= 0.1 - 1e-12);
    }

    #[test]
    fn training_runs_and_saves_artifacts() {
        let device = Default::default();
        let config = tiny_config();
        let text = "abcdefgh".repeat(16);
        let dir =
            std::env::temp_dir().join(format!("simple_gpt_train_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let summary = train::<TestBackend>(&config, &text, &dir, &device).unwrap();

        assert!(dir.join(CONFIG_FILE).exists());
        assert!(dir.join(TOKENIZER_FILE).exists());
        assert!(dir.join(format!("{MODEL_FILE}.mpk")).exists());
        assert!(summary.final_val_loss.is_finite());
        assert!(summary.final_val_perplexity.is_finite());

        let loaded = TrainConfig::load(dir.join(CONFIG_FILE)).unwrap();
        assert_eq!(loaded.model.vocab_size, 8);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rejects_block_size_larger_than_context() {
        let device = Default::default();
        let mut config = tiny_config();
        config.block_size = 32;
        let dir = std::env::temp_dir().join("simple_gpt_train_invalid");
        let err = train::<TestBackend>(&config, "abcdefgh", &dir, &device).unwrap_err();
        assert!(err.to_string().contains("block_size"));
    }
}
