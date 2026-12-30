use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result};
use burn::backend::{Autodiff, NdArray, Wgpu};
use clap::{Args, Parser, Subcommand, ValueEnum};
use simple_gpt_rs::model::gpt::SimpleGptConfig;
use simple_gpt_rs::tokenizer::CharTokenizer;
use simple_gpt_rs::train::{train, TrainConfig};

#[derive(Parser, Debug)]
#[command(
    name = "simple-gpt-rs",
    about = "A minimal GPT trained from scratch with Burn"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Train a character-level GPT on a text file.
    Train(TrainArgs),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum DeviceArg {
    Cpu,
    Wgpu,
}

#[derive(Args, Debug)]
struct TrainArgs {
    /// Path to the training text file.
    #[arg(long, default_value = "data/tiny_shakespeare.txt")]
    data: PathBuf,
    /// Directory where config, tokenizer and model weights are written.
    #[arg(long, default_value = "artifacts/tiny")]
    out: PathBuf,
    /// Compute backend.
    #[arg(long, value_enum, default_value_t = DeviceArg::Wgpu)]
    device: DeviceArg,
    /// Optimizer steps.
    #[arg(long, default_value_t = 2000)]
    steps: usize,
    /// Sequences per batch.
    #[arg(long, default_value_t = 32)]
    batch_size: usize,
    /// Sequence length of each training sample.
    #[arg(long, default_value_t = 64)]
    block_size: usize,
    /// Embedding dimension.
    #[arg(long, default_value_t = 128)]
    emb_dim: usize,
    /// Number of transformer blocks.
    #[arg(long, default_value_t = 4)]
    layers: usize,
    /// Number of attention heads.
    #[arg(long, default_value_t = 4)]
    heads: usize,
    /// Maximum context length of the model.
    #[arg(long, default_value_t = 128)]
    context_len: usize,
    /// Dropout rate.
    #[arg(long, default_value_t = 0.1)]
    dropout: f64,
    /// Whether linear layers use bias terms.
    #[arg(long, default_value_t = false)]
    bias: bool,
    /// Peak learning rate.
    #[arg(long, default_value_t = 3e-4)]
    lr: f64,
    /// Final learning rate after cosine decay.
    #[arg(long, default_value_t = 3e-5)]
    min_lr: f64,
    /// Linear warmup steps.
    #[arg(long, default_value_t = 100)]
    warmup_steps: usize,
    /// AdamW weight decay.
    #[arg(long, default_value_t = 0.01)]
    weight_decay: f32,
    /// Max gradient norm for clipping.
    #[arg(long, default_value_t = 1.0)]
    grad_clip: f32,
    /// Fraction of tokens held out for validation.
    #[arg(long, default_value_t = 0.1)]
    val_ratio: f64,
    /// Evaluate validation loss every N steps.
    #[arg(long, default_value_t = 100)]
    eval_interval: usize,
    /// Number of validation batches per evaluation.
    #[arg(long, default_value_t = 8)]
    eval_batches: usize,
    /// Random seed.
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Train(args) => run_train(args),
    }
}

fn run_train(args: TrainArgs) -> Result<()> {
    let text = fs::read_to_string(&args.data)
        .with_context(|| format!("failed to read training data {}", args.data.display()))?;
    let tokenizer = CharTokenizer::from_text(&text);

    let model = SimpleGptConfig::new(tokenizer.vocab_size(), args.emb_dim)
        .with_context_len(args.context_len)
        .with_drop_rate(args.dropout)
        .with_n_layers(args.layers)
        .with_n_heads(args.heads)
        .with_bias(args.bias);

    let config = TrainConfig {
        model,
        batch_size: args.batch_size,
        block_size: args.block_size,
        max_steps: args.steps,
        eval_interval: args.eval_interval,
        eval_batches: args.eval_batches,
        learning_rate: args.lr,
        min_learning_rate: args.min_lr,
        warmup_steps: args.warmup_steps,
        weight_decay: args.weight_decay,
        grad_clip_norm: args.grad_clip,
        val_ratio: args.val_ratio,
        seed: args.seed,
    };

    match args.device {
        DeviceArg::Cpu => {
            type Backend = Autodiff<NdArray<f32, i32>>;
            let device = Default::default();
            train::<Backend>(&config, &text, &args.out, &device)?;
        }
        DeviceArg::Wgpu => {
            type Backend = Autodiff<Wgpu<f32, i32>>;
            let device = burn::backend::wgpu::WgpuDevice::default();
            train::<Backend>(&config, &text, &args.out, &device)?;
        }
    }
    Ok(())
}
