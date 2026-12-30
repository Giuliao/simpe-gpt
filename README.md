# Simple GPT in Rust

A minimal, from-scratch GPT language model written in Rust with [Burn](https://github.com/tracel-ai/burn),
inspired by the book *Build a Large Language Model (From Scratch)*.

It includes everything needed for a small character-level language model:
model, tokenizer, dataset, training loop, checkpointing and autoregressive text generation (with a KV cache).
No pretrained weights or Python dependency are required.

## Features

- **GPT model** (`src/model/`)
  - Token + learned positional embeddings
  - Pre-Norm Transformer blocks with residual connections
  - Causal multi-head self-attention (Q/K/V projections, scaled dot-product, causal mask, output projection)
  - Position-wise feed-forward network: `Linear -> GELU -> Linear` with 4x expansion
  - GPT-2 style `Normal(0, 0.02)` weight initialization
  - Optional bias terms (`--bias`)
- **Tokenizer & dataset**
  - Character-level tokenizer with deterministic sorted vocabulary, JSON save/load
  - Next-token dataset with train/validation split and batching
  - Bundled `data/tiny_shakespeare.txt` corpus (~1.1 MB, Karpathy char-rnn tiny Shakespeare)
- **Training**
  - Cross-entropy loss, AdamW, weight decay, gradient-norm clipping
  - Linear warmup + cosine learning-rate decay
  - Periodic validation loss / perplexity logging
  - Artifacts: `config.json`, `tokenizer.json`, `model.mpk`
- **Generation**
  - Loads a trained artifact directory and continues a prompt
  - Greedy decoding, temperature, top-k and top-p (nucleus) sampling
  - KV cache for incremental decoding (`generate_without_cache` kept as reference)
- **Backends**
  - `wgpu` (default, GPU via Metal/Vulkan/DX12) and `ndarray` CPU backend

## Quick start

Requires a recent Rust toolchain (tested with Rust 1.96).

### 1. Train a tiny character-level GPT

```bash
cargo run --release -- train \
  --data data/tiny_shakespeare.txt \
  --out artifacts/tiny \
  --device wgpu \
  --steps 3000 \
  --batch-size 32 \
  --block-size 64 \
  --emb-dim 128 \
  --layers 4 \
  --heads 4 \
  --context-len 128 \
  --dropout 0.1 \
  --lr 3e-4 \
  --min-lr 3e-5 \
  --warmup-steps 100 \
  --eval-interval 100
```

Use `--device cpu` if no GPU is available. Smaller/faster smoke run:

```bash
cargo run --release -- train --device cpu --out artifacts/smoke \
  --steps 60 --batch-size 8 --block-size 32 --emb-dim 32 --layers 2 --heads 2 \
  --context-len 64 --warmup-steps 10 --lr 1e-3 --min-lr 1e-4 --eval-interval 20 --eval-batches 4
```

The artifact directory will contain:

```
artifacts/tiny/
├── config.json      # TrainConfig + model architecture
├── tokenizer.json   # character vocabulary
└── model.mpk        # model weights (Burn compact recorder)
```

### 2. Generate text

```bash
cargo run --release -- generate \
  --model artifacts/tiny \
  --prompt "ROMEO:" \
  --max-new-tokens 300 \
  --temperature 0.8 \
  --top-k 40 \
  --top-p 0.9 \
  --seed 42
```

Greedy decoding (`--temperature 0`) is deterministic; sampled decoding is deterministic for a fixed `--seed`.

> Note: `--top-p` defaults to `1.0` (disabled) and `--top-k` defaults to `0` (disabled) in the CLI. Pass values explicitly to enable them.

### Example output

A 3,000-step run with the quick-start config above (824,320 parameters, ~104 s on WGPU)
reached validation loss `1.85` / perplexity `6.37` on tiny Shakespeare. Sampling 160 characters
with `--temperature 0.7 --top-k 30 --top-p 0.9 --seed 2`:

```text
ROMEO:
The wark not see dead.

DUKE VINCENTIO:
That the good in this win f ho me ine des we, oureleat, loto the f t, sin mis the thandrereyoume lfounthingrellish,
Th
```

It is a tiny character-level model, so output is only partly word-like — scale up `--emb-dim`,
`--layers`, `--steps` or the corpus for better text.

## CLI reference

```bash
cargo run --release -- train --help
cargo run --release -- generate --help
```

Key `train` options:

| Option | Default | Description |
| --- | --- | --- |
| `--data` | `data/tiny_shakespeare.txt` | Training text file |
| `--out` | `artifacts/tiny` | Artifact output directory |
| `--device` | `wgpu` | `wgpu` or `cpu` |
| `--steps` | `2000` | Optimizer steps |
| `--batch-size` | `32` | Sequences per batch |
| `--block-size` | `64` | Training sequence length (`<= --context-len`) |
| `--emb-dim` | `128` | Embedding dimension |
| `--layers` | `4` | Transformer blocks |
| `--heads` | `4` | Attention heads |
| `--context-len` | `128` | Maximum model context length |
| `--dropout` | `0.1` | Dropout rate |
| `--bias` | `false` | Use bias in linear layers |
| `--lr` / `--min-lr` | `3e-4` / `3e-5` | Peak / final learning rate |
| `--warmup-steps` | `100` | Linear warmup steps |
| `--weight-decay` | `0.01` | AdamW weight decay |
| `--grad-clip` | `1.0` | Max gradient norm |
| `--val-ratio` | `0.1` | Validation split ratio |
| `--eval-interval` | `100` | Validation evaluation interval |
| `--eval-batches` | `8` | Validation batches per evaluation |
| `--seed` | `42` | Random seed |

Key `generate` options:

| Option | Default | Description |
| --- | --- | --- |
| `--model` | `artifacts/tiny` | Artifact directory from `train` |
| `--prompt` | (required) | Prompt text (must use characters seen during training) |
| `--max-new-tokens` | `200` | Number of characters to generate |
| `--temperature` | `0.8` | Sampling temperature, `0` = greedy |
| `--top-k` | `0` | Keep top-k tokens, `0` = disabled |
| `--top-p` | `1.0` | Nucleus probability, `1.0` = disabled |
| `--seed` | `42` | Sampling seed |
| `--device` | `wgpu` | `wgpu` or `cpu` |

## How it works

Model forward pass for input token ids `[batch, seq_len]`:

```
token embedding + positional embedding
  -> dropout
  -> N x TransformerBlock:
       x = x + Attention(LayerNorm(x))   # causal multi-head self-attention
       x = x + FFN(LayerNorm(x))         # Linear(4x) -> GELU -> Linear
  -> LayerNorm
  -> Linear -> logits [batch, seq_len, vocab_size]
```

Training minimizes cross-entropy between the logits at every position and the next token.
Generation samples one token at a time from the last position's logits, feeding only the new token
through the KV cache until the context window is full; when full, the cache is rebuilt from the
trailing context window.

## Project layout

```
src/
├── main.rs          # clap CLI: train / generate, cpu/wgpu dispatch
├── lib.rs
├── model/
│   ├── gpt.rs       # SimpleGptModel/Config, embeddings, KvCache, forward_with_cache
│   ├── transformer.rs
│   ├── mha.rs       # causal multi-head attention + LayerKvCache
│   └── feedforward.rs
├── tokenizer.rs     # CharTokenizer
├── data.rs          # LanguageModelDataset, train/val split, collate
├── train.rs         # TrainConfig, training loop, LR schedule, evaluate
├── checkpoint.rs    # save/load weights and full artifacts
└── generate.rs      # sampling, cached autoregressive generation
data/
└── tiny_shakespeare.txt
```

## Tests

```bash
cargo test
```

Covers model shapes, causal masking, FFN expansion, tokenizer roundtrips, dataset shifting/batching,
LR schedule, checkpoint roundtrip, training smoke test, sampling, cached-vs-full forward equivalence,
and cached-vs-uncached generation equivalence.

## Limitations / ideas

- Character-level tokenizer only (no BPE)
- No weight tying between token embeddings and the output head
- Learned absolute positional embeddings (no RoPE)
- Single-device training, no mixed precision or distributed training
- Checkpoints are saved with Burn's half-precision compact recorder
