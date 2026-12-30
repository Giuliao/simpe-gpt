use std::path::Path;

use anyhow::{Context, Result};
use burn::module::Module;
use burn::prelude::*;
use burn::record::{CompactRecorder, Recorder};

use crate::model::gpt::{SimpleGptConfig, SimpleGptModel};
use crate::tokenizer::CharTokenizer;
use crate::train::TrainConfig;

pub const CONFIG_FILE: &str = "config.json";
pub const TOKENIZER_FILE: &str = "tokenizer.json";
pub const MODEL_FILE: &str = "model";

/// Everything needed to run inference from a saved artifact directory.
pub struct LoadedArtifact<B: Backend> {
    pub model: SimpleGptModel<B>,
    pub tokenizer: CharTokenizer,
    pub config: TrainConfig,
}

/// Load config, tokenizer and model weights from a training artifact directory.
pub fn load_artifact<B: Backend>(dir: &Path, device: &B::Device) -> Result<LoadedArtifact<B>> {
    let config = TrainConfig::load(dir.join(CONFIG_FILE))?;
    let tokenizer = CharTokenizer::load(dir.join(TOKENIZER_FILE))
        .with_context(|| format!("failed to load tokenizer from {}", dir.display()))?;
    let model = load_model::<B>(&config.model, dir, device)?;
    Ok(LoadedArtifact {
        model,
        tokenizer,
        config,
    })
}

/// Save model weights under `dir/model.mpk` using Burn's compact recorder.
pub fn save_model<B: Backend>(model: &SimpleGptModel<B>, dir: &Path) -> Result<()> {
    model
        .clone()
        .save_file(dir.join(MODEL_FILE), &CompactRecorder::new())
        .with_context(|| format!("failed to save model to {}", dir.display()))
}

/// Initialize a model from config and load saved weights from `dir/model.mpk`.
pub fn load_model<B: Backend>(
    config: &SimpleGptConfig,
    dir: &Path,
    device: &B::Device,
) -> Result<SimpleGptModel<B>> {
    let path = dir.join(MODEL_FILE);
    let record = CompactRecorder::new()
        .load(path.clone(), device)
        .with_context(|| format!("failed to load model weights from {}", path.display()))?;
    Ok(config.init::<B>(device).load_record(record))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray<f32, i32>;

    #[test]
    fn save_and_load_weights_roundtrip() {
        let device = Default::default();
        let config = SimpleGptConfig::new(24, 8)
            .with_context_len(8)
            .with_drop_rate(0.0)
            .with_n_layers(1)
            .with_n_heads(2)
            .with_bias(false);
        let model = config.init::<TestBackend>(&device);

        let dir =
            std::env::temp_dir().join(format!("simple_gpt_checkpoint_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        save_model(&model, &dir).unwrap();
        let loaded = load_model::<TestBackend>(&config, &dir, &device).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        let input = Tensor::<TestBackend, 2, Int>::from_data(
            TensorData::new(vec![0i32, 1, 2, 3], [1, 4]),
            &device,
        );
        let expected = model.forward(input.clone()).into_data();
        let actual = loaded.forward(input).into_data();
        // Half precision checkpointing introduces small numeric differences.
        expected.assert_approx_eq(&actual, 2);
    }
}
