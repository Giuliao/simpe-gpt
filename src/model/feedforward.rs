use burn::{
    module::Module,
    nn::{Gelu, Initializer, Linear, LinearConfig},
    prelude::*,
};

#[derive(Module, Debug)]
pub struct FeedForward<B: Backend> {
    input_layer: Linear<B>,
    output_layer: Linear<B>,
    activation: Gelu,
}

impl<B: Backend> FeedForward<B> {
    pub fn forward(&self, input: Tensor<B, 3>) -> Tensor<B, 3> {
        let x = self.input_layer.forward(input);
        let x = self.activation.forward(x);
        self.output_layer.forward(x)
    }
}

#[derive(Config, Debug)]
pub struct FeedForwardConfig {
    pub d_model: usize,
    #[config(default = 4)]
    pub expansion: usize,
}

impl FeedForwardConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> FeedForward<B> {
        let d_ff = self.d_model * self.expansion;
        let initializer = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        };

        FeedForward {
            input_layer: LinearConfig::new(self.d_model, d_ff)
                .with_initializer(initializer.clone())
                .init(device),
            output_layer: LinearConfig::new(d_ff, self.d_model)
                .with_initializer(initializer)
                .init(device),
            activation: Gelu::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray<f32, i32>;

    #[test]
    fn forward_preserves_shape() {
        let device = Default::default();
        let ff = FeedForwardConfig::new(16).init::<TestBackend>(&device);
        let input = Tensor::<TestBackend, 3>::random(
            [2, 5, 16],
            burn::tensor::Distribution::Default,
            &device,
        );
        let output = ff.forward(input);
        assert_eq!(output.dims(), [2, 5, 16]);
    }

    #[test]
    fn hidden_layer_expands_by_four() {
        let device = Default::default();
        let ff = FeedForwardConfig::new(16).init::<TestBackend>(&device);
        assert_eq!(ff.input_layer.weight.dims(), [16, 64]);
        assert_eq!(ff.output_layer.weight.dims(), [64, 16]);
    }
}
