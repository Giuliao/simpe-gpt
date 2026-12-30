use burn::backend::Wgpu;
use simple_gpt_rs::model::gpt::SimpleGptConfig;

fn main() {
    type MyBackend = Wgpu<f32, i32>;

    let device = burn::backend::wgpu::WgpuDevice::default();

    let my_model = SimpleGptConfig::new(50257, 768).init::<MyBackend>(&device);
    println!("{:?}", my_model);
}
