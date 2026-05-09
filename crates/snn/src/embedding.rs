use rand::{rngs::StdRng, Rng, SeedableRng};

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Embedding {
    pub values: Vec<f32>,
    #[serde(default)]
    pub normalizer_version: u16,
}

impl Embedding {
    pub fn new(values: Vec<f32>) -> Self {
        Self {
            values,
            normalizer_version: 0,
        }
    }

    pub fn with_version(values: Vec<f32>, normalizer_version: u16) -> Self {
        Self {
            values,
            normalizer_version,
        }
    }

    pub fn dim(&self) -> usize {
        self.values.len()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LearnedProjection {
    pub input_dim: usize,
    pub output_dim: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LearnedProjection {
    pub fn new(input_dim: usize, output_dim: usize, seed: u64) -> Self {
        if input_dim == 0 || output_dim == 0 {
            return Self {
                input_dim,
                output_dim,
                weights: Vec::new(),
                bias: vec![0.0; output_dim],
            };
        }

        let mut rng = StdRng::seed_from_u64(seed);
        let scale = (6.0 / ((input_dim + output_dim) as f32).max(1.0)).sqrt();
        let mut weights = Vec::with_capacity(output_dim * input_dim);
        for _ in 0..(output_dim * input_dim) {
            weights.push(rng.gen_range(-scale..=scale));
        }
        let bias = vec![0.0; output_dim];

        Self {
            input_dim,
            output_dim,
            weights,
            bias,
        }
    }

    pub fn project(&self, input: &[f32]) -> Vec<f32> {
        if input.len() != self.input_dim || self.output_dim == 0 {
            return vec![0.0; self.output_dim];
        }

        let mut output = self.bias.clone();
        for i in 0..self.output_dim {
            let mut sum = 0.0;
            for j in 0..self.input_dim {
                sum += input[j] * self.weights[i * self.input_dim + j];
            }
            output[i] += sum;
        }
        output
    }

    pub fn optimize(&mut self, input: &[f32], output: &[f32], learning_rate: f32, success: bool) {
        if input.len() != self.input_dim || output.len() != self.output_dim {
            return;
        }

        let lr_signal = if success { learning_rate } else { -learning_rate };
        let lr_decay = learning_rate; // Always positive to maintain weight stability

        for i in 0..self.output_dim {
            let y = output[i];
            let y_sq = y * y;
            for j in 0..self.input_dim {
                let x = input[j];
                let idx = i * self.input_dim + j;
                let w = self.weights[idx];

                // Oja's rule: Hebbian/Anti-Hebbian signal with stable decay
                let delta_w = lr_signal * y * x - lr_decay * y_sq * w;
                self.weights[idx] += delta_w;
            }

            // Simple bias update to keep output centered
            self.bias[i] -= lr_decay * y * 0.1;
        }
    }

    /// Performs a backpropagation step using the delta rule.
    /// `error` should be `target - output`.
    /// Returns the backpropagated error for the preceding layer.
    pub fn learn(&mut self, input: &[f32], error: &[f32], lr: f32) -> Vec<f32> {
        if input.len() != self.input_dim || error.len() != self.output_dim {
            return vec![0.0; self.input_dim];
        }

        let mut input_error = vec![0.0; self.input_dim];

        for i in 0..self.output_dim {
            let err_i = error[i];

            // Bias update
            self.bias[i] += lr * err_i;

            for j in 0..self.input_dim {
                let weight_idx = i * self.input_dim + j;

                // Backpropagate error to input
                input_error[j] += err_i * self.weights[weight_idx];

                // Weight update
                self.weights[weight_idx] += lr * err_i * input[j];
            }
        }

        input_error
    }
}
