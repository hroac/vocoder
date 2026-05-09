use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum NormalizationMode {
    RunningStats,
    FixedBounds { mins: Vec<f32>, maxs: Vec<f32> },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Normalizer {
    pub dim: usize,
    pub mode: NormalizationMode,
    pub clamp_min: f32,
    pub clamp_max: f32,
    pub l2_normalize: bool,
    pub version_tag: u16,
    pub epsilon: f32,
    pub count: usize,
    pub mean: Vec<f32>,
    pub m2: Vec<f32>,
}

impl Normalizer {
    pub fn running(
        dim: usize,
        clamp_min: f32,
        clamp_max: f32,
        l2_normalize: bool,
        version_tag: u16,
    ) -> Self {
        Self {
            dim,
            mode: NormalizationMode::RunningStats,
            clamp_min,
            clamp_max,
            l2_normalize,
            version_tag,
            epsilon: 1e-6,
            count: 0,
            mean: vec![0.0; dim],
            m2: vec![0.0; dim],
        }
    }

    pub fn fixed(
        mins: Vec<f32>,
        maxs: Vec<f32>,
        clamp_min: f32,
        clamp_max: f32,
        l2_normalize: bool,
        version_tag: u16,
    ) -> Self {
        let dim = mins.len().min(maxs.len());
        Self {
            dim,
            mode: NormalizationMode::FixedBounds {
                mins: mins.into_iter().take(dim).collect(),
                maxs: maxs.into_iter().take(dim).collect(),
            },
            clamp_min,
            clamp_max,
            l2_normalize,
            version_tag,
            epsilon: 1e-6,
            count: 0,
            mean: vec![0.0; dim],
            m2: vec![0.0; dim],
        }
    }

    pub fn normalize_values(&mut self, input: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; self.dim];

        match &self.mode {
            NormalizationMode::RunningStats => {
                self.update_running_stats(input);
                for i in 0..self.dim {
                    let x = input.get(i).copied().unwrap_or(0.0);
                    let std = self.running_std(i).max(self.epsilon);
                    output[i] = (x - self.mean[i]) / std;
                }
            }
            NormalizationMode::FixedBounds { mins, maxs } => {
                for i in 0..self.dim {
                    let x = input.get(i).copied().unwrap_or(0.0);
                    let min = mins[i];
                    let max = maxs[i];
                    let center = (min + max) * 0.5;
                    let half_range = ((max - min) * 0.5).max(self.epsilon);
                    output[i] = (x - center) / half_range;
                }
            }
        }

        self.clamp_slice(&mut output);
        if self.l2_normalize {
            Self::l2_normalize_slice(&mut output, self.epsilon);
            self.clamp_slice(&mut output);
        }

        output
    }

    fn update_running_stats(&mut self, input: &[f32]) {
        self.count = self.count.saturating_add(1);
        let count_f = self.count as f32;

        for i in 0..self.dim {
            let x = input.get(i).copied().unwrap_or(0.0);
            let delta = x - self.mean[i];
            self.mean[i] += delta / count_f;
            let delta2 = x - self.mean[i];
            self.m2[i] += delta * delta2;
        }
    }

    fn running_std(&self, idx: usize) -> f32 {
        if self.count <= 1 {
            1.0
        } else {
            (self.m2[idx] / (self.count - 1) as f32).sqrt()
        }
    }

    fn clamp_slice(&self, values: &mut [f32]) {
        for value in values {
            *value = value.clamp(self.clamp_min, self.clamp_max);
        }
    }

    fn l2_normalize_slice(values: &mut [f32], epsilon: f32) {
        let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > epsilon {
            for value in values {
                *value /= norm;
            }
        }
    }
}
