use mini_snn::{Embedding, Hex, Hub, LearnedProjection, Normalizer};
use std::collections::HashSet;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Triangle {
    pub p1: (i32, i32),
    pub p2: (i32, i32),
    pub p3: (i32, i32),
}

impl Triangle {
    pub fn new(mut points: [(i32, i32); 3]) -> Self {
        points.sort();
        Self {
            p1: points[0],
            p2: points[1],
            p3: points[2],
        }
    }
}

use mini_snn::hash_hexes;
use serde::{Deserialize, Serialize};
use crate::commit::{CommitMode, GrowthBudget};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeResult {
    pub latents: Vec<(Hex, Vec<usize>)>,
    pub confidence: f32,
    pub coherent: bool,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct NiHub {
    pub causal_bonds: HashSet<Triangle>,
    projection: LearnedProjection,
    pre_projection_normalizer: Normalizer,
    embedding_dim: usize,
    coherence_threshold: f32,
}

impl NiHub {
    pub fn new(embedding_dim: usize) -> Self {
        Self {
            causal_bonds: HashSet::new(),
            projection: LearnedProjection::new(embedding_dim * 3, embedding_dim, 42),
            pre_projection_normalizer: Normalizer::running(embedding_dim, -3.0, 3.0, false, 4),
            embedding_dim,
            coherence_threshold: 1.1, // Calibrated threshold for normalized projection inputs.
        }
    }

    fn euclidean_distance(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt()
    }

    fn is_coherent(&self, candidate: &[f32], sources: &[&[f32]; 3]) -> bool {
        let mut total_distance = 0.0;
        for source in sources {
            total_distance += Self::euclidean_distance(candidate, source);
        }
        let avg_distance = total_distance / 3.0;
        avg_distance < self.coherence_threshold
    }

    /// Evaluates a single layer of triadic comparison.
    /// Finds spatial triangles up to `max_dist` apart and attempts to project their embeddings
    /// into a coherent compressed latent embedding.
    fn compress_layer(
        &mut self,
        hexes: &[(Hex, Vec<usize>)], // Input now carries assigned neuron IDs
        max_dist: i32,
        max_outputs: usize,
        global_hub: &mut Hub,
        se_hub: &mut crate::se::SeHub,
        mode: CommitMode,
        budget: &mut GrowthBudget,
    ) -> Vec<(Hex, Vec<usize>)> {
        let mut next_layer = Vec::new();
        let n = hexes.len();

        if n < 3 {
            return hexes.to_vec();
        }

        // To prevent combinatoric explosion, we evaluate triplets within `max_dist`
        for i in 0..n {
            for j in (i + 1)..n {
                for k in (j + 1)..n {
                    if next_layer.len() >= max_outputs {
                        return next_layer;
                    }

                    let (h1, n1) = &hexes[i];
                    let (h2, n2) = &hexes[j];
                    let (h3, n3) = &hexes[k];

                    let d12 = hex_distance(h1, h2);
                    let d23 = hex_distance(h2, h3);
                    let d31 = hex_distance(h3, h1);

                    if d12 <= max_dist && d23 <= max_dist && d31 <= max_dist {
                        let tri = Triangle::new([(h1.q, h1.r), (h2.q, h2.r), (h3.q, h3.r)]);
                        self.causal_bonds.insert(tri);

                        let h1_norm = self
                            .pre_projection_normalizer
                            .normalize_values(&h1.embedding.values);
                        let h2_norm = self
                            .pre_projection_normalizer
                            .normalize_values(&h2.embedding.values);
                        let h3_norm = self
                            .pre_projection_normalizer
                            .normalize_values(&h3.embedding.values);

                        let mut combined_input = Vec::with_capacity(self.embedding_dim * 3);
                        combined_input.extend_from_slice(&h1_norm);
                        combined_input.extend_from_slice(&h2_norm);
                        combined_input.extend_from_slice(&h3_norm);

                        let candidate = self.projection.project(&combined_input);
                        let sources = [&h1_norm[..], &h2_norm[..], &h3_norm[..]];

                        if self.is_coherent(&candidate, &sources) {
                            let center_q = (h1.q + h2.q + h3.q) / 3;
                            let center_r = (h1.r + h2.r + h3.r) / 3;
                            let center_s = (h1.s + h2.s + h3.s) / 3;
                            let new_activation =
                                (h1.activation + h2.activation + h3.activation) / 3.0;

                            let new_hex = Hex::new(
                                center_q,
                                center_r,
                                center_s,
                                new_activation,
                                Embedding::with_version(
                                    candidate.clone(),
                                    self.pre_projection_normalizer.version_tag,
                                ),
                            );

                            let object_hash = hash_hexes(&[new_hex.clone()]);
                            let new_neurons = if let Some(existing) = se_hub.recall(object_hash).and_then(|v| v.first()).map(|(_, n)| n.clone()) {
                                existing
                            } else if mode == CommitMode::Learn && budget.new_neurons + candidate.len() <= budget.max_new_neurons_per_ingest {
                                budget.new_neurons += candidate.len();
                                global_hub.allocate_neurons(candidate.len())
                            } else {
                                Vec::new()
                            };

                            // Wire the 3 source neuron clusters into the new output cluster (forming the Triad in SNN)
                            for &target_neuron in &new_neurons {
                                for source_cluster in [n1, n2, n3] {
                                    for &source_neuron in source_cluster {
                                        // Connect with an initial weight, STDP will strengthen it later
                                        global_hub.connect(source_neuron, target_neuron, 15.0, 1);
                                    }
                                }
                            }

                            next_layer.push((new_hex, new_neurons));
                        }
                    }
                }
            }
        }

        next_layer
    }

    /// Iterative Triadic Comparison logic with bounds to prevent blowup.
    /// Runs Top-Down (81 -> 27 -> 9 -> 3) and/or Bottom-Up (3 -> 9 -> 27 -> 81).
    /// For convergence of patterns, it runs layers iteratively based on confidence.
    pub fn triangulate(
        &mut self,
        active_hexes: &[(Hex, Vec<usize>)],
        global_hub: &mut Hub,
        se_hub: &mut crate::se::SeHub,
        mode: CommitMode,
        budget: GrowthBudget,
    ) -> SeResult {
        let mut budget = budget;
        if active_hexes.len() < 3 {
            return SeResult {
                latents: active_hexes.to_vec(),
                confidence: 0.0,
                coherent: false,
            };
        }

        let mut base_confidence = 0.0;

        // Fast Path: Try to use the SNN first.
        let mut network_inputs = Vec::new();
        for (hex, neurons) in active_hexes {
            for (i, &neuron_id) in neurons.iter().enumerate() {
                // Apply the embedding value as electrical current
                let current = hex.embedding.values.get(i).copied().unwrap_or(0.0) * hex.activation;
                network_inputs.push((neuron_id, current));
            }
        }

        // Tick network to see if it recognizes the pattern directly via spikes
        let spikes = global_hub.tick_and_observe(&network_inputs);

        let hexes_only: Vec<Hex> = active_hexes.iter().map(|(h, _)| h.clone()).collect();
        let query_hash = hash_hexes(&hexes_only);

        // Boost confidence if we recall an existing causal bond
        if let Some(_) = se_hub.recall(query_hash) {
            base_confidence += 0.5;
        }

        if !spikes.is_empty() {
            // Strong SNN response boosts confidence that we know this pattern
            base_confidence +=
                0.3 * (spikes.len() as f32 / global_hub.neurons.len() as f32).min(1.0);

            // Enhance SNN Pattern Recognition: check if the generalized spike form perfectly handles the incoming data
            // We reconstruct the SNN output by mapping spiked neurons back to their associated Hexes using se_hub's reverse index.
            let mut reconstructed_hexes = Vec::new();
            for &spike_idx in &spikes {
                if let Some(hex) = se_hub.neuron_to_hex.get(&spike_idx) {
                    reconstructed_hexes.push((hex.clone(), vec![spike_idx]));
                }
            }

            if !reconstructed_hexes.is_empty() {
                // Find maximum embedding dimension among inputs and recons
                let max_dim = active_hexes
                    .iter()
                    .map(|(h, _)| h.embedding.values.len())
                    .chain(
                        reconstructed_hexes
                            .iter()
                            .map(|(h, _)| h.embedding.values.len()),
                    )
                    .max()
                    .unwrap_or(0);

                if max_dim > 0 {
                    // Calculate average (centroid) of active input hexes
                    let mut avg_input = vec![0.0; max_dim];
                    let mut valid_inputs = 0;
                    for (hex, _) in active_hexes {
                        for (i, val) in hex.embedding.values.iter().enumerate() {
                            avg_input[i] += val;
                        }
                        valid_inputs += 1;
                    }

                    // Calculate average (centroid) of SNN reconstructed hexes
                    let mut avg_recon = vec![0.0; max_dim];
                    let mut valid_recons = 0;
                    for (hex, _) in &reconstructed_hexes {
                        for (i, val) in hex.embedding.values.iter().enumerate() {
                            avg_recon[i] += val;
                        }
                        valid_recons += 1;
                    }

                    if valid_inputs > 0 && valid_recons > 0 {
                        for i in 0..max_dim {
                            avg_input[i] /= valid_inputs as f32;
                            avg_recon[i] /= valid_recons as f32;
                        }

                        // Normalize centroids to unit vectors
                        let input_norm = avg_input.iter().map(|x| x * x).sum::<f32>().sqrt();
                        let recon_norm = avg_recon.iter().map(|x| x * x).sum::<f32>().sqrt();

                        if input_norm > 0.0 {
                            for x in &mut avg_input {
                                *x /= input_norm;
                            }
                        }
                        if recon_norm > 0.0 {
                            for x in &mut avg_recon {
                                *x /= recon_norm;
                            }
                        }

                        // Compare using Euclidean distance on normalized vectors
                        let dist = Self::euclidean_distance(&avg_input, &avg_recon);

                        // If the pattern holds up to the generalized form (distance is very small),
                        // we bypass algorithmic compression and rely entirely on the SNN learned synapses
                        if dist < 0.2 {
                            // Boost STDP learning rate natively in SNN via Dopamine as a reward for successful prediction
                            global_hub.neuromodulators.dopamine += 0.5;

                            // Return the reconstructed result immediately
                            return SeResult {
                                latents: reconstructed_hexes,
                                confidence: 1.0,
                                coherent: true,
                            };
                        }
                    }
                }
            }
        }

        // Determine if we do top-down or bottom-up based on the input count
        // For simplicity in this bounded iterative model, we try to compress up to 4 layers deep (3^0 to 3^4).
        // 81 -> 27 -> 9 -> 3 logic bounds.

        // We start with the input hexes. If there are too many, we cap the layer processing.
        let mut current_layer = active_hexes.to_vec();

        // Ensure we only process a maximum of 81 inputs to prevent fragmentation and blowup
        if current_layer.len() > 81 {
            // Sort by activation to keep the most salient inputs
            current_layer.sort_by(|(a, _), (b, _)| {
                b.activation
                    .partial_cmp(&a.activation)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            current_layer.truncate(81);
        }

        let target_sizes = [27, 9, 3, 1];
        let mut final_latents = Vec::new();

        // Run iterative bottom-up/top-down convergence layers
        for &max_outputs in &target_sizes {
            // Gradually increase spatial distance tolerance for higher order latent layers
            let max_dist = 3
                + (target_sizes.len()
                    - target_sizes.iter().position(|&x| x == max_outputs).unwrap())
                    as i32;

            let next_layer = self.compress_layer(&current_layer, max_dist, max_outputs, global_hub, se_hub, mode, &mut budget);

            if next_layer.is_empty() {
                // If compression fails (no coherent triangles found), stop deepening and return what we have
                break;
            }

            // Retain the compressed representations
            final_latents.extend(next_layer.clone());
            current_layer = next_layer;
        }

        // Calculate confidence based on compression success
        let compression_ratio = if !final_latents.is_empty() {
            final_latents.len() as f32 / active_hexes.len() as f32
        } else {
            0.0
        };

        // If compression ratio is high, it means we found many triangles, meaning high coherence
        let confidence = (base_confidence + compression_ratio).clamp(0.0, 1.0);
        let coherent = confidence > 0.6; // Threshold for coherence

        // Return the accumulated latent embeddings across all valid layers of comparison
        let latents = if final_latents.is_empty() {
            active_hexes.to_vec()
        } else {
            // Register all new patterns with SeHub using canonical hash
            for (hex, neurons) in &final_latents {
                let object_hash = hash_hexes(&[hex.clone()]);
                if mode == CommitMode::Learn {
                    se_hub.store(object_hash, vec![(hex.clone(), neurons.clone())]);
                }
            }
            final_latents
        };

        SeResult {
            latents,
            confidence,
            coherent,
        }
    }
}

fn hex_distance(a: &Hex, b: &Hex) -> i32 {
    ((a.q - b.q).abs() + (a.q + a.r - b.q - b.r).abs() + (a.r - b.r).abs()) / 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use mini_snn::HubConfig;

    #[test]
    fn test_ni_triangulation_with_global_hub() {
        let mut ni = NiHub::new(4);
        let mut global_hub = Hub::new(HubConfig::default());
        let mut se_hub = crate::se::SeHub::new();

        let n1 = global_hub.allocate_neurons(4);
        let n2 = global_hub.allocate_neurons(4);
        let n3 = global_hub.allocate_neurons(4);

        let hexes = vec![
            (
                Hex::new(0, 0, 0, 10.0, Embedding::new(vec![0.1, 0.2, 0.3, 0.4])),
                n1,
            ),
            (
                Hex::new(1, 0, -1, 10.0, Embedding::new(vec![0.1, 0.2, 0.3, 0.4])),
                n2,
            ),
            (
                Hex::new(0, 1, -1, 10.0, Embedding::new(vec![0.1, 0.2, 0.3, 0.4])),
                n3,
            ),
        ];

        let results = ni.triangulate(&hexes, &mut global_hub, &mut se_hub, crate::commit::CommitMode::Learn, crate::commit::GrowthBudget::conservative());

        // It should compress them and dynamically allocate new output neurons in the global hub
        assert!(!results.latents.is_empty());
        assert!(global_hub.neurons.len() > 12); // Initial 12 + Newly allocated latent neurons
    }
}
