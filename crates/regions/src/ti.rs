use mini_snn::{Hub, HubConfig};
use std::collections::HashMap;
use serde::{Deserialize, Serialize};

/// Internal Logic SNN Hub (Ti)
/// Represents logical consistency, gates, and rule-sets via contradiction and coherence checks.
#[derive(Clone, Serialize, Deserialize)]
pub struct TiHub {
    pub hub: Hub,
    // Tracks historical coherence scores for specific topologies
    // (A topology is represented by a hash of the active inputs)
    pub topological_history: HashMap<u64, f32>,
}

impl TiHub {
    pub fn new() -> Self {
        let mut config = HubConfig::default();
        config.num_neurons = 100;
        config.stdp_learning_rate = 0.05; // Slightly higher STDP to learn logic gates faster

        Self {
            hub: Hub::new(config),
            topological_history: HashMap::new(),
        }
    }

    /// Evaluates inputs from internal routing, checking for contradiction or coherence.
    /// Returns spike activity level mapped to a logical consistency/modulation factor.
    pub fn evaluate(&mut self, inputs: &[f32]) -> f32 {
        // Hash the input pattern to represent its topology
        let mut hash_acc: u64 = 0;
        for (i, val) in inputs.iter().enumerate() {
            if *val > 0.1 {
                hash_acc ^= (i as u64).wrapping_mul(11400714819323198485u64);
            }
        }

        let spikes = self.hub.tick(inputs);
        let current_activity = (spikes.len() as f32) / (self.hub.neurons.len() as f32).max(1.0);

        // Calculate coherence based on history
        let previous_activity = self.topological_history.get(&hash_acc).copied().unwrap_or(0.0);

        let coherence;
        if previous_activity == 0.0 {
            // First time seeing this pattern. It is neither coherent nor contradictory yet.
            coherence = current_activity;
            self.topological_history.insert(hash_acc, current_activity);
        } else {
            // Calculate contradiction penalty if the network's response heavily deviates
            // from its established topological history.
            let diff = (current_activity - previous_activity).abs();

            // If the difference is large, it contradicts established rules (high penalty).
            // If the difference is small, it coheres with established rules (high reward).
            if diff > 0.3 {
                // Contradiction detected. Punish learning rate temporarily.
                self.hub.neuromodulators.dopamine -= 0.1;
                coherence = current_activity * 0.5; // Modulate down
            } else {
                // Coherence confirmed (e.g. 1 and 1 = 2 repeatedly gives the same topology response).
                // Reward STDP to cement this logic gate.
                self.hub.neuromodulators.dopamine += 0.05;
                coherence = current_activity * 1.5; // Modulate up
            }

            // Update history with a moving average
            self.topological_history.insert(hash_acc, previous_activity * 0.8 + current_activity * 0.2);
        }

        // Clamp dopamine to stable ranges
        self.hub.neuromodulators.dopamine = self.hub.neuromodulators.dopamine.clamp(-0.5, 1.0);

        // Coherence score mapped to [0.0, 1.0]
        coherence.clamp(0.0, 1.0)
    }
}
