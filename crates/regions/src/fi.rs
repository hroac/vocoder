use mini_snn::{Hub, HubConfig};
use std::collections::HashMap;
use serde::{Deserialize, Serialize};

/// Internal Values SNN Hub (Fi)
/// Represents subjective values and priority via habituation and dopamine rewards.
#[derive(Clone, Serialize, Deserialize)]
pub struct FiHub {
    pub hub: Hub,
    // Tracks historical dopamine rewards mapped to topological hashes
    pub value_history: HashMap<u64, ValueState>,
    // The previous network-wide dopamine level to detect changes
    pub last_dopamine_level: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ValueState {
    pub salience: f32,     // Activity rate/salience
    pub peak_dopamine: f32,// The highest dopamine this pattern achieved
    pub subjective_value: f32, // Final computed subjective value assigned to this pattern
}

impl FiHub {
    pub fn new() -> Self {
        let mut config = HubConfig::default();
        config.num_neurons = 100;
        config.stdp_learning_rate = 0.01;
        Self {
            hub: Hub::new(config),
            value_history: HashMap::new(),
            last_dopamine_level: 0.0,
        }
    }

    /// Evaluates inputs from internal routing, habituating to patterns to cement subjective values.
    /// Returns spike activity level mapped to a value consistency/modulation factor.
    pub fn evaluate(&mut self, inputs: &[f32], current_dopamine: f32) -> f32 {
        // Hash the input pattern to represent its topology
        let mut hash_acc: u64 = 0;
        for (i, val) in inputs.iter().enumerate() {
            if *val > 0.1 {
                hash_acc ^= (i as u64).wrapping_mul(11400714819323198485u64);
            }
        }

        let spikes = self.hub.tick(inputs);
        let salience = (spikes.len() as f32) / (self.hub.neurons.len() as f32).max(1.0);
        let dopamine_delta = current_dopamine - self.last_dopamine_level;

        let value_state = self.value_history.entry(hash_acc).or_insert(ValueState::default());

        // Update rolling salience
        value_state.salience = value_state.salience * 0.8 + salience * 0.2;

        // Track the highest dopamine reward this pattern has ever achieved
        if current_dopamine > value_state.peak_dopamine {
            value_state.peak_dopamine = current_dopamine;
        }

        // Habituation logic: If dopamine is dropping/normalizing but salience remains high,
        // it transitions from a novel reward into a solidified subjective value.
        if dopamine_delta <= 0.0 && value_state.salience > 0.3 && value_state.peak_dopamine > 0.5 {
            value_state.subjective_value = value_state.peak_dopamine * value_state.salience;
        } else if dopamine_delta > 0.0 {
            // Still actively rewarding, value is tentative
            value_state.subjective_value = current_dopamine * salience * 0.5;
        } else {
             // Not enough salience or dopamine to care
             value_state.subjective_value *= 0.95; // Decay
        }

        self.last_dopamine_level = current_dopamine;

        // Returns the subjective value, driving modulation
        // A high value will increase network attention/routing preference for this pattern
        value_state.subjective_value.clamp(0.0, 1.0)
    }
}
