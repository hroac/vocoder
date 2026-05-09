use crate::neuron::NeuronState;
use crate::synapse::Synapse16;

use std::collections::VecDeque;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Neuromodulators {
    pub dopamine: f32,      // Modulates learning rate
    pub serotonin: f32,     // Modulates threshold/excitability
    pub norepinephrine: f32,// Injects noise/arousal
    pub acetylcholine: f32, // Modulates memory encoding
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HubConfig {
    pub num_neurons: usize,
    pub stdp_learning_rate: f32,
    pub max_synapses_per_neuron: usize,
}

impl Default for HubConfig {
    fn default() -> Self {
        Self {
            num_neurons: 256,
            stdp_learning_rate: 0.01,
            max_synapses_per_neuron: 256,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Hub {
    pub config: HubConfig,
    pub neurons: Vec<NeuronState>,
    pub synapses: Vec<Vec<Synapse16>>,
    pub neuromodulators: Neuromodulators,
    pub spike_queue: VecDeque<(usize, u16, f32)>, // (target_neuron, delay, weight)
}

impl Hub {
    pub fn new(config: HubConfig) -> Self {
        let mut hub = Self {
            config,
            neurons: Vec::new(),
            synapses: Vec::new(),
            neuromodulators: Neuromodulators::default(),
            spike_queue: VecDeque::new(),
        };
        let num_neurons = hub.config.num_neurons;
        hub.allocate_neurons(num_neurons);
        hub
    }

    pub fn allocate_neurons(&mut self, count: usize) -> Vec<usize> {
        let start_idx = self.neurons.len();
        for _ in 0..count {
            self.neurons.push(NeuronState::new_regular_spiking());
            self.synapses.push(Vec::new());
        }
        (start_idx..start_idx + count).collect()
    }

    pub fn connect(&mut self, source: usize, target: usize, weight: f32, delay: u16) {
        if source < self.neurons.len() && target < self.neurons.len() {
            if self.synapses[source].len() >= self.config.max_synapses_per_neuron {
                return;
            }
            if self.synapses[source]
                .iter()
                .any(|s| s.target_neuron as usize == target && s.delay_ms == delay)
            {
                return;
            }
            let weight_q15 = (weight * 32767.0).clamp(-32768.0, 32767.0) as i16;
            self.synapses[source].push(Synapse16::new(target as u32, weight_q15, delay, 0));
        }
    }

    pub fn tick_and_observe(&mut self, inputs: &[(usize, f32)]) -> Vec<usize> {
        let mut external_currents = vec![0.0; self.neurons.len()];
        for &(neuron_idx, current) in inputs {
            if neuron_idx < external_currents.len() {
                external_currents[neuron_idx] = current;
            }
        }
        self.tick(&external_currents)
    }

    pub fn inject_current(&mut self, neuron_idx: usize, current: f32) {
        if neuron_idx < self.neurons.len() {
            // Apply current, bypassing some refractory if neuromodulator (NE) is high
            let ne_boost = self.neuromodulators.norepinephrine * 5.0;
            self.neurons[neuron_idx].v += current + ne_boost;
        }
    }

    /// Ticks the network. Returns indices of neurons that spiked during this tick.
    pub fn tick(&mut self, external_currents: &[f32]) -> Vec<usize> {
        let dt = 1.0;
        let mut spikes = Vec::new();

        // Process delayed spikes
        let mut current_inputs = vec![0.0; self.neurons.len()];
        for i in 0..self.neurons.len() {
            if i < external_currents.len() {
                current_inputs[i] += external_currents[i];
            }
        }

        // Add noise from Norepinephrine
        if self.neuromodulators.norepinephrine > 0.0 {
            for input in current_inputs.iter_mut() {
                *input += self.neuromodulators.norepinephrine * 2.0;
            }
        }
        self.neuromodulators.dopamine = (self.neuromodulators.dopamine * 0.995).clamp(-0.5, 1.0);

        // Decrease delays and apply arrived spikes
        let mut next_queue = VecDeque::new();
        while let Some((target, delay, weight)) = self.spike_queue.pop_front() {
            if delay == 0 {
                current_inputs[target] += weight;
            } else {
                next_queue.push_back((target, delay - 1, weight));
            }
        }
        self.spike_queue = next_queue;

        // Update neurons
        for (i, neuron) in self.neurons.iter_mut().enumerate() {
            // Apply serotonin modulation to threshold
            let original_threshold = neuron.threshold;
            neuron.threshold += self.neuromodulators.serotonin * 10.0;

            if neuron.update(current_inputs[i], dt) {
                spikes.push(i);
            }

            // Reset threshold
            neuron.threshold = original_threshold;
        }

        // Propagate spikes and apply STDP
        for &source_idx in &spikes {
            for synapse in &mut self.synapses[source_idx] {
                let weight_f32 = (synapse.weight_q15 as f32) / 32767.0;
                self.spike_queue.push_back((synapse.target_neuron as usize, synapse.delay_ms, weight_f32));

                // STDP: If target spiked recently, increase weight (LTP)
                let target_neuron = &self.neurons[synapse.target_neuron as usize];
                if target_neuron.trace > 0.1 {
                    let learning_rate = self.config.stdp_learning_rate * (1.0 + self.neuromodulators.dopamine);
                    let delta = learning_rate * target_neuron.trace;
                    let new_weight = weight_f32 + delta;
                    synapse.weight_q15 = (new_weight * 32767.0).clamp(-32768.0, 32767.0) as i16;
                }
            }
        }

        // STDP: LTD
        for (target_idx, target_neuron) in self.neurons.iter().enumerate() {
            if !spikes.contains(&target_idx) && target_neuron.trace > 0.1 {
                 for source_synapses in &mut self.synapses {
                     for synapse in source_synapses {
                         if synapse.target_neuron as usize == target_idx {
                             let learning_rate = self.config.stdp_learning_rate * (1.0 + self.neuromodulators.dopamine);
                             let weight_f32 = (synapse.weight_q15 as f32) / 32767.0;
                             let delta = learning_rate * target_neuron.trace * 0.5;
                             let mut new_weight = weight_f32 - delta;
                             new_weight = new_weight.max(0.0);
                             synapse.weight_q15 = (new_weight * 32767.0).clamp(-32768.0, 32767.0) as i16;
                         }
                     }
                 }
            }
        }

        spikes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hub_creation_and_tick() {
        let config = HubConfig { num_neurons: 10, stdp_learning_rate: 0.01, max_synapses_per_neuron: 256 };
        let mut hub = Hub::new(config);

        let allocated = hub.allocate_neurons(10);
        assert_eq!(allocated.len(), 10);

        hub.connect(0, 1, 10.0, 1);

        hub.inject_current(0, 50.0);
        let spikes = hub.tick(&vec![0.0; 20]);

        assert!(spikes.contains(&0));

        let _spikes_observed = hub.tick_and_observe(&[(1, 50.0)]);
    }
}
