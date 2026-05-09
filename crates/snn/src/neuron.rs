use crate::synapse::HotSynapseCache;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuronState {
    pub v: f32, // Membrane potential
    pub u: f32, // Recovery variable
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub threshold: f32,
    pub refractory_time: u16,
    pub trace: f32, // Pre-synaptic trace for STDP
    pub hot_synapses: HotSynapseCache, // Cache of bounded high priority synapses
}

impl NeuronState {
    pub fn new_regular_spiking() -> Self {
        Self {
            v: -65.0,
            u: -65.0 * 0.2,
            a: 0.02,
            b: 0.2,
            c: -65.0,
            d: 8.0,
            threshold: 30.0,
            refractory_time: 0,
            trace: 0.0,
            hot_synapses: HotSynapseCache::new(32), // default capacity of 32 hot synapses per neuron
        }
    }

    pub fn update(&mut self, current: f32, dt: f32) -> bool {
        if self.refractory_time > 0 {
            self.refractory_time -= 1;
            return false;
        }

        // Izhikevich model ODEs
        self.v += dt * (0.04 * self.v * self.v + 5.0 * self.v + 140.0 - self.u + current);
        self.u += dt * self.a * (self.b * self.v - self.u);

        // Decay STDP trace
        self.trace *= 0.95; // Time constant decay

        if self.v >= self.threshold {
            self.v = self.c;
            self.u += self.d;
            self.refractory_time = 2; // Arbitrary refractory period
            self.trace += 1.0; // Spike occurs, increase trace
            true
        } else {
            false
        }
    }
}
