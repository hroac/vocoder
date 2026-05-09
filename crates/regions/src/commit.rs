use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CommitMode {
    ReadOnly,
    Learn,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GrowthBudget {
    pub max_new_neurons_global: usize,
    pub max_new_synapses_global: usize,
    pub max_new_memories_global: usize,
    pub max_new_neurons_per_ingest: usize,
    pub max_new_synapses_per_ingest: usize,
    pub max_new_memories_per_ingest: usize,
    pub new_neurons: usize,
    pub new_synapses: usize,
    pub new_memories: usize,
}

impl GrowthBudget {
    pub fn conservative() -> Self {
        Self {
            max_new_neurons_global: 200_000,
            max_new_synapses_global: 1_000_000,
            max_new_memories_global: 400_000,
            max_new_neurons_per_ingest: 512,
            max_new_synapses_per_ingest: 4096,
            max_new_memories_per_ingest: 512,
            ..Self::default()
        }
    }

    pub fn reset_ingest(&mut self) {
        self.new_neurons = 0;
        self.new_synapses = 0;
        self.new_memories = 0;
    }
}
