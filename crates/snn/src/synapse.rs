use core::cmp::Ordering;
use serde::{Deserialize, Serialize};

/// Fixed-size synapse descriptor.
/// Layout is explicitly 16 bytes to guarantee predictable serialization and memory footprint.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Synapse16 {
    pub target_neuron: u32, // 4 bytes
    pub weight_q15: i16,    // 2 bytes
    pub delay_ms: u16,      // 2 bytes
    pub trace: i32,         // 4 bytes
    pub padding: u32,       // 4 bytes (to align to 16 bytes)
}

impl Synapse16 {
    #[inline]
    pub const fn new(target_neuron: u32, weight_q15: i16, delay_ms: u16, trace: i32) -> Self {
        Self {
            target_neuron,
            weight_q15,
            delay_ms,
            trace,
            padding: 0,
        }
    }

    #[inline]
    pub fn weight_magnitude(&self) -> u16 {
        self.weight_q15.unsigned_abs()
    }

    #[inline]
    pub fn cmp_weight(&self, other: &Self) -> Ordering {
        self.weight_magnitude().cmp(&other.weight_magnitude())
    }
}

/// Compile-time guard to ensure the packed layout stays within the 16 byte budget.
const _: [(); 16] = [(); core::mem::size_of::<Synapse16>()];

/// Bounded in-memory cache of high-priority synapses for a single neuron.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotSynapseCache {
    pub entries: Vec<Synapse16>,
    pub capacity: usize,
}

impl HotSynapseCache {
    #[inline]
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            entries: Vec::new(),
            capacity,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &Synapse16> {
        self.entries.iter()
    }

    #[inline]
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut Synapse16> {
        self.entries.iter_mut()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Inserts or updates a synapse within the hot cache.
    /// When the cache is full the weakest-weight entry is evicted to make room for the new synapse.
    #[inline]
    pub fn insert(&mut self, synapse: Synapse16) -> Option<Synapse16> {
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|entry| entry.target_neuron == synapse.target_neuron)
        {
            *existing = synapse;
            return None;
        }

        if self.entries.len() < self.capacity {
            self.entries.push(synapse);
            return None;
        }

        let (idx, weakest) = self
            .entries
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.cmp_weight(b))
            .expect("hot cache cannot be empty when at capacity");

        let evicted = *weakest;
        self.entries[idx] = synapse;
        Some(evicted)
    }
}
