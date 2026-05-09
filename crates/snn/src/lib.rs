pub mod geometry;
pub mod hub;
pub mod neuron;
pub mod normalization;
pub mod synapse;

pub use geometry::{hash_hexes, Hex};
pub use hub::{Hub, HubConfig, Neuromodulators};
pub use neuron::NeuronState;
pub use synapse::Synapse16;
pub mod embedding;
pub use embedding::{Embedding, LearnedProjection};
pub use normalization::{NormalizationMode, Normalizer};
