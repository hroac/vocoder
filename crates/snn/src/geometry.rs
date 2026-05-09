use crate::embedding::Embedding;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hex {
    pub q: i32,
    pub r: i32,
    pub s: i32,
    pub activation: f32,
    pub embedding: Embedding,
}

impl Hex {
    pub fn new(q: i32, r: i32, s: i32, activation: f32, embedding: Embedding) -> Self {
        Self { q, r, s, activation, embedding }
    }
}

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Generates a canonical hash for a collection of Hexes.
/// This sorts the hexes by coordinates and quantizes the embeddings,
/// entirely excluding raw `activation` which fluctuates wildly.
pub fn hash_hexes(hexes: &[Hex]) -> u64 {
    if hexes.is_empty() {
        return 42;
    }

    let mut sorted_hexes = hexes.to_vec();
    // Sort by coordinates to guarantee structural identity
    sorted_hexes.sort_by(|a, b| a.q.cmp(&b.q).then(a.r.cmp(&b.r)).then(a.s.cmp(&b.s)));

    let mut hasher = DefaultHasher::new();

    for hex in &sorted_hexes {
        hex.q.hash(&mut hasher);
        hex.r.hash(&mut hasher);
        hex.s.hash(&mut hasher);

        // Quantize embedding to roughly 2 decimal places to absorb noise
        for &val in &hex.embedding.values {
            let quantized = (val * 100.0).round() as i32;
            quantized.hash(&mut hasher);
        }
    }

    let result = hasher.finish();
    if result == 0 { 42 } else { result }
}
