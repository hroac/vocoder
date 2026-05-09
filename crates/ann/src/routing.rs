use mini_snn::Hex;
use serde::{Deserialize, Serialize};

/// Routing layer to bridge Perception hubs to Judgment hubs.
#[derive(Clone, Serialize, Deserialize)]
pub struct Router {
    pub route_confidence: f32,
}

impl Router {
    pub fn new() -> Self {
        Self {
            route_confidence: 1.0,
        }
    }

    /// Transforms active hexes representing routing them from perception to judgment
    pub fn dispatch(&self, active_hexes: &[Hex]) -> Vec<Hex> {
        active_hexes.iter().map(|hex| {
            let mut transformed = hex.clone();
            transformed.activation *= self.route_confidence;
            transformed
        }).collect()
    }
}
