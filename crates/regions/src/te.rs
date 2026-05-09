use mini_snn::{Hub, HubConfig, Hex};
use std::collections::HashMap;
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct TeHub {
    pub hub: Hub,
    pub rulesets: HashMap<u64, Vec<Hex>>,
}

impl TeHub {
    pub fn new(_num_neurons: usize) -> Self {
        let config = HubConfig::default();

        Self {
            hub: Hub::new(config),
            rulesets: HashMap::new(),
        }
    }

    /// Evaluates current patterns against Te's established rulesets.
    /// If there are no rules, the pattern passes through.
    /// If there are rules, it filters out patterns that don't conform.
    pub fn filter_and_evaluate(&mut self, _currents: &[f32], judged_hexes: &[Hex]) -> Vec<Hex> {
        if self.rulesets.is_empty() {
            return judged_hexes.to_vec();
        }

        let mut approved = Vec::new();
        // A simple gate logic: checking if elements overlap with rulesets
        for hex in judged_hexes {
            let mut conforms = false;
            for rule in self.rulesets.values() {
                if rule.iter().any(|r| r.q == hex.q && r.r == hex.r && r.s == hex.s) {
                    conforms = true;
                    break;
                }
            }
            if conforms {
                approved.push(hex.clone());
            }
        }
        
        approved
    }
}
