use mini_snn::{Hub, HubConfig, Hex};
use std::collections::{VecDeque, HashMap};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BrocaOutput {
    pub current_frame: Vec<Hex>,
    pub temporal_salience_map: Vec<Hex>,
    pub predicted_continuation: Vec<Hex>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct BrocaHub {
    pub hub: Hub,
    // Buffer representing a timeline of reconstructed sequences.
    // Sequences are reconstructed over a rolling window.
    pub sequence_buffer: VecDeque<Vec<Hex>>,
    pub sequence_length: usize,
    // Maps a transition from coordinate A to coordinate B, and its weight.
    // ((from_q, from_r, from_s), (to_q, to_r, to_s)) -> weight
    pub transition_graph: HashMap<((i32, i32, i32), (i32, i32, i32)), f32>,
}

impl BrocaHub {
    pub fn new(_num_neurons: usize) -> Self {
        let config = HubConfig::default();

        Self {
            hub: Hub::new(config),
            sequence_buffer: VecDeque::new(),
            sequence_length: 5, // Maintains a rolling window of the last 5 sequences
            transition_graph: HashMap::new(),
        }
    }

    /// Instead of doing a raw merge, Broca attempts to sequence phonemes/morphemes
    /// from the filtered sets to reconstruct a structured timeline.
    /// It accumulates hexes by coordinate instead of duplicating them per timestep,
    /// creating a cleaner temporal salience map.
    pub fn reconstruct(&mut self, _currents: &[f32], te_filtered: &[Hex], fe_filtered: &[Hex]) -> BrocaOutput {
        let mut combined = te_filtered.to_vec();
        for f in fe_filtered {
            if !combined.iter().any(|c| c.q == f.q && c.r == f.r && c.s == f.s) {
                combined.push(f.clone());
            }
        }

        if combined.is_empty() {
            return BrocaOutput {
                current_frame: vec![],
                temporal_salience_map: vec![],
                predicted_continuation: vec![],
            };
        }

        // Build transition graph by comparing against previous frame
        if let Some(prev_frame) = self.sequence_buffer.back() {
            for prev_hex in prev_frame {
                for curr_hex in &combined {
                    let key = ((prev_hex.q, prev_hex.r, prev_hex.s), (curr_hex.q, curr_hex.r, curr_hex.s));
                    let weight = self.transition_graph.entry(key).or_insert(0.0);
                    // Add weight based on current activation
                    *weight += curr_hex.activation;
                }
            }
        }

        // Create a new sequenced step
        self.sequence_buffer.push_back(combined.clone());
        if self.sequence_buffer.len() > self.sequence_length {
            self.sequence_buffer.pop_front();
        }

        // Accumulate sequence motif: one hex per coordinate,
        // activation = sum of weighted activations across the buffer
        let mut accumulation_map: HashMap<(i32, i32, i32), Hex> = HashMap::new();

        for (time_step, hex_list) in self.sequence_buffer.iter().enumerate() {
            let temporal_weight = (time_step + 1) as f32 / self.sequence_buffer.len() as f32;

            for hex in hex_list {
                let coord = (hex.q, hex.r, hex.s);
                let weighted_activation = hex.activation * temporal_weight;

                accumulation_map.entry(coord)
                    .and_modify(|existing_hex| existing_hex.activation += weighted_activation)
                    .or_insert_with(|| {
                        let mut initial = hex.clone();
                        initial.activation = weighted_activation;
                        initial
                    });
            }
        }

        let mut temporal_salience_map: Vec<Hex> = accumulation_map.into_values().collect();
        temporal_salience_map.sort_by(|a, b| a.q.cmp(&b.q).then(a.r.cmp(&b.r)));

        // Predict continuation based on strongest transition weights from current frame
        let mut predicted_continuation = Vec::new();
        for curr_hex in &combined {
            let mut best_next_coord = None;
            let mut max_weight = 0.0;

            for (&(from, to), &weight) in &self.transition_graph {
                if from == (curr_hex.q, curr_hex.r, curr_hex.s) && weight > max_weight {
                    max_weight = weight;
                    best_next_coord = Some(to);
                }
            }

            if let Some(to_coord) = best_next_coord {
                // If we predict a continuation, build a dummy hex for it (or use an average embedding)
                predicted_continuation.push(Hex::new(
                    to_coord.0, to_coord.1, to_coord.2,
                    curr_hex.activation * 0.5, // degraded prediction activation
                    curr_hex.embedding.clone(), // carry over embedding as proxy
                ));
            }
        }

        BrocaOutput {
            current_frame: combined,
            temporal_salience_map,
            predicted_continuation,
        }
    }
}
