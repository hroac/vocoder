use mini_snn::{Hex, Hub};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use crate::se::SeHub;
use crate::commit::{CommitMode, GrowthBudget};
use serde::{Deserialize, Serialize};

/// Represents a node in the Quadtree to perform scale inversion (staircasing).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum QuadNode {
    Leaf {
        hash: u64,
        hexes: Vec<(Hex, Vec<usize>)>, // Now holds hex + neuron mapping
        neurons: Vec<usize>, // The representative neurons for this leaf node
    },
    Internal {
        hash: u64,
        top_left: Box<QuadNode>,
        top_right: Box<QuadNode>,
        bottom_left: Box<QuadNode>,
        bottom_right: Box<QuadNode>,
        neurons: Vec<usize>, // The representative neurons for this internal node
    },
}

impl QuadNode {
    pub fn hash(&self) -> u64 {
        match self {
            QuadNode::Leaf { hash, .. } => *hash,
            QuadNode::Internal { hash, .. } => *hash,
        }
    }

    pub fn neurons(&self) -> &[usize] {
        match self {
            QuadNode::Leaf { neurons, .. } => neurons,
            QuadNode::Internal { neurons, .. } => neurons,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct NeHub {
    pub root: Option<QuadNode>,
}

impl NeHub {
    pub fn new() -> Self {
        Self { root: None }
    }

    /// Collects all derived leaf patterns from a quadnode.
    pub fn collect_derived_hexes(node: &QuadNode) -> Vec<(Hex, Vec<usize>)> {
        let mut derived = Vec::new();
        match node {
            QuadNode::Leaf { hexes, .. } => {
                derived.extend(hexes.clone());
            }
            QuadNode::Internal { top_left, top_right, bottom_left, bottom_right, .. } => {
                derived.extend(Self::collect_derived_hexes(top_left));
                derived.extend(Self::collect_derived_hexes(top_right));
                derived.extend(Self::collect_derived_hexes(bottom_left));
                derived.extend(Self::collect_derived_hexes(bottom_right));
            }
        }
        derived
    }

    /// Recursively breaks down causal bonds using a quadratic scale inversion (Quadtree).
    /// Hashing at each scale step generates the subjective bounds constraint.
    pub fn breakdown(&mut self, active_hexes: &[(Hex, Vec<usize>)], global_hub: &mut Hub, se_hub: &mut SeHub, mode: CommitMode, budget: GrowthBudget) -> Vec<(Hex, Vec<usize>)> {
        let mut budget = budget;
        if active_hexes.is_empty() {
            self.root = None;
            return Vec::new();
        }

        // Fast Path: Try to use the SNN first.
        let mut network_inputs = Vec::new();
        for (hex, neurons) in active_hexes {
            for (i, &neuron_id) in neurons.iter().enumerate() {
                let current = hex.embedding.values.get(i).copied().unwrap_or(0.0) * hex.activation;
                network_inputs.push((neuron_id, current));
            }
        }

        let spikes = global_hub.tick_and_observe(&network_inputs);
        if !spikes.is_empty() {
            // Attempt to recall a known Quadtree structure from SeHub based on the spike pattern
        }

        // Find bounds
        let mut min_q = i32::MAX;
        let mut max_q = i32::MIN;
        let mut min_r = i32::MAX;
        let mut max_r = i32::MIN;

        for (h, _) in active_hexes {
            if h.q < min_q { min_q = h.q; }
            if h.q > max_q { max_q = h.q; }
            if h.r < min_r { min_r = h.r; }
            if h.r > max_r { max_r = h.r; }
        }

        let root_node = self.build_quadtree(active_hexes, min_q, max_q, min_r, max_r, 0, 4, global_hub, se_hub, mode, &mut budget);
        let derived = Self::collect_derived_hexes(&root_node);
        self.root = Some(root_node);

        derived
    }

    fn build_quadtree(
        &self,
        hexes: &[(Hex, Vec<usize>)],
        min_q: i32,
        max_q: i32,
        min_r: i32,
        max_r: i32,
        depth: usize,
        max_depth: usize,
        global_hub: &mut Hub,
        se_hub: &mut SeHub,
        mode: CommitMode,
        budget: &mut GrowthBudget,
    ) -> QuadNode {
        if depth >= max_depth || hexes.len() <= 1 {
            let mut hasher = DefaultHasher::new();
            for (h, _) in hexes {
                h.q.hash(&mut hasher);
                h.r.hash(&mut hasher);
            }
            let hash = hasher.finish();

            let node_neurons = if let Some(existing) = se_hub.recall(hash).and_then(|v| v.first()).map(|(_, n)| n.clone()) {
                existing
            } else if mode == CommitMode::Learn && budget.new_neurons < budget.max_new_neurons_per_ingest {
                budget.new_neurons += 1;
                global_hub.allocate_neurons(1)
            } else {
                Vec::new()
            };

            // Connect the specific hex neurons to the leaf representing them (Bottom-up compression)
            if let Some(&target) = node_neurons.first() {
                for (_, hex_neurons) in hexes {
                    for &src_neuron in hex_neurons {
                        global_hub.connect(src_neuron, target, 10.0, 1);
                    }
                }
            }

            if mode == CommitMode::Learn {
                se_hub.store(hash, hexes.to_vec());
            }

            return QuadNode::Leaf {
                hash,
                hexes: hexes.to_vec(),
                neurons: node_neurons,
            };
        }

        let mid_q = min_q + (max_q - min_q) / 2;
        let mid_r = min_r + (max_r - min_r) / 2;

        let mut tl = Vec::new();
        let mut tr = Vec::new();
        let mut bl = Vec::new();
        let mut br = Vec::new();

        for (h, neurons) in hexes {
            if h.q <= mid_q && h.r <= mid_r { tl.push((h.clone(), neurons.clone())); }
            else if h.q > mid_q && h.r <= mid_r { tr.push((h.clone(), neurons.clone())); }
            else if h.q <= mid_q && h.r > mid_r { bl.push((h.clone(), neurons.clone())); }
            else { br.push((h.clone(), neurons.clone())); }
        }

        let tl_node = self.build_quadtree(&tl, min_q, mid_q, min_r, mid_r, depth + 1, max_depth, global_hub, se_hub, mode, budget);
        let tr_node = self.build_quadtree(&tr, mid_q + 1, max_q, min_r, mid_r, depth + 1, max_depth, global_hub, se_hub, mode, budget);
        let bl_node = self.build_quadtree(&bl, min_q, mid_q, mid_r + 1, max_r, depth + 1, max_depth, global_hub, se_hub, mode, budget);
        let br_node = self.build_quadtree(&br, mid_q + 1, max_q, mid_r + 1, max_r, depth + 1, max_depth, global_hub, se_hub, mode, budget);

        let mut hasher = DefaultHasher::new();
        tl_node.hash().hash(&mut hasher);
        tr_node.hash().hash(&mut hasher);
        bl_node.hash().hash(&mut hasher);
        br_node.hash().hash(&mut hasher);
        let hash = hasher.finish();

        // Allocate a node neuron to represent this quadrant
        let node_neurons = if let Some(existing) = se_hub.recall(hash).and_then(|v| v.first()).map(|(_, n)| n.clone()) {
            existing
        } else if mode == CommitMode::Learn && budget.new_neurons < budget.max_new_neurons_per_ingest {
            budget.new_neurons += 1;
            global_hub.allocate_neurons(1)
        } else {
            Vec::new()
        };

        // Connect the 4 child node neurons to the parent node neuron (Bottom-up quadration)
        if let Some(&target) = node_neurons.first() {
            for child_node in [&tl_node, &tr_node, &bl_node, &br_node] {
                for &child_neuron in child_node.neurons() {
                    global_hub.connect(child_neuron, target, 10.0, 1);
                }
            }
        }

        QuadNode::Internal {
            hash,
            top_left: Box::new(tl_node),
            top_right: Box::new(tr_node),
            bottom_left: Box::new(bl_node),
            bottom_right: Box::new(br_node),
            neurons: node_neurons,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mini_snn::{Embedding, HubConfig};

    #[test]
    fn test_ne_quadtree_with_global_hub() {
        let mut ne = NeHub::new();
        let mut global_hub = Hub::new(HubConfig::default());
        let mut se_hub = crate::se::SeHub::new();

        let n1 = global_hub.allocate_neurons(1);
        let n2 = global_hub.allocate_neurons(1);
        let n3 = global_hub.allocate_neurons(1);

        let hexes = vec![
            (Hex::new(0, 0, 0, 10.0, Embedding::new(vec![0.1])), n1),
            (Hex::new(10, 10, -20, 10.0, Embedding::new(vec![0.1])), n2),
            (Hex::new(-10, -10, 20, 10.0, Embedding::new(vec![0.1])), n3),
        ];

        let derived = ne.breakdown(&hexes, &mut global_hub, &mut se_hub, crate::commit::CommitMode::Learn, crate::commit::GrowthBudget::conservative());

        assert!(ne.root.is_some());
        assert!(!derived.is_empty());
        assert!(global_hub.neurons.len() > 3); // The tree should allocate new neurons for internal and leaf nodes
    }
}
