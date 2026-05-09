use mini_snn::{Embedding, Hex, Hub, HubConfig, Normalizer};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

#[derive(Clone, Serialize, Deserialize)]
pub struct WernickeHub {
    pub hub: Hub,
    pub semantic_threshold: f32,
    pub precluster_normalizer: Normalizer,
}

impl WernickeHub {
    pub fn new(_num_neurons: usize) -> Self {
        let config = HubConfig::default();

        Self {
            hub: Hub::new(config),
            semantic_threshold: 0.8,
            precluster_normalizer: Normalizer::running(4, -3.0, 3.0, true, 2),
        }
    }

    /// Processes the input Hex Embedding.
    /// Wernicke acts as the structural recognition layer for incoming Se Hexes.
    /// It finds semantic relations by clustering spatial embeddings that fire together and are similar,
    /// outputting structured latent objects (semantic Hexes).
    pub fn process_embedding(&mut self, _currents: &[f32], input_hexes: &[Hex]) -> Vec<Hex> {
        if input_hexes.is_empty() {
            return vec![];
        }

        let normalized_hexes: Vec<Hex> = input_hexes
            .iter()
            .map(|hex| {
                let normalized = self
                    .precluster_normalizer
                    .normalize_values(&hex.embedding.values);

                Hex::new(
                    hex.q,
                    hex.r,
                    hex.s,
                    hex.activation,
                    Embedding::with_version(normalized, self.precluster_normalizer.version_tag),
                )
            })
            .collect();

        let cluster_indices =
            connected_component_clusters(&normalized_hexes, self.semantic_threshold);

        let mut semantic_hexes: Vec<(u64, i32, i32, i32, Hex)> = cluster_indices
            .into_iter()
            .map(|indices| {
                let members: Vec<Hex> = indices
                    .into_iter()
                    .map(|idx| normalized_hexes[idx].clone())
                    .collect();

                let cluster_hash = hash_hexes(&members);
                let semantic_hex = weighted_cluster_hex(&members);

                (
                    cluster_hash,
                    semantic_hex.q,
                    semantic_hex.r,
                    semantic_hex.s,
                    semantic_hex,
                )
            })
            .collect();

        semantic_hexes.sort_by_key(|(hash, q, r, s, _)| (*hash, *q, *r, *s));

        semantic_hexes
            .into_iter()
            .map(|(_, _, _, _, hex)| hex)
            .collect()
    }
}

fn hex_distance(a: &Hex, b: &Hex) -> i32 {
    ((a.q - b.q).abs() + (a.q + a.r - b.q - b.r).abs() + (a.r - b.r).abs()) / 2
}

fn euclidean_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        .sqrt()
}

fn normalized_euclidean_distance(a: &[f32], b: &[f32]) -> f32 {
    let dim = a.len().min(b.len());
    if dim == 0 {
        return 0.0;
    }

    euclidean_distance(&a[..dim], &b[..dim]) / (dim as f32).sqrt()
}

fn should_connect(a: &Hex, b: &Hex, semantic_threshold: f32) -> bool {
    hex_distance(a, b) <= 2
        && normalized_euclidean_distance(&a.embedding.values, &b.embedding.values)
            < semantic_threshold
}

fn connected_component_clusters(input_hexes: &[Hex], semantic_threshold: f32) -> Vec<Vec<usize>> {
    let n = input_hexes.len();
    let mut parent: Vec<usize> = (0..n).collect();
    let mut rank = vec![0usize; n];

    for i in 0..n {
        for j in (i + 1)..n {
            if should_connect(&input_hexes[i], &input_hexes[j], semantic_threshold) {
                union_sets(&mut parent, &mut rank, i, j);
            }
        }
    }

    let mut by_root: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let root = find_set(&mut parent, i);
        by_root.entry(root).or_default().push(i);
    }

    by_root.into_values().collect()
}

fn find_set(parent: &mut [usize], x: usize) -> usize {
    if parent[x] != x {
        let root = find_set(parent, parent[x]);
        parent[x] = root;
    }
    parent[x]
}

fn union_sets(parent: &mut [usize], rank: &mut [usize], a: usize, b: usize) {
    let mut root_a = find_set(parent, a);
    let mut root_b = find_set(parent, b);

    if root_a == root_b {
        return;
    }

    if rank[root_a] < rank[root_b] {
        std::mem::swap(&mut root_a, &mut root_b);
    }

    parent[root_b] = root_a;

    if rank[root_a] == rank[root_b] {
        rank[root_a] += 1;
    }
}

fn weighted_cluster_hex(cluster: &[Hex]) -> Hex {
    if cluster.len() == 1 {
        return cluster[0].clone();
    }

    let dim = cluster[0].embedding.dim();
    let mut combined_embedding = vec![0.0; dim];
    let mut weighted_q = 0.0;
    let mut weighted_r = 0.0;
    let mut weighted_s = 0.0;
    let mut weighted_act = 0.0;
    let mut weight_sum = 0.0;

    for hex in cluster {
        let salience_weight = hex.activation.max(0.0) + 1e-6;
        weight_sum += salience_weight;

        weighted_q += (hex.q as f32) * salience_weight;
        weighted_r += (hex.r as f32) * salience_weight;
        weighted_s += (hex.s as f32) * salience_weight;
        weighted_act += hex.activation * salience_weight;

        for (idx, value) in hex.embedding.values.iter().take(dim).enumerate() {
            combined_embedding[idx] += value * salience_weight;
        }
    }

    if weight_sum > 0.0 {
        for value in &mut combined_embedding {
            *value /= weight_sum;
        }
    }

    Hex::new(
        (weighted_q / weight_sum).round() as i32,
        (weighted_r / weight_sum).round() as i32,
        (weighted_s / weight_sum).round() as i32,
        weighted_act / weight_sum,
        Embedding::new(combined_embedding),
    )
}

fn hash_hexes(hexes: &[Hex]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();

    for hex in hexes {
        hex.q.hash(&mut hasher);
        hex.r.hash(&mut hasher);
        hex.s.hash(&mut hasher);

        for v in &hex.embedding.values {
            v.to_bits().hash(&mut hasher);
        }
    }

    hasher.finish()
}