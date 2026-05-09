use mini_snn::{Embedding, Hex, Normalizer};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use crate::commit::{CommitMode, GrowthBudget};

const PATCH_SIZE: usize = 8;
const MAX_AUDIO_BINS: usize = 4;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum SeModality {
    Video,
    Audio,
    Audiovisual,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AudioChunkMetadata {
    pub sample_rate_hz: u32,
    pub channel_count: u16,
    pub frequency_bins: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeInputPayload {
    pub frame_id: u64,
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub source_tag: u16,
    pub modality: SeModality,
    pub buffer: Vec<u8>,
    pub audio: Option<AudioChunkMetadata>,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
struct PatchStats {
    mean_luma: f32,
    var_luma: f32,
    grad_mag: f32,
}

/// Represents the Extroverted Sensing (Se) module.
/// Acts as the direct representation of all patterns connected together.
/// It retrieves embeddings through hexes and keeps track of the causal bonds
/// established by Ni and Ne, containing all the hexes with associated embeddings
/// that overlap or intertwine or triangulate.
#[derive(Clone, Serialize, Deserialize)]
pub struct SeHub {
    pub hot_buffer: VecDeque<Vec<Hex>>, // LRU Buffer of recently ingested sensory inputs
    pub max_buffer_size: usize,

    // Primary memory index: contextual key -> stored patterns.
    pub memory_index: HashMap<MemoryKey, Vec<StoredPattern>>,
    // Secondary index: structural hash -> list of contextual keys.
    pub structural_index: HashMap<u64, Vec<MemoryKey>>,
    // Compatibility view for existing callers that still recall by structural hash.
    pub hash_recall_cache: HashMap<u64, Vec<(Hex, Vec<usize>)>>,
    // Backward-compatible legacy payload from older serialized SeHub states.
    #[serde(default)]
    pub legacy_hash_only: HashMap<u64, Vec<(Hex, Vec<usize>)>>,
    // Memory database mapping Hex signatures to Global SNN Neuron IDs
    pub hex_to_neurons: HashMap<u64, Vec<(Hex, Vec<usize>)>>,
    // Reverse index mapping global neuron IDs back to their corresponding Hex representation
    pub neuron_to_hex: HashMap<usize, Hex>,
    prev_patch_stats: Vec<PatchStats>,
    pub post_encoder_normalizer: Normalizer,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryKey {
    pub structural_hash: u64,
    pub temporal_bucket: u64,
    pub source: PatternSource,
    pub salience_class: SalienceClass,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
pub enum PatternSource {
    Unknown,
    Text,
    Audio,
    Vision,
    Replay,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, Serialize, Deserialize)]
pub enum SalienceClass {
    Low,
    Medium,
    High,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PatternMetadata {
    pub confidence: f32,
    pub novelty: f32,
}

impl Default for PatternMetadata {
    fn default() -> Self {
        Self {
            confidence: 0.5,
            novelty: 0.5,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredPattern {
    pub hex: Hex,
    pub neurons: Vec<usize>,
    pub metadata: PatternMetadata,
}

#[derive(Clone, Debug)]
pub struct RankedPattern {
    pub context_score: f32,
    pub entry: StoredPattern,
}

impl SeHub {
    pub fn new() -> Self {
        Self {
            hot_buffer: VecDeque::new(),
            max_buffer_size: 10,
            memory_index: HashMap::new(),
            structural_index: HashMap::new(),
            hash_recall_cache: HashMap::new(),
            legacy_hash_only: HashMap::new(),
            hex_to_neurons: HashMap::new(),
            neuron_to_hex: HashMap::new(),
            prev_patch_stats: Vec::new(),
            post_encoder_normalizer: Normalizer::running(4, -3.0, 3.0, false, 1),
        }
    }

    /// Stores the transmuted hexes into the fast-recall Hot Storage buffer.
    pub fn push_to_hot_storage(&mut self, hexes: Vec<Hex>) {
        if self.hot_buffer.len() >= self.max_buffer_size {
            self.hot_buffer.pop_front();
        }
        self.hot_buffer.push_back(hexes);
    }

    /// Stores a new pattern by linking Hex signatures to their dynamically allocated global neurons.
    /// This was previously the responsibility of SiHub.
    pub fn store(&mut self, object_hash: u64, pattern: Vec<(Hex, Vec<usize>)>) {
        self.migrate_legacy_entries();
        let key = MemoryKey {
            structural_hash: object_hash,
            temporal_bucket: 0,
            source: PatternSource::Unknown,
            salience_class: classify_salience(&pattern),
        };
        self.store_with_context(key, pattern, PatternMetadata::default());
    }

    pub fn store_with_context(
        &mut self,
        key: MemoryKey,
        pattern: Vec<(Hex, Vec<usize>)>,
        metadata: PatternMetadata,
    ) {
        self.migrate_legacy_entries();
        let entries: Vec<StoredPattern> = pattern
            .iter()
            .cloned()
            .map(|(hex, neurons)| StoredPattern {
                hex,
                neurons,
                metadata: metadata.clone(),
            })
            .collect();

        let hash = key.structural_hash;
        self.memory_index.insert(key.clone(), entries.clone());
        let keys = self.structural_index.entry(hash).or_default();
        if !keys.contains(&key) {
            keys.push(key);
        }
        self.hash_recall_cache.insert(
            hash,
            entries
                .iter()
                .map(|entry| (entry.hex.clone(), entry.neurons.clone()))
                .collect(),
        );

        for entry in entries {
            for &neuron_id in &entry.neurons {
                self.neuron_to_hex.insert(neuron_id, entry.hex.clone());
            }
        }
    }

    pub fn store_guarded(
        &mut self,
        key: MemoryKey,
        pattern: Vec<(Hex, Vec<usize>)>,
        metadata: PatternMetadata,
        mode: CommitMode,
        budget: &mut GrowthBudget,
    ) -> bool {
        if mode != CommitMode::Learn {
            return false;
        }
        if budget.new_memories >= budget.max_new_memories_per_ingest
            || budget.new_memories >= budget.max_new_memories_global
        {
            return false;
        }
        budget.new_memories += 1;
        self.store_with_context(key, pattern, metadata);
        true
    }

    /// Retrieves the list of globally allocated neurons for a given object hash.
    pub fn recall(&mut self, object_hash: u64) -> Option<&Vec<(Hex, Vec<usize>)>> {
        self.migrate_legacy_entries();
        self.hash_recall_cache.get(&object_hash)
    }

    /// Evaluates how well the incoming hexes link up with existing knowledge in SeHub.
    /// Returns a score representing the number of strong overlaps with stored memories.
    /// A strong overlap is defined by a cosine similarity >= 0.74.
    pub fn evaluate_understanding(&self, incoming_hexes: &[Hex]) -> f32 {
        let mut score = 0.0;

        for incoming in incoming_hexes {
            let v1 = &incoming.embedding.values;
            if v1.is_empty() {
                continue;
            }

            for ranked in self.ranked_candidates_for(incoming) {
                let v2 = &ranked.entry.hex.embedding.values;
                if v2.is_empty() {
                    continue;
                }

                let len = v1.len().max(v2.len());
                let mut dot_product = 0.0;
                let mut norm1 = 0.0;
                let mut norm2 = 0.0;

                for i in 0..len {
                    let val1 = v1.get(i).copied().unwrap_or(0.0);
                    let val2 = v2.get(i).copied().unwrap_or(0.0);

                    dot_product += val1 * val2;
                    norm1 += val1 * val1;
                    norm2 += val2 * val2;
                }

                let similarity = if norm1 > 0.0 && norm2 > 0.0 {
                    dot_product / (norm1.sqrt() * norm2.sqrt())
                } else {
                    0.0
                };

                if similarity >= 0.66 {
                    score += ranked.context_score.max(0.1);
                    break;
                }
            }
        }

        score
    }

    pub fn ranked_candidates_for(&self, incoming: &Hex) -> Vec<RankedPattern> {
        self.ranked_candidates_for_filtered(incoming, |_| true)
    }

    pub fn ranked_candidates_for_excluding_hash(
        &self,
        incoming: &Hex,
        excluded_structural_hash: u64,
    ) -> Vec<RankedPattern> {
        self.ranked_candidates_for_filtered(incoming, |key| {
            key.structural_hash != excluded_structural_hash
        })
    }

    fn ranked_candidates_for_filtered<F>(&self, incoming: &Hex, mut predicate: F) -> Vec<RankedPattern>
    where
        F: FnMut(&MemoryKey) -> bool,
    {
        let probe_salience = classify_salience(&[(incoming.clone(), Vec::new())]);

        let mut ranked = Vec::new();
        for (key, entries) in &self.memory_index {
            if !predicate(key) {
                continue;
            }
            let context_score = context_match_score(key, &probe_salience);
            for entry in entries {
                ranked.push(RankedPattern {
                    context_score,
                    entry: entry.clone(),
                });
            }
        }
        for patterns in self.legacy_hash_only.values() {
            for (hex, neurons) in patterns {
                ranked.push(RankedPattern {
                    context_score: 0.7,
                    entry: StoredPattern {
                        hex: hex.clone(),
                        neurons: neurons.clone(),
                        metadata: PatternMetadata::default(),
                    },
                });
            }
        }

        ranked.sort_by(|a, b| {
            b.context_score
                .partial_cmp(&a.context_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.entry
                        .metadata
                        .confidence
                        .partial_cmp(&a.entry.metadata.confidence)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| {
                    a.entry
                        .metadata
                        .novelty
                        .partial_cmp(&b.entry.metadata.novelty)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });
        ranked
    }

    pub fn migrate_legacy_entries(&mut self) {
        if self.legacy_hash_only.is_empty() {
            return;
        }

        let legacy_entries = std::mem::take(&mut self.legacy_hash_only);
        for (hash, patterns) in legacy_entries {
            let key = MemoryKey {
                structural_hash: hash,
                temporal_bucket: 0,
                source: PatternSource::Unknown,
                salience_class: classify_salience(&patterns),
            };
            self.store_with_context(key, patterns, PatternMetadata::default());
        }
    }

    /// Transmutes a raw media buffer (audio/video bytes) into generalized "hex" arrays.
    /// Maps 1D byte array into a 2D hex grid layout, chunking bytes to form meaning (embeddings).
    pub fn transmute_to_hexes(&mut self, buffer: &[u8]) -> Vec<Hex> {
        let payload = SeInputPayload {
            frame_id: 0,
            width: PATCH_SIZE,
            height: buffer.len().div_ceil(PATCH_SIZE),
            channels: 1,
            source_tag: 0,
            modality: SeModality::Video,
            buffer: buffer.to_vec(),
            audio: None,
        };
        self.transmute_payload_to_hexes(&payload)
    }

    pub fn transmute_payload_to_hexes(&mut self, payload: &SeInputPayload) -> Vec<Hex> {
        let mut hexes = Vec::new();
        let channels = payload.channels.max(1);
        let frame_stride = payload.width.saturating_mul(channels);
        if payload.width == 0
            || payload.height == 0
            || payload.buffer.is_empty()
            || frame_stride == 0
        {
            return hexes;
        }

        let patch_cols = payload.width.div_ceil(PATCH_SIZE);
        let patch_rows = payload.height.div_ceil(PATCH_SIZE);
        let mut current_stats = Vec::with_capacity(patch_cols * patch_rows);

        for patch_y in 0..patch_rows {
            for patch_x in 0..patch_cols {
                let patch_index = patch_y * patch_cols + patch_x;
                let row = patch_y as i32;
                let col = patch_x as i32;
                let q = col - (row - (row & 1)) / 2;
                let r = row;
                let s = -q - r;

                let x0 = patch_x * PATCH_SIZE;
                let y0 = patch_y * PATCH_SIZE;
                let x1 = ((patch_x + 1) * PATCH_SIZE).min(payload.width);
                let y1 = ((patch_y + 1) * PATCH_SIZE).min(payload.height);

                let mut channel_sums = vec![0.0f32; channels];
                let mut channel_sq_sums = vec![0.0f32; channels];
                let mut luma_values = Vec::with_capacity((x1 - x0) * (y1 - y0));
                let mut grad_total = 0.0f32;
                let mut pixel_count = 0usize;

                for y in y0..y1 {
                    for x in x0..x1 {
                        let base = y.saturating_mul(frame_stride) + x.saturating_mul(channels);
                        if base + channels > payload.buffer.len() {
                            continue;
                        }

                        let mut luma = 0.0f32;
                        for c in 0..channels {
                            let v = payload.buffer[base + c] as f32 / 255.0;
                            channel_sums[c] += v;
                            channel_sq_sums[c] += v * v;
                            luma += v;
                        }
                        luma /= channels as f32;
                        luma_values.push(luma);
                        pixel_count += 1;

                        if x + 1 < x1 {
                            let right_base =
                                y.saturating_mul(frame_stride) + (x + 1).saturating_mul(channels);
                            if right_base + channels <= payload.buffer.len() {
                                let mut right_luma = 0.0f32;
                                for c in 0..channels {
                                    right_luma += payload.buffer[right_base + c] as f32 / 255.0;
                                }
                                right_luma /= channels as f32;
                                grad_total += (right_luma - luma).abs();
                            }
                        }
                        if y + 1 < y1 {
                            let down_base =
                                (y + 1).saturating_mul(frame_stride) + x.saturating_mul(channels);
                            if down_base + channels <= payload.buffer.len() {
                                let mut down_luma = 0.0f32;
                                for c in 0..channels {
                                    down_luma += payload.buffer[down_base + c] as f32 / 255.0;
                                }
                                down_luma /= channels as f32;
                                grad_total += (down_luma - luma).abs();
                            }
                        }
                    }
                }

                if pixel_count == 0 {
                    continue;
                }

                let pixel_count_f = pixel_count as f32;
                let mean_luma = luma_values.iter().sum::<f32>() / pixel_count_f;
                let var_luma = luma_values
                    .iter()
                    .map(|v| {
                        let d = *v - mean_luma;
                        d * d
                    })
                    .sum::<f32>()
                    / pixel_count_f;
                let grad_mag = (grad_total / pixel_count_f).min(1.0);

                let prev = self
                    .prev_patch_stats
                    .get(patch_index)
                    .cloned()
                    .unwrap_or_default();
                let delta_mean = (mean_luma - prev.mean_luma).abs();
                let delta_var = (var_luma - prev.var_luma).abs();
                let delta_grad = (grad_mag - prev.grad_mag).abs();

                let mut embedding_values = Vec::with_capacity(channels * 2 + 14);
                for c in 0..channels {
                    embedding_values.push(channel_sums[c] / pixel_count_f);
                }
                for c in 0..channels {
                    let mean = channel_sums[c] / pixel_count_f;
                    let var = (channel_sq_sums[c] / pixel_count_f) - (mean * mean);
                    embedding_values.push(var.max(0.0).min(1.0));
                }

                embedding_values.push(grad_mag);
                embedding_values.push(mean_luma);
                embedding_values.push(var_luma.min(1.0));
                embedding_values.push((payload.frame_id as f32 / 1_000_000.0).min(1.0));
                embedding_values.push(delta_mean.min(1.0));
                embedding_values.push(delta_var.min(1.0));
                embedding_values.push(delta_grad.min(1.0));

                if let Some(audio) = &payload.audio {
                    for i in 0..MAX_AUDIO_BINS {
                        embedding_values.push(
                            audio
                                .frequency_bins
                                .get(i)
                                .copied()
                                .unwrap_or(0.0)
                                .max(0.0)
                                .min(1.0),
                        );
                    }
                } else {
                    embedding_values.extend([0.0; MAX_AUDIO_BINS]);
                }

                let modality_code = match payload.modality {
                    SeModality::Video => 0.0,
                    SeModality::Audio => 0.5,
                    SeModality::Audiovisual => 1.0,
                };
                embedding_values.push(modality_code);
                embedding_values.push((payload.source_tag as f32 / u16::MAX as f32).min(1.0));
                embedding_values.push(matches!(
                    payload.modality,
                    SeModality::Audio | SeModality::Audiovisual
                ) as u8 as f32);
                embedding_values.push(matches!(
                    payload.modality,
                    SeModality::Video | SeModality::Audiovisual
                ) as u8 as f32);

                let salience =
                    ((0.7 * grad_mag) + (0.3 * (delta_mean + delta_grad).min(1.0))).min(1.0);
                let activation = salience * 100.0;

                current_stats.push(PatchStats {
                    mean_luma,
                    var_luma,
                    grad_mag,
                });

                hexes.push(Hex::new(
                    q,
                    r,
                    s,
                    activation,
                    Embedding::new(embedding_values),
                ));
            }
        }
        self.prev_patch_stats = current_stats;
        hexes
    }
}

fn classify_salience(pattern: &[(Hex, Vec<usize>)]) -> SalienceClass {
    if pattern.is_empty() {
        return SalienceClass::Low;
    }

    let avg_activation =
        pattern.iter().map(|(hex, _)| hex.activation).sum::<f32>() / pattern.len() as f32;

    if avg_activation >= 7.0 {
        SalienceClass::High
    } else if avg_activation >= 3.0 {
        SalienceClass::Medium
    } else {
        SalienceClass::Low
    }
}

fn context_match_score(key: &MemoryKey, incoming_salience: &SalienceClass) -> f32 {
    let salience_score = if &key.salience_class == incoming_salience {
        1.0
    } else {
        0.6
    };
    let source_score = if matches!(key.source, PatternSource::Unknown) {
        0.75
    } else {
        1.0
    };
    let temporal_score = if key.temporal_bucket == 0 { 1.0 } else { 0.9 };
    salience_score * source_score * temporal_score
}
