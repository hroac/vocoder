use mini_snn::{Embedding, Hex, Normalizer};
use std::collections::HashMap;

use crate::commit::{CommitMode, GrowthBudget};
use crate::se::{MemoryKey, PatternMetadata, PatternSource, SalienceClass, SeHub};
use serde::{Deserialize, Serialize};

/// Introverted Sensing (Si)
/// Acts as the episodizer/reducer that maintains a hashtable of hex signatures
/// to compare one-to-many. It implements Venn diagram-style overlap logic (66/33).
#[derive(Clone, Serialize, Deserialize)]
pub struct SiHub {
    // Map from a hex signature (hash/id) to track known embeddings
    pub signature_table: HashMap<u64, ()>,
    pub pre_similarity_normalizer: Normalizer,
    pub candidates: HashMap<u64, u8>,
}

impl SiHub {
    pub fn new() -> Self {
        Self {
            signature_table: HashMap::new(),
            pre_similarity_normalizer: Normalizer::running(4, -3.0, 3.0, true, 3),
            candidates: HashMap::new(),
        }
    }

    /// Generates a pseudo-hash signature for a Hex.
    pub fn hex_signature(hex: &Hex) -> u64 {
        // We use its coordinates and quantize its embedding.
        // We explicitly omit raw activation to guarantee stable identity.
        let mut hash = 0u64;
        hash ^= (hex.q as u64) & 0xFFFFFFFF;
        hash ^= ((hex.r as u64) & 0xFFFFFFFF) << 16;
        hash ^= ((hex.s as u64) & 0xFFFFFFFF) << 32;

        let mut emb_hash = 0u64;
        for (i, val) in hex.embedding.values.iter().enumerate() {
            let quantized = (val * 100.0).round() as i32;
            emb_hash ^= (quantized as u64).wrapping_shl((i % 4) as u32 * 16);
        }
        hash ^= emb_hash;

        hash
    }

    /// Compares an incoming embedding vs stored embeddings in SeHub using Venn-diagram overlap.
    /// If an incoming embedding overlaps more than 66% with a stored one, they are combined,
    /// a new embedding/hex is created, stored in SeHub, and added to the signature hashtable.
    pub fn episodize(&mut self, incoming_hexes: &[Hex], se_hub: &mut SeHub, mode: CommitMode, mut budget: Option<&mut GrowthBudget>) -> Vec<Hex> {
        se_hub.migrate_legacy_entries();
        let mut new_hexes = Vec::new();
        let mut to_store: Vec<(MemoryKey, Vec<(Hex, Vec<usize>)>, PatternMetadata)> = Vec::new();

        for incoming in incoming_hexes {
            let mut matched = false;
            // Rank context first, then apply embedding similarity within ranked order.
            for ranked in se_hub.ranked_candidates_for(incoming) {
                if let Some((combined, similarity)) =
                    self.compare_and_combine(incoming, &ranked.entry.hex)
                {
                    // Overlap > 66% found. Combine them.
                    new_hexes.push(combined.clone());
                    matched = true;

                    let sig = Self::hex_signature(&combined);
                    self.signature_table.insert(sig, ());
                    let salience = if combined.activation >= 7.0 {
                        SalienceClass::High
                    } else if combined.activation >= 3.0 {
                        SalienceClass::Medium
                    } else {
                        SalienceClass::Low
                    };
                    let key = MemoryKey {
                        structural_hash: sig,
                        temporal_bucket: 0,
                        source: PatternSource::Unknown,
                        salience_class: salience,
                    };
                    let metadata = PatternMetadata {
                        confidence: similarity.clamp(0.0, 1.0),
                        novelty: (1.0 - similarity).clamp(0.0, 1.0),
                    };

                    // Queue to store back in SeHub (without neurons yet, since they are episodic abstractions)
                if mode == CommitMode::Learn {
                    to_store.push((
                        key,
                        vec![(combined, ranked.entry.neurons.clone())],
                        metadata,
                    ));
                }

                    break; // Only combine with the first match for simplicity
                }

                if matched {
                    break;
                }
            }

            if !matched {
                // If no overlap > 66% was found, add to signature table and return as is
                let sig = Self::hex_signature(incoming);
                self.signature_table.insert(sig, ());
                // Candidate-only on first sighting; only store after recurrence.
                let salience = if incoming.activation >= 7.0 {
                    SalienceClass::High
                } else if incoming.activation >= 3.0 {
                    SalienceClass::Medium
                } else {
                    SalienceClass::Low
                };
                let key = MemoryKey {
                    structural_hash: sig,
                    temporal_bucket: 0,
                    source: PatternSource::Unknown,
                    salience_class: salience,
                };
                let seen = self.candidates.entry(sig).or_insert(0);
                *seen = seen.saturating_add(1);
                if *seen >= 2 && mode == CommitMode::Learn {
                    to_store.push((
                        key,
                        vec![(incoming.clone(), Vec::new())],
                        PatternMetadata {
                            confidence: 0.6,
                            novelty: 0.8,
                        },
                    ));
                }
                new_hexes.push(incoming.clone());
            }
        }

        for (key, patterns, metadata) in to_store {
            if let Some(b) = budget.as_deref_mut() {
                let _ = se_hub.store_guarded(key, patterns, metadata, mode, b);
            }
        }

        new_hexes
    }

    /// Evaluates if two hexes overlap using Cosine Similarity on their embeddings.
    /// Returns Some(combined_hex) if similarity is > 0.66, None otherwise.
    fn compare_and_combine(&self, h1: &Hex, h2: &Hex) -> Option<(Hex, f32)> {
        let mut normalizer = self.pre_similarity_normalizer.clone();
        let v1 = normalizer.normalize_values(&h1.embedding.values);
        let v2 = normalizer.normalize_values(&h2.embedding.values);

        if v1.is_empty() || v2.is_empty() {
            return None;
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

        if similarity >= 0.80 {
            // Combine embeddings by averaging them
            let mut combined_values = Vec::with_capacity(len);
            for i in 0..len {
                let val1 = v1.get(i).copied().unwrap_or(0.0);
                let val2 = v2.get(i).copied().unwrap_or(0.0);
                combined_values.push((val1 + val2) / 2.0);
            }

            let combined_hex = Hex::new(
                (h1.q + h2.q) / 2,
                (h1.r + h2.r) / 2,
                (h1.s + h2.s) / 2,
                (h1.activation + h2.activation) / 2.0,
                Embedding::with_version(
                    combined_values,
                    self.pre_similarity_normalizer.version_tag,
                ),
            );

            Some((combined_hex, similarity))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_input_stabilizes_growth() {
        let mut si = SiHub::new();
        let mut se = SeHub::new();
        let mut budget = GrowthBudget::conservative();
        let h = Hex::new(0, 0, 0, 1.0, Embedding::new(vec![0.1, 0.2, 0.3, 0.4]));

        let _ = si.episodize(&[h.clone()], &mut se, CommitMode::Learn, Some(&mut budget));
        let first = se.memory_index.len();
        let _ = si.episodize(&[h.clone()], &mut se, CommitMode::Learn, Some(&mut budget));
        let second = se.memory_index.len();
        let _ = si.episodize(&[h], &mut se, CommitMode::ReadOnly, Some(&mut budget));
        let third = se.memory_index.len();

        assert!(first <= second);
        assert_eq!(second, third);
    }
}
