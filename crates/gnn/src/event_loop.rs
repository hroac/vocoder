use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio::task;

use mini_ann::GlobalAnn;
use mini_ann::GlobalModulator;
use mini_regions::{
    AudioChunkMetadata, BrocaHub, FeHub, FiHub, NeHub, NiHub, SeHub, SeInputPayload, SeModality,
    SiHub, TeHub, TiHub, WernickeHub,
};
use mini_snn::{hash_hexes, Hex, Hub, HubConfig};

pub const AUDIO_NULL_MARKER: f32 = -1.0;
const VIDEO_Q_OFFSET: i32 = -128;
const AUDIO_Q_OFFSET: i32 = 128;
const VIDEO_EMBED_PREFIX: f32 = 1.0;
const AUDIO_EMBED_PREFIX: f32 = 2.0;

#[derive(Clone, Debug)]
pub struct IngestPacket {
    pub timestamp_ms: u64,
    pub video_features: Vec<f32>,
    pub audio_features: Vec<f32>,
    pub video_source_id: String,
    pub audio_source_id: String,
}

#[derive(Clone, Debug)]
pub enum EventType {
    AxonArrival {
        external_currents: Vec<f32>,
    },
    SelfTth {
        active_hexes: Vec<Hex>,
    },
    SlowTick {
        judgement_currents: Vec<f32>,
        judged_hexes: Vec<Hex>,
        hash: u64,
    },
    LanguageReconstruction {
        original_hexes: Vec<Hex>,
        reconstructed_hexes: Vec<Hex>,
    },
    Projection {
        active_hexes: Vec<Hex>,
        depth: usize,
    },
}

#[derive(Default, Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Metrics {
    pub total_spikes: usize,
    pub semantic_scores_window_all: Vec<f32>,
    pub semantic_scores_window_video_only: Vec<f32>,
    pub semantic_scores_window_audio_only: Vec<f32>,
    pub semantic_scores_window_audiovisual: Vec<f32>,
    pub semantic_score_hist_all: [usize; 10],
    pub semantic_score_hist_video_only: [usize; 10],
    pub semantic_score_hist_audio_only: [usize; 10],
    pub semantic_score_hist_audiovisual: [usize; 10],
    pub semantic_self_match_excluded_count: usize,
    pub semantic_self_match_included_count: usize,
    pub active_neurons: usize,
    pub max_queue_depth: usize,
    pub memory_hits: usize,
    pub exact_hash_hits: usize,
    pub semantic_hits: usize,
    pub semantic_low_confidence_hits: usize,
    pub semantic_medium_confidence_hits: usize,
    pub semantic_high_confidence_hits: usize,
    pub recent_novel_similarity_scores: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SemanticRecallChannels {
    novel_similarity: f32,
    familiarity_similarity: f32,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct GnnState {
    pub se_hub: SeHub,
    pub ni_hub: NiHub,
    pub ne_hub: NeHub,
    pub ti_hub: TiHub,
    pub fi_hub: FiHub,
    pub si_hub: SiHub,
    pub te_hub: TeHub,
    pub fe_hub: FeHub,
    pub wernicke_hub: WernickeHub,
    pub broca_hub: BrocaHub,
    pub global_ann: mini_ann::GlobalAnn,
    pub global_hub: Hub,
    pub metrics: Metrics,
}

#[derive(Copy, Clone)]
enum SemanticModalityWindow {
    VideoOnly,
    AudioOnly,
    Audiovisual,
}

pub struct Gnn {
    pub se_hub: Arc<Mutex<SeHub>>,
    pub ni_hub: Arc<Mutex<NiHub>>,
    pub ne_hub: Arc<Mutex<NeHub>>,
    pub ti_hub: Arc<Mutex<TiHub>>,
    pub fi_hub: Arc<Mutex<FiHub>>,
    pub si_hub: Arc<Mutex<SiHub>>,
    pub te_hub: Arc<Mutex<TeHub>>,
    pub fe_hub: Arc<Mutex<FeHub>>,
    pub wernicke_hub: Arc<Mutex<WernickeHub>>,
    pub broca_hub: Arc<Mutex<BrocaHub>>,
    pub global_ann: Arc<Mutex<GlobalAnn>>,
    pub global_hub: Arc<Mutex<Hub>>,
    pub metrics: Arc<Mutex<Metrics>>,
}

impl Gnn {
    const SEMANTIC_RECALL_THRESHOLD: f32 = 0.55;

    fn cosine_similarity(v1: &[f32], v2: &[f32]) -> f32 {
        let len = v1.len().max(v2.len());
        if len == 0 {
            return 0.0;
        }

        let mut dot_product = 0.0;
        let mut norm1 = 0.0;
        let mut norm2 = 0.0;

        for i in 0..len {
            let a = v1.get(i).copied().unwrap_or(0.0);
            let b = v2.get(i).copied().unwrap_or(0.0);
            dot_product += a * b;
            norm1 += a * a;
            norm2 += b * b;
        }

        if norm1 > 0.0 && norm2 > 0.0 {
            dot_product / (norm1.sqrt() * norm2.sqrt())
        } else {
            0.0
        }
    }

    fn classify_modality_window(active_hexes: &[Hex]) -> SemanticModalityWindow {
        let has_video = active_hexes
            .iter()
            .any(|hex| hex.embedding.values.first().copied() == Some(VIDEO_EMBED_PREFIX));
        let has_audio = active_hexes
            .iter()
            .any(|hex| hex.embedding.values.first().copied() == Some(AUDIO_EMBED_PREFIX));

        match (has_video, has_audio) {
            (true, true) => SemanticModalityWindow::Audiovisual,
            (false, true) => SemanticModalityWindow::AudioOnly,
            _ => SemanticModalityWindow::VideoOnly,
        }
    }

    fn semantic_recall_score(se: &SeHub, active_hexes: &[Hex], excluded_structural_hash: u64) -> SemanticRecallChannels {
        if active_hexes.is_empty() {
            return SemanticRecallChannels { novel_similarity: 0.0, familiarity_similarity: 0.0 };
        }

        let understanding = se.evaluate_understanding(active_hexes);
        let normalized_understanding = understanding / active_hexes.len() as f32;

        let familiar_top_similarity_sum: f32 = active_hexes
            .iter()
            .map(|incoming| {
                se.ranked_candidates_for(incoming)
                    .into_iter()
                    .filter(|candidate| {
                        candidate.entry.hex != *incoming
                    })
                    .map(|candidate| {
                        Self::cosine_similarity(
                            &incoming.embedding.values,
                            &candidate.entry.hex.embedding.values,
                        )
                    })
                    .fold(0.0, f32::max)
            })
            .sum();
        let familiar_avg_top_similarity = familiar_top_similarity_sum / active_hexes.len() as f32;

        let novel_top_similarity_sum: f32 = active_hexes
            .iter()
            .map(|incoming| {
                se.ranked_candidates_for_excluding_hash(incoming, excluded_structural_hash)
                    .into_iter()
                    .map(|candidate| {
                        Self::cosine_similarity(
                            &incoming.embedding.values,
                            &candidate.entry.hex.embedding.values,
                        )
                    })
                    .fold(0.0, f32::max)
            })
            .sum();
        let novel_avg_top_similarity = novel_top_similarity_sum / active_hexes.len() as f32;

        SemanticRecallChannels {
            novel_similarity: normalized_understanding.max(novel_avg_top_similarity).clamp(0.0, 1.0),
            familiarity_similarity: normalized_understanding.max(familiar_avg_top_similarity).clamp(0.0, 1.0),
        }
    }

    fn percentile(sorted: &[f32], p: f32) -> f32 {
        if sorted.is_empty() {
            return 0.0;
        }
        let rank = ((sorted.len() - 1) as f32 * p).round() as usize;
        sorted[rank.min(sorted.len() - 1)]
    }

    fn record_semantic_confidence_bucket(metrics: &mut Metrics, novel_similarity: f32) {
        const RECENT_WINDOW: usize = 512;
        metrics.recent_novel_similarity_scores.push(novel_similarity);
        if metrics.recent_novel_similarity_scores.len() > RECENT_WINDOW {
            let overflow = metrics.recent_novel_similarity_scores.len() - RECENT_WINDOW;
            metrics.recent_novel_similarity_scores.drain(0..overflow);
        }

        let mut sorted = metrics.recent_novel_similarity_scores.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p80 = Self::percentile(&sorted, 0.80);
        let p95 = Self::percentile(&sorted, 0.95);

        if novel_similarity >= p95 {
            metrics.semantic_high_confidence_hits += 1;
        } else if novel_similarity >= p80 {
            metrics.semantic_medium_confidence_hits += 1;
        } else {
            metrics.semantic_low_confidence_hits += 1;
        }
    }

    fn record_semantic_score(metrics: &mut Metrics, score: f32, modality: SemanticModalityWindow) {
        let clamped = score.clamp(0.0, 1.0);
        let mut bin = (clamped * 10.0).floor() as usize;
        if bin >= 10 {
            bin = 9;
        }

        metrics.semantic_scores_window_all.push(clamped);
        metrics.semantic_score_hist_all[bin] += 1;

        match modality {
            SemanticModalityWindow::VideoOnly => {
                metrics.semantic_scores_window_video_only.push(clamped);
                metrics.semantic_score_hist_video_only[bin] += 1;
            }
            SemanticModalityWindow::AudioOnly => {
                metrics.semantic_scores_window_audio_only.push(clamped);
                metrics.semantic_score_hist_audio_only[bin] += 1;
            }
            SemanticModalityWindow::Audiovisual => {
                metrics.semantic_scores_window_audiovisual.push(clamped);
                metrics.semantic_score_hist_audiovisual[bin] += 1;
            }
        }
    }
    fn features_to_bytes(features: &[f32]) -> Vec<u8> {
        features
            .iter()
            .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect()
    }

    fn source_tag(source_id: &str) -> u16 {
        let hash = source_id.bytes().fold(0u32, |acc, byte| {
            acc.wrapping_mul(31).wrapping_add(byte as u32)
        });
        (hash & u16::MAX as u32) as u16
    }

    fn modality_hexes(
        &self,
        features: &[f32],
        q_offset: i32,
        embed_prefix: f32,
        width: usize,
        height: usize,
        modality: SeModality,
        source_tag: u16,
        audio: Option<AudioChunkMetadata>,
    ) -> Vec<Hex> {
        if features.is_empty() {
            return Vec::new();
        }

        let bytes = Self::features_to_bytes(features);
        let payload = SeInputPayload {
            frame_id: 0,
            width,
            height,
            channels: 1,
            source_tag,
            modality,
            buffer: bytes,
            audio,
        };
        let mut hexes = self
            .se_hub
            .lock()
            .unwrap()
            .transmute_payload_to_hexes(&payload);
        for hex in &mut hexes {
            hex.q += q_offset;
            hex.s = -hex.q - hex.r;
            let mut prefixed = Vec::with_capacity(hex.embedding.values.len() + 1);
            prefixed.push(embed_prefix);
            prefixed.extend_from_slice(&hex.embedding.values);
            hex.embedding.values = prefixed;
        }
        hexes
    }

    pub fn save_checkpoint(
        &self,
        path: &std::path::Path,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let state = GnnState {
            se_hub: self.se_hub.lock().unwrap().clone(),
            ni_hub: self.ni_hub.lock().unwrap().clone(),
            ne_hub: self.ne_hub.lock().unwrap().clone(),
            ti_hub: self.ti_hub.lock().unwrap().clone(),
            fi_hub: self.fi_hub.lock().unwrap().clone(),
            si_hub: self.si_hub.lock().unwrap().clone(),
            te_hub: self.te_hub.lock().unwrap().clone(),
            fe_hub: self.fe_hub.lock().unwrap().clone(),
            wernicke_hub: self.wernicke_hub.lock().unwrap().clone(),
            broca_hub: self.broca_hub.lock().unwrap().clone(),
            global_ann: self.global_ann.lock().unwrap().clone(),
            global_hub: self.global_hub.lock().unwrap().clone(),
            metrics: self.metrics.lock().unwrap().clone(),
        };

        let file = std::fs::File::create(path)?;
        let compressed_writer = zstd::stream::write::Encoder::new(file, 0)?.auto_finish();
        bincode::serialize_into(compressed_writer, &state)?;
        Ok(())
    }

    pub fn load_checkpoint(path: &std::path::Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = std::fs::File::open(path)?;
        let decompressed_reader = zstd::stream::read::Decoder::new(file)?;
        let state: GnnState = bincode::deserialize_from(decompressed_reader)?;

        Ok(Self {
            se_hub: Arc::new(Mutex::new(state.se_hub)),
            ni_hub: Arc::new(Mutex::new(state.ni_hub)),
            ne_hub: Arc::new(Mutex::new(state.ne_hub)),
            ti_hub: Arc::new(Mutex::new(state.ti_hub)),
            fi_hub: Arc::new(Mutex::new(state.fi_hub)),
            si_hub: Arc::new(Mutex::new(state.si_hub)),
            te_hub: Arc::new(Mutex::new(state.te_hub)),
            fe_hub: Arc::new(Mutex::new(state.fe_hub)),
            wernicke_hub: Arc::new(Mutex::new(state.wernicke_hub)),
            broca_hub: Arc::new(Mutex::new(state.broca_hub)),
            global_ann: Arc::new(Mutex::new(state.global_ann)),
            global_hub: Arc::new(Mutex::new(state.global_hub)),
            metrics: Arc::new(Mutex::new(state.metrics)),
        })
    }

    pub fn new() -> Self {
        let mut config = HubConfig::default();
        config.num_neurons = 256;

        Self {
            se_hub: Arc::new(Mutex::new(SeHub::new())),
            ni_hub: Arc::new(Mutex::new(NiHub::new(10))), // Assuming embedding dim 10
            ne_hub: Arc::new(Mutex::new(NeHub::new())),
            ti_hub: Arc::new(Mutex::new(TiHub::new())),
            fi_hub: Arc::new(Mutex::new(FiHub::new())),
            si_hub: Arc::new(Mutex::new(SiHub::new())),
            te_hub: Arc::new(Mutex::new(TeHub::new(config.num_neurons))),
            fe_hub: Arc::new(Mutex::new(FeHub::new(config.num_neurons))),
            wernicke_hub: Arc::new(Mutex::new(WernickeHub::new(config.num_neurons))),
            broca_hub: Arc::new(Mutex::new(BrocaHub::new(config.num_neurons))),
            global_ann: Arc::new(Mutex::new(GlobalAnn::new())),
            global_hub: Arc::new(Mutex::new(Hub::new(config.clone()))),
            metrics: Arc::new(Mutex::new(Metrics::default())),
        }
    }

    /// Specialized free flow processing execution loop that forces the full cognitive
    /// breakdown/correlation loop (Se > Ti/Fi > Si > Ne > Ti/Fi > Si > Te/Fe > Se).
    /// Used natively by the `--process` flag to turn short term memories into long term memories.
    pub async fn process_free_flow(&mut self, hexes: Vec<Hex>) {
        let _num_neurons = self.global_hub.lock().unwrap().config.num_neurons;

        let (tx, mut rx) = mpsc::unbounded_channel();
        let _ = tx.send(EventType::SelfTth {
            active_hexes: hexes.clone(),
        });

        let mut in_flight = 1;
        let mut event_count = 0;
        let max_events = 500; // allow a longer free flow sequence

        while let Ok(Some(event)) =
            tokio::time::timeout(std::time::Duration::from_millis(50), rx.recv()).await
        {
            in_flight -= 1;
            event_count += 1;

            if event_count > max_events || in_flight > 500 {
                break;
            }

            let task_tx = tx.clone();
            let gnn_se = Arc::clone(&self.se_hub);
            let gnn_ni = Arc::clone(&self.ni_hub);
            let gnn_ne = Arc::clone(&self.ne_hub);
            let gnn_ti = Arc::clone(&self.ti_hub);
            let gnn_fi = Arc::clone(&self.fi_hub);
            let gnn_si = Arc::clone(&self.si_hub);
            let gnn_te = Arc::clone(&self.te_hub);
            let gnn_fe = Arc::clone(&self.fe_hub);
            let gnn_wernicke = Arc::clone(&self.wernicke_hub);
            let _gnn_broca = Arc::clone(&self.broca_hub);
            let gnn_ann = Arc::clone(&self.global_ann);
            let gnn_global = Arc::clone(&self.global_hub);
            let gnn_metrics = Arc::clone(&self.metrics);
            let hexes_cloned = hexes.clone();

            task::spawn(async move {
                match event {
                    EventType::AxonArrival { external_currents } => {
                        // same behavior, just routing
                        let spiked_se;
                        let _num_neurons;
                        {
                            let mut global = gnn_global.lock().unwrap();
                            spiked_se = global.tick(&external_currents);
                            _num_neurons = global.config.num_neurons;
                            let mut metrics = gnn_metrics.lock().unwrap();
                            metrics.total_spikes += spiked_se.len();
                            metrics.active_neurons += spiked_se.len();
                        }

                        let mut active_hexes = Vec::new();
                        for &idx in &spiked_se {
                            if idx < hexes_cloned.len() {
                                active_hexes.push(hexes_cloned[idx].clone());
                            }
                        }

                        if !active_hexes.is_empty() {
                            let wernicke_hexes = gnn_wernicke
                                .lock()
                                .unwrap()
                                .process_embedding(&external_currents, &active_hexes);
                            let _ = task_tx.send(EventType::SelfTth {
                                active_hexes: wernicke_hexes,
                            });
                        }
                    }
                    EventType::SelfTth { active_hexes } => {
                        let _active_hexes_mapped: Vec<(Hex, Vec<usize>)> =
                            active_hexes.iter().map(|h| (h.clone(), vec![])).collect();
                        let num_neurons = gnn_global.lock().unwrap().config.num_neurons;

                        // FORCE FULL LOOP - Bypass `understanding_score` and `Ni` short circuits completely
                        // during free flow mode to rigorously establish topological relations via Ne/Ti/Fi/Si.

                        let mut judgement_currents = vec![0.0; num_neurons];
                        for (i, hex) in active_hexes.iter().enumerate() {
                            if i < judgement_currents.len() {
                                judgement_currents[i] = hex.activation;
                            }
                        }

                        let ti_mod = gnn_ti.lock().unwrap().evaluate(&judgement_currents);
                        let current_dopamine = gnn_global.lock().unwrap().neuromodulators.dopamine;
                        let fi_mod = gnn_fi
                            .lock()
                            .unwrap()
                            .evaluate(&judgement_currents, current_dopamine);

                        let combined_mod = 1.0 + (ti_mod * 0.1) + (fi_mod * 0.1);
                        GlobalModulator::apply(&mut gnn_ann.lock().unwrap().router, combined_mod);

                        // 1st Impression into Si
                        let si_impression_1 = gnn_si
                            .lock()
                            .unwrap()
                            .episodize(&active_hexes, &mut gnn_se.lock().unwrap(), mini_regions::CommitMode::Learn, None);

                        // Si > Ne
                        let si_mapped: Vec<(Hex, Vec<usize>)> =
                            si_impression_1.into_iter().map(|h| (h, vec![])).collect();
                        let ne_derived = {
                            let mut global = gnn_global.lock().unwrap();
                            let mut se = gnn_se.lock().unwrap();
                            gnn_ne
                                .lock()
                                .unwrap()
                                .breakdown(&si_mapped, &mut global, &mut se, mini_regions::CommitMode::ReadOnly, mini_regions::GrowthBudget::conservative())
                        };
                        let ne_hexes: Vec<Hex> = ne_derived.into_iter().map(|(h, _)| h).collect();

                        // Ne < Ti/Fi (balanced routing based on initial Se -> Ti/Fi weight)
                        let mut ne_judgement_currents = vec![0.0; num_neurons];
                        for (i, hex) in ne_hexes.iter().enumerate() {
                            if i < ne_judgement_currents.len() {
                                ne_judgement_currents[i] = hex.activation;
                            }
                        }

                        let (te_filtered, fe_filtered, _si_impression_2) = if ti_mod > fi_mod {
                            // Ti dominant -> Ne goes to Fi -> Si -> Te
                            let _fi_mod2 = gnn_fi
                                .lock()
                                .unwrap()
                                .evaluate(&ne_judgement_currents, current_dopamine);
                            let si_imp2 = gnn_si
                                .lock()
                                .unwrap()
                                .episodize(&ne_hexes, &mut gnn_se.lock().unwrap(), mini_regions::CommitMode::ReadOnly, None);
                            let te_filt = gnn_te
                                .lock()
                                .unwrap()
                                .filter_and_evaluate(&ne_judgement_currents, &si_imp2);
                            (te_filt, vec![], si_imp2)
                        } else {
                            // Fi dominant -> Ne goes to Ti -> Si -> Fe
                            let _ti_mod2 = gnn_ti.lock().unwrap().evaluate(&ne_judgement_currents);
                            let si_imp2 = gnn_si
                                .lock()
                                .unwrap()
                                .episodize(&ne_hexes, &mut gnn_se.lock().unwrap(), mini_regions::CommitMode::ReadOnly, None);
                            let fe_filt = gnn_fe
                                .lock()
                                .unwrap()
                                .filter_and_evaluate(&ne_judgement_currents, &si_imp2);
                            (vec![], fe_filt, si_imp2)
                        };

                        let mut combined_event = te_filtered.clone();
                        for f in &fe_filtered {
                            if !combined_event
                                .iter()
                                .any(|c| c.q == f.q && c.r == f.r && c.s == f.s)
                            {
                                combined_event.push(f.clone());
                            }
                        }

                        let mut has_causal_bonds = false;
                        if !combined_event.is_empty() {
                            let combined_mapped: Vec<(Hex, Vec<usize>)> =
                                combined_event.iter().map(|h| (h.clone(), vec![])).collect();
                            let (ni_recheck, causal) = {
                                let mut global = gnn_global.lock().unwrap();
                                let mut se = gnn_se.lock().unwrap();
                                let mut ni = gnn_ni.lock().unwrap();
                                let res = ni.triangulate(&combined_mapped, &mut global, &mut se, mini_regions::CommitMode::ReadOnly, mini_regions::GrowthBudget::conservative());
                                (res, !ni.causal_bonds.is_empty())
                            };
                            has_causal_bonds = causal;

                            if ni_recheck.coherent || ni_recheck.confidence > 0.8 {
                                let hash = hash_hexes(&combined_event);
                                let mapped: Vec<(Hex, Vec<usize>)> =
                                    combined_event.into_iter().map(|h| (h, vec![])).collect();
                                gnn_se.lock().unwrap().store(hash, mapped);
                            }
                        }

                        let hash = hash_hexes(&active_hexes);
                        {
                            let mut global = gnn_global.lock().unwrap();
                            let mut se = gnn_se.lock().unwrap();
                            let exact_recall_len = se.recall(hash).map(|retrieved| retrieved.len());
                            let semantic_score =
                                Self::semantic_recall_score(&se, &active_hexes, hash);
                            let semantic_score_with_self =
                                Self::semantic_recall_score(&se, &active_hexes, 0);
                            let modality_window = Self::classify_modality_window(&active_hexes);
                            let semantic_hit = semantic_score.novel_similarity >= Self::SEMANTIC_RECALL_THRESHOLD;
                            let exact_hit = exact_recall_len.is_some();

                            let mut metrics = gnn_metrics.lock().unwrap();
                            if exact_hit {
                                metrics.exact_hash_hits += 1;
                                metrics.memory_hits += 1;
                            }
                            if semantic_score != semantic_score_with_self {
                                metrics.semantic_self_match_excluded_count += 1;
                            } else {
                                metrics.semantic_self_match_included_count += 1;
                            }
                            Self::record_semantic_score(
                                &mut metrics,
                                semantic_score.novel_similarity,
                                modality_window,
                            );

                            if semantic_hit {
                                metrics.semantic_hits += 1;
                                Self::record_semantic_confidence_bucket(
                                    &mut metrics,
                                    semantic_score.novel_similarity,
                                );
                                if !exact_hit {
                                    metrics.memory_hits += 1;
                                }
                            }

                            if let Some(retrieved_len) = exact_recall_len {
                                if active_hexes.len() != retrieved_len {
                                    global.neuromodulators.dopamine += 0.1;
                                }
                            }
                        }

                        if has_causal_bonds {
                            let judged_hexes =
                                gnn_ann.lock().unwrap().router.dispatch(&active_hexes);
                            let _ = task_tx.send(EventType::Projection {
                                active_hexes: judged_hexes.clone(),
                                depth: 0,
                            });
                        }
                    }
                    EventType::LanguageReconstruction { .. } => {}
                    EventType::SlowTick { .. } => {}
                    EventType::Projection {
                        active_hexes,
                        depth,
                    } => {
                        if depth <= 3 {
                            let active_hexes_mapped: Vec<(Hex, Vec<usize>)> =
                                active_hexes.iter().map(|h| (h.clone(), vec![])).collect();
                            let projected_bonds = {
                                let mut global = gnn_global.lock().unwrap();
                                let mut se = gnn_se.lock().unwrap();
                                gnn_ni
                                    .lock()
                                    .unwrap()
                                    .triangulate(&active_hexes_mapped, &mut global, &mut se, mini_regions::CommitMode::ReadOnly, mini_regions::GrowthBudget::conservative())
                                    .latents
                            };

                            if !projected_bonds.is_empty() {
                                let projected_hexes: Vec<Hex> =
                                    projected_bonds.into_iter().map(|(h, _)| h).collect();
                                let _ = task_tx.send(EventType::Projection {
                                    active_hexes: projected_hexes.clone(),
                                    depth: depth + 1,
                                });
                                let _ = task_tx.send(EventType::SelfTth {
                                    active_hexes: projected_hexes,
                                });
                            }
                        }
                    }
                }
            });

            in_flight += tx.strong_count() - 1;
            if in_flight == 0 {
                break;
            }
        }
    }

    /// Event-driven chain reaction starting from sensory ingestion.
    /// Uses tokio MPSC channels to allow hubs to process events concurrently.
    pub async fn ingest(&mut self, packet: &IngestPacket) {
        let num_neurons = self.global_hub.lock().unwrap().config.num_neurons;
        let _timestamp_ms = packet.timestamp_ms;
        let video_source_tag = Self::source_tag(&packet.video_source_id);
        let audio_source_tag = Self::source_tag(&packet.audio_source_id);

        let mut hexes = self.modality_hexes(
            &packet.video_features,
            VIDEO_Q_OFFSET,
            VIDEO_EMBED_PREFIX,
            64,
            64,
            SeModality::Video,
            video_source_tag,
            None,
        );

        let sanitized_audio_bins: Vec<f32> = packet
            .audio_features
            .iter()
            .copied()
            .filter(|value| *value != AUDIO_NULL_MARKER)
            .collect();
        let audio_metadata = (!sanitized_audio_bins.is_empty()).then_some(AudioChunkMetadata {
            sample_rate_hz: 16_000,
            channel_count: 1,
            frequency_bins: sanitized_audio_bins,
        });

        let mut audio_hexes = self.modality_hexes(
            &packet.audio_features,
            AUDIO_Q_OFFSET,
            AUDIO_EMBED_PREFIX,
            packet.audio_features.len(),
            1,
            SeModality::Audio,
            audio_source_tag,
            audio_metadata,
        );
        hexes.append(&mut audio_hexes);

        let mut external_currents = vec![0.0; num_neurons];
        for (i, hex) in hexes.iter().enumerate() {
            if i < external_currents.len() {
                external_currents[i] = hex.activation;
            }
        }

        let (tx, mut rx) = mpsc::unbounded_channel();
        let _ = tx.send(EventType::AxonArrival { external_currents });

        let mut event_count = 0;
        let max_events = 100;

        let mut in_flight = 1;

        while let Ok(Some(event)) =
            tokio::time::timeout(std::time::Duration::from_millis(50), rx.recv()).await
        {
            in_flight -= 1;
            event_count += 1;

            if event_count > max_events || in_flight > 200 {
                break;
            }

            let task_tx = tx.clone();

            let gnn_se = Arc::clone(&self.se_hub);
            let gnn_ni = Arc::clone(&self.ni_hub);
            let gnn_ne = Arc::clone(&self.ne_hub);
            let gnn_ti = Arc::clone(&self.ti_hub);
            let gnn_fi = Arc::clone(&self.fi_hub);
            let gnn_si = Arc::clone(&self.si_hub);
            let gnn_te = Arc::clone(&self.te_hub);
            let gnn_fe = Arc::clone(&self.fe_hub);
            let gnn_wernicke = Arc::clone(&self.wernicke_hub);
            let gnn_broca = Arc::clone(&self.broca_hub);
            let gnn_ann = Arc::clone(&self.global_ann);
            let gnn_global = Arc::clone(&self.global_hub);
            let gnn_metrics = Arc::clone(&self.metrics);
            let hexes_cloned = hexes.clone();

            task::spawn(async move {
                match event {
                    EventType::AxonArrival { external_currents } => {
                        let spiked_se;
                        let num_neurons;
                        {
                            let mut global = gnn_global.lock().unwrap();
                            let mut current_spikes = Vec::new();
                            let mut ticks = 0;
                            // The Izhikevich model requires continuous current to spike,
                            // so we tick up to 10 times or until it spikes.
                            while current_spikes.is_empty() && ticks < 10 {
                                current_spikes.extend(global.tick(&external_currents));
                                ticks += 1;
                            }
                            spiked_se = current_spikes;
                            num_neurons = global.config.num_neurons;
                            let mut metrics = gnn_metrics.lock().unwrap();
                            metrics.total_spikes += spiked_se.len();
                            metrics.active_neurons += spiked_se.len();
                        }

                        let mut active_hexes = Vec::new();
                        for &idx in &spiked_se {
                            if idx < hexes_cloned.len() {
                                active_hexes.push(hexes_cloned[idx].clone());
                            }
                        }

                        if !active_hexes.is_empty() {
                            let wernicke_hexes = gnn_wernicke
                                .lock()
                                .unwrap()
                                .process_embedding(&external_currents, &active_hexes);
                            let _ = task_tx.send(EventType::SelfTth {
                                active_hexes: wernicke_hexes,
                            });

                            let next_currents = vec![0.0; num_neurons];
                            let _ = task_tx.send(EventType::AxonArrival {
                                external_currents: next_currents,
                            });
                        } else {
                            let _ = task_tx.send(EventType::SlowTick {
                                judgement_currents: vec![0.0; num_neurons],
                                judged_hexes: vec![],
                                hash: 0,
                            });
                        }
                    }
                    EventType::SelfTth { active_hexes } => {
                        let active_hexes_mapped: Vec<(Hex, Vec<usize>)> =
                            active_hexes.iter().map(|h| (h.clone(), vec![])).collect();
                        let num_neurons = gnn_global.lock().unwrap().config.num_neurons;

                        let understanding_score = {
                            let se = gnn_se.lock().unwrap();
                            se.evaluate_understanding(&active_hexes)
                        };

                        let high_understanding_threshold = (active_hexes.len() as f32) * 0.5; // If it links up with > 50%

                        let mut needs_full_loop = true;
                        let mut has_causal_bonds = false;

                        if understanding_score > high_understanding_threshold
                            && !active_hexes.is_empty()
                        {
                            // Try Ni directly since we have a good understanding
                            let (ni_confident, ni_latents, causal) = {
                                let mut global = gnn_global.lock().unwrap();
                                let mut se = gnn_se.lock().unwrap();
                                let mut ni = gnn_ni.lock().unwrap();
                                let result =
                                    ni.triangulate(&active_hexes_mapped, &mut global, &mut se, mini_regions::CommitMode::ReadOnly, mini_regions::GrowthBudget::conservative());
                                (
                                    result.coherent || result.confidence > 0.8,
                                    result.latents,
                                    !ni.causal_bonds.is_empty(),
                                )
                            };

                            has_causal_bonds = causal;

                            if ni_confident && causal {
                                // Confident causal bonds found, skip full loop
                                needs_full_loop = false;

                                let ni_hexes: Vec<Hex> =
                                    ni_latents.iter().map(|(h, _)| h.clone()).collect();
                                let mut judgement_currents = vec![0.0; num_neurons];
                                for (i, hex) in ni_hexes.iter().enumerate() {
                                    if i < judgement_currents.len() {
                                        judgement_currents[i] = hex.activation;
                                    }
                                }

                                let te_filtered = gnn_te
                                    .lock()
                                    .unwrap()
                                    .filter_and_evaluate(&judgement_currents, &ni_hexes);
                                let fe_filtered = gnn_fe
                                    .lock()
                                    .unwrap()
                                    .filter_and_evaluate(&judgement_currents, &ni_hexes);

                                let mut combined_event = te_filtered.clone();
                                for f in &fe_filtered {
                                    if !combined_event
                                        .iter()
                                        .any(|c| c.q == f.q && c.r == f.r && c.s == f.s)
                                    {
                                        combined_event.push(f.clone());
                                    }
                                }

                                if !combined_event.is_empty() {
                                    let hash = hash_hexes(&combined_event);
                                    let mapped: Vec<(Hex, Vec<usize>)> =
                                        combined_event.into_iter().map(|h| (h, vec![])).collect();
                                    gnn_se.lock().unwrap().store(hash, mapped);
                                }
                            }
                        }

                        if needs_full_loop {
                            // Full loop: Se > Ti/Fi = Si > Ne < Ti/Fi = Si < Te/Fe = Se -> Ni
                            let mut judgement_currents = vec![0.0; num_neurons];
                            for (i, hex) in active_hexes.iter().enumerate() {
                                if i < judgement_currents.len() {
                                    judgement_currents[i] = hex.activation;
                                }
                            }

                            let ti_mod = gnn_ti.lock().unwrap().evaluate(&judgement_currents);
                            let current_dopamine =
                                gnn_global.lock().unwrap().neuromodulators.dopamine;
                            let fi_mod = gnn_fi
                                .lock()
                                .unwrap()
                                .evaluate(&judgement_currents, current_dopamine);

                            let combined_mod = 1.0 + (ti_mod * 0.1) + (fi_mod * 0.1);
                            GlobalModulator::apply(
                                &mut gnn_ann.lock().unwrap().router,
                                combined_mod,
                            );

                            // 1st Impression into Si
                            let si_impression_1 = gnn_si
                                .lock()
                                .unwrap()
                                .episodize(&active_hexes, &mut gnn_se.lock().unwrap(), mini_regions::CommitMode::Learn, None);

                            // Si > Ne
                            let si_mapped: Vec<(Hex, Vec<usize>)> =
                                si_impression_1.into_iter().map(|h| (h, vec![])).collect();
                            let ne_derived = {
                                let mut global = gnn_global.lock().unwrap();
                                let mut se = gnn_se.lock().unwrap();
                                gnn_ne
                                    .lock()
                                    .unwrap()
                                    .breakdown(&si_mapped, &mut global, &mut se, mini_regions::CommitMode::ReadOnly, mini_regions::GrowthBudget::conservative())
                            };
                            let ne_hexes: Vec<Hex> =
                                ne_derived.into_iter().map(|(h, _)| h).collect();

                            // Ne < Ti/Fi (balanced routing based on initial Se -> Ti/Fi weight)
                            let mut ne_judgement_currents = vec![0.0; num_neurons];
                            for (i, hex) in ne_hexes.iter().enumerate() {
                                if i < ne_judgement_currents.len() {
                                    ne_judgement_currents[i] = hex.activation;
                                }
                            }

                            // To be balanced:
                            // If Se+Ti had more weight, Ne goes to Fi -> Si -> Te
                            // If Se+Fi had more weight, Ne goes to Ti -> Si -> Fe
                            let (te_filtered, fe_filtered, _si_impression_2) = if ti_mod > fi_mod {
                                // Ti was dominant -> Use Fi for Ne
                                let _fi_mod2 = gnn_fi
                                    .lock()
                                    .unwrap()
                                    .evaluate(&ne_judgement_currents, current_dopamine);
                                let si_imp2 = gnn_si
                                    .lock()
                                    .unwrap()
                                    .episodize(&ne_hexes, &mut gnn_se.lock().unwrap(), mini_regions::CommitMode::ReadOnly, None);
                                let te_filt = gnn_te
                                    .lock()
                                    .unwrap()
                                    .filter_and_evaluate(&ne_judgement_currents, &si_imp2);
                                (te_filt, vec![], si_imp2)
                            } else {
                                // Fi was dominant (or equal) -> Use Ti for Ne
                                let _ti_mod2 =
                                    gnn_ti.lock().unwrap().evaluate(&ne_judgement_currents);
                                let si_imp2 = gnn_si
                                    .lock()
                                    .unwrap()
                                    .episodize(&ne_hexes, &mut gnn_se.lock().unwrap(), mini_regions::CommitMode::ReadOnly, None);
                                let fe_filt = gnn_fe
                                    .lock()
                                    .unwrap()
                                    .filter_and_evaluate(&ne_judgement_currents, &si_imp2);
                                (vec![], fe_filt, si_imp2)
                            };

                            let mut combined_event = te_filtered.clone();
                            for f in &fe_filtered {
                                if !combined_event
                                    .iter()
                                    .any(|c| c.q == f.q && c.r == f.r && c.s == f.s)
                                {
                                    combined_event.push(f.clone());
                                }
                            }

                            // Event goes to Se -> Ni check
                            if !combined_event.is_empty() {
                                let combined_mapped: Vec<(Hex, Vec<usize>)> =
                                    combined_event.iter().map(|h| (h.clone(), vec![])).collect();
                                let (ni_recheck, causal) = {
                                    let mut global = gnn_global.lock().unwrap();
                                    let mut se = gnn_se.lock().unwrap();
                                    let mut ni = gnn_ni.lock().unwrap();
                                    let res =
                                        ni.triangulate(
                                            &combined_mapped,
                                            &mut global,
                                            &mut se,
                                            mini_regions::CommitMode::ReadOnly,
                                            mini_regions::GrowthBudget::conservative(),
                                        );
                                    (res, !ni.causal_bonds.is_empty())
                                };

                                has_causal_bonds = causal;

                                // Only aggressively store if the re-check yielded confidence
                                if ni_recheck.coherent || ni_recheck.confidence > 0.8 {
                                    let hash = hash_hexes(&combined_event);
                                    let mapped: Vec<(Hex, Vec<usize>)> =
                                        combined_event.into_iter().map(|h| (h, vec![])).collect();
                                    gnn_se.lock().unwrap().store(hash, mapped);
                                }
                            }
                        }

                        // Maintain router modulation & hit tracking logic as general global metrics
                        let hash = hash_hexes(&active_hexes);
                        {
                            let mut global = gnn_global.lock().unwrap();
                            let mut se = gnn_se.lock().unwrap();
                            let exact_recall_len = se.recall(hash).map(|retrieved| retrieved.len());
                            let semantic_score =
                                Self::semantic_recall_score(&se, &active_hexes, hash);
                            let semantic_score_with_self =
                                Self::semantic_recall_score(&se, &active_hexes, 0);
                            let modality_window = Self::classify_modality_window(&active_hexes);
                            let semantic_hit = semantic_score.novel_similarity >= Self::SEMANTIC_RECALL_THRESHOLD;
                            let exact_hit = exact_recall_len.is_some();

                            let mut metrics = gnn_metrics.lock().unwrap();
                            if exact_hit {
                                metrics.exact_hash_hits += 1;
                                metrics.memory_hits += 1;
                            }
                            if semantic_score != semantic_score_with_self {
                                metrics.semantic_self_match_excluded_count += 1;
                            } else {
                                metrics.semantic_self_match_included_count += 1;
                            }
                            Self::record_semantic_score(
                                &mut metrics,
                                semantic_score.novel_similarity,
                                modality_window,
                            );

                            if semantic_hit {
                                metrics.semantic_hits += 1;
                                Self::record_semantic_confidence_bucket(
                                    &mut metrics,
                                    semantic_score.novel_similarity,
                                );
                                if !exact_hit {
                                    metrics.memory_hits += 1;
                                }
                            }

                            if let Some(retrieved_len) = exact_recall_len {
                                if active_hexes.len() != retrieved_len {
                                    global.neuromodulators.dopamine += 0.1;
                                }
                            }
                        }

                        if has_causal_bonds {
                            let judged_hexes =
                                gnn_ann.lock().unwrap().router.dispatch(&active_hexes);
                            let _ = task_tx.send(EventType::Projection {
                                active_hexes: judged_hexes.clone(),
                                depth: 0,
                            });
                        }

                        // Broca reconstruct triggers via LanguageReconstruction (only for readout / debugging later)
                        // This uses generic judgement currents and Te/Fe filters just as a proxy.
                        let dummy_currents = vec![0.0; num_neurons];
                        let broca_output = gnn_broca.lock().unwrap().reconstruct(
                            &dummy_currents,
                            &active_hexes,
                            &active_hexes,
                        );

                        let _ = task_tx.send(EventType::LanguageReconstruction {
                            original_hexes: active_hexes.clone(),
                            reconstructed_hexes: broca_output.temporal_salience_map,
                        });

                        // We no longer send SlowTick here because Si is handled explicitly in the SelfTth flow above.
                    }
                    EventType::LanguageReconstruction {
                        original_hexes,
                        reconstructed_hexes,
                    } => {
                        let mut match_score = 0;
                        for o_hex in &original_hexes {
                            for r_hex in &reconstructed_hexes {
                                if o_hex.q == r_hex.q && o_hex.r == r_hex.r && o_hex.s == r_hex.s {
                                    match_score += 1;
                                    break;
                                }
                            }
                        }

                        if match_score > 0 && match_score >= (original_hexes.len() / 2) {
                            let hash = hash_hexes(&reconstructed_hexes);
                            let mut global = gnn_global.lock().unwrap();
                            let mut se = gnn_se.lock().unwrap();

                            if let Some(retrieved) = se.recall(hash) {
                                let mut overlap = 0;
                                for r in retrieved {
                                    for rh in &reconstructed_hexes {
                                        if r.0.q == rh.q && r.0.r == rh.r && r.0.s == rh.s {
                                            overlap += 1;
                                            break;
                                        }
                                    }
                                }

                                if overlap < (retrieved.len() / 2) {
                                    global.neuromodulators.dopamine += 0.5;
                                    let mapped: Vec<(Hex, Vec<usize>)> = reconstructed_hexes
                                        .into_iter()
                                        .map(|h| (h, vec![]))
                                        .collect();
                                    se.store(hash, mapped);
                                }
                            } else {
                                global.neuromodulators.dopamine += 0.5;
                                let mapped: Vec<(Hex, Vec<usize>)> = reconstructed_hexes
                                    .into_iter()
                                    .map(|h| (h, vec![]))
                                    .collect();
                                se.store(hash, mapped);
                            }
                        }
                    }
                    EventType::SlowTick {
                        judgement_currents: _,
                        judged_hexes: _,
                        hash: _,
                    } => {
                        // Retired: Si logic is natively integrated into SelfTth Event loop
                    }
                    EventType::Projection {
                        active_hexes,
                        depth,
                    } => {
                        if depth <= 3 {
                            let active_hexes_mapped: Vec<(Hex, Vec<usize>)> =
                                active_hexes.iter().map(|h| (h.clone(), vec![])).collect();

                            let projected_bonds = {
                                let mut global = gnn_global.lock().unwrap();
                                let mut se = gnn_se.lock().unwrap();
                                gnn_ni
                                    .lock()
                                    .unwrap()
                                    .triangulate(&active_hexes_mapped, &mut global, &mut se, mini_regions::CommitMode::ReadOnly, mini_regions::GrowthBudget::conservative())
                                    .latents
                            };

                            if !projected_bonds.is_empty() {
                                let projected_hexes: Vec<Hex> =
                                    projected_bonds.into_iter().map(|(h, _)| h).collect();
                                let _ = task_tx.send(EventType::Projection {
                                    active_hexes: projected_hexes.clone(),
                                    depth: depth + 1,
                                });
                                let _ = task_tx.send(EventType::SelfTth {
                                    active_hexes: projected_hexes,
                                });
                            }
                        }
                    }
                }
            });

            // To ensure we don't break early when spawning tasks
            in_flight += tx.strong_count() - 1;

            if in_flight == 0 {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_gnn_ingest() {
        let mut gnn = Gnn::new();
        let packet = IngestPacket {
            timestamp_ms: 0,
            video_features: vec![1.0; 64],
            audio_features: vec![AUDIO_NULL_MARKER; 9],
            video_source_id: "test-video".to_string(),
            audio_source_id: "test-audio".to_string(),
        };

        gnn.global_hub
            .lock()
            .unwrap()
            .neuromodulators
            .norepinephrine = 10.0;
        gnn.global_hub.lock().unwrap().neuromodulators.serotonin = -2.0;

        gnn.ingest(&packet).await;

        // Just check that ingest completes without panicking
    }
}
