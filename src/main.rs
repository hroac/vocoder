mod cli;
mod media;
mod scraper;
mod stream;

use clap::Parser;
use mini_gnn::{Gnn, IngestPacket, AUDIO_NULL_MARKER};
use mini_regions::se::PatternSource;
use mini_snn::Hex;
use serde::Deserialize;
use std::error::Error;
use std::f32::consts::PI;

use cli::Cli;
use media::{spawn_ffmpeg, stream_to_gnn};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use stream::resolve_stream_url;

#[derive(Debug, Deserialize)]
pub struct ExploreCam {
    pub name: String,
    pub active: bool,
    pub stream_url: String,
}

const READOUT_SAMPLE_RATE: u32 = 16_000;
const REPLAY_FRAMES_PER_WINDOW: usize = 24;
const TARGET_SECONDS_PER_WINDOW: f32 = 1.2;
const MIN_FRAME_SECONDS: f32 = 0.03;

fn quantiles(values: &[f32]) -> Option<(f32, f32, f32)> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = |q: f32| -> usize { ((sorted.len() - 1) as f32 * q).round() as usize };
    Some((sorted[idx(0.5)], sorted[idx(0.9)], sorted[idx(0.99)]))
}
#[derive(Clone, Copy, Debug)]
struct FrameSpeechParams {
    voiced: f32,
    f0_hz: f32,
    gain: f32,
    tilt: f32,
    formants: [f32; 3],
    frication: f32,
    plosive: f32,
}

impl FrameSpeechParams {
    fn silence() -> Self {
        Self {
            voiced: 0.0,
            f0_hz: 140.0,
            gain: 0.0,
            tilt: 0.0,
            formants: [500.0, 1500.0, 2500.0],
            frication: 0.0,
            plosive: 0.0,
        }
    }

    fn blend(self, target: Self, alpha: f32) -> Self {
        let mix = |a: f32, b: f32| a + alpha * (b - a);
        Self {
            voiced: mix(self.voiced, target.voiced),
            f0_hz: mix(self.f0_hz, target.f0_hz),
            gain: mix(self.gain, target.gain),
            tilt: mix(self.tilt, target.tilt),
            formants: [
                mix(self.formants[0], target.formants[0]),
                mix(self.formants[1], target.formants[1]),
                mix(self.formants[2], target.formants[2]),
            ],
            frication: mix(self.frication, target.frication),
            plosive: mix(self.plosive, target.plosive),
        }
    }
}

fn decode_speech_params(frame_values: &[f32]) -> FrameSpeechParams {
    if frame_values.is_empty() {
        return FrameSpeechParams::silence();
    }

    let mean = frame_values.iter().sum::<f32>() / frame_values.len() as f32;
    let energy = (frame_values.iter().map(|v| v * v).sum::<f32>() / frame_values.len() as f32)
        .sqrt()
        .clamp(0.0, 1.0);
    let variance = (frame_values
        .iter()
        .map(|v| {
            let d = *v - mean;
            d * d
        })
        .sum::<f32>()
        / frame_values.len() as f32)
        .sqrt();

    let zcr = frame_values
        .windows(2)
        .filter(|pair| (pair[0] >= 0.0) != (pair[1] >= 0.0))
        .count() as f32
        / frame_values.len() as f32;

    let voiced = ((energy - 0.12) * 3.0 - (zcr - 0.16) * 2.4)
        .clamp(-1.0, 1.0)
        .mul_add(0.5, 0.5);

    // Differentiate sounds using Zero-Crossing Rate (ZCR) and energy variance.
    // High ZCR but low/moderate energy indicates frication (like 's', 'f').
    // Very high, sudden variance with moderate ZCR suggests plosives (like 'p', 't', 'k').
    let frication = ((zcr - 0.3) * 4.0 - energy).clamp(0.0, 1.0);
    let plosive = ((variance - 0.4) * 3.0 - zcr).clamp(0.0, 1.0);

    let f0_hz = (120.0 + 190.0 * mean.tanh() + 70.0 * (1.0 - zcr)).clamp(80.0, 320.0);
    let gain = (0.03 + 0.47 * energy).clamp(0.0, 0.55);
    let tilt = (mean * 0.6 + variance * 0.4).clamp(-1.0, 1.0);

    // Pseudo-formant centers steered by embedding statistics.
    let f1 = (380.0 + 520.0 * (variance * 1.6).tanh()).clamp(250.0, 1000.0);
    let f2 = (1100.0 + 1250.0 * ((mean.abs() + zcr) * 0.8).tanh()).clamp(900.0, 2800.0);
    let f3 = (2200.0 + 900.0 * ((energy + variance) * 0.7).tanh()).clamp(1800.0, 3600.0);

    FrameSpeechParams {
        voiced,
        f0_hz,
        gain,
        tilt,
        formants: [f1, f2, f3],
        frication,
        plosive,
    }
}
fn frame_audio_presence_score(frame: &[(Hex, Vec<usize>)]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let mut audio_flag_hits = 0.0;
    let mut nonzero_audio_bin_hits = 0.0;
    for (hex, _) in frame {
        let values = &hex.embedding.values;
        if values.len() >= 2 {
            audio_flag_hits += values[values.len() - 2].clamp(0.0, 1.0);
        }
        if values.len() >= 8 {
            let audio_bin_start = values.len().saturating_sub(8);
            let audio_bin_end = values.len().saturating_sub(4);
            if values[audio_bin_start..audio_bin_end]
                .iter()
                .any(|v| *v > 0.0001)
            {
                nonzero_audio_bin_hits += 1.0;
            }
        }
    }
    let denom = frame.len() as f32;
    (0.6 * (audio_flag_hits / denom) + 0.4 * (nonzero_audio_bin_hits / denom)).clamp(0.0, 1.0)
}

fn perform_readout(gnn: &mut Gnn, debug_readout: bool) {
    let global_hub = gnn.global_hub.lock().unwrap();
    let se_hub = gnn.se_hub.lock().unwrap();
    let metrics = gnn.metrics.lock().unwrap();
    let ni_hub = gnn.ni_hub.lock().unwrap();

    let total_neurons = global_hub.neurons.len();
    let total_synapses: usize = global_hub.synapses.iter().map(|s| s.len()).sum();
    let memory_bonds = se_hub.hash_recall_cache.len();
    let causal_bonds = ni_hub.causal_bonds.len();

    println!("========================================");
    println!("           SNN READOUT SUMMARY          ");
    println!("========================================");
    println!("Total Neurons:          {}", total_neurons);
    println!("Total Synapses:         {}", total_synapses);
    println!("SeHub Memories Stored:  {}", memory_bonds);
    println!("NiHub Causal Bonds:     {}", causal_bonds);
    println!("Metrics - Total Spikes: {}", metrics.total_spikes);
    println!("Metrics - Memory Hits:  {}", metrics.memory_hits);
    println!("Metrics - Exact Hash Hits: {}", metrics.exact_hash_hits);
    println!("Metrics - Semantic Hits: {}", metrics.semantic_hits);
    println!(
        "Metrics - Semantic Confidence Buckets (low/med/high): {}/{}/{}",
        metrics.semantic_low_confidence_hits,
        metrics.semantic_medium_confidence_hits,
        metrics.semantic_high_confidence_hits
    );
    println!(
        "Metrics - Semantic self-match path (excluded/included): {}/{}",
        metrics.semantic_self_match_excluded_count, metrics.semantic_self_match_included_count
    );

    let show_stats = |label: &str, values: &[f32], hist: &[usize; 10]| {
        if let Some((p50, p90, p99)) = quantiles(values) {
            println!(
                "Semantic raw score stats [{}] p50/p90/p99: {:.3}/{:.3}/{:.3} | hist={:?}",
                label, p50, p90, p99, hist
            );
        } else {
            println!("Semantic raw score stats [{}]: no samples", label);
        }
    };

    show_stats(
        "all",
        &metrics.semantic_scores_window_all,
        &metrics.semantic_score_hist_all,
    );
    show_stats(
        "video-only",
        &metrics.semantic_scores_window_video_only,
        &metrics.semantic_score_hist_video_only,
    );
    show_stats(
        "audio-only",
        &metrics.semantic_scores_window_audio_only,
        &metrics.semantic_score_hist_audio_only,
    );
    show_stats(
        "audiovisual",
        &metrics.semantic_scores_window_audiovisual,
        &metrics.semantic_score_hist_audiovisual,
    );
    println!("========================================");

    // Drop locks
    drop(global_hub);
    drop(se_hub);
    drop(metrics);
    drop(ni_hub);

    println!("Generating Broca Audio Readout...");

    // Drive Broca from a temporal replay window rather than static snapshots.
    // Legacy capped scalar burst behavior is still available via --debug-readout.

    let mut judged_currents = vec![0.0; gnn.global_hub.lock().unwrap().config.num_neurons];
    let mut replay_frames: Vec<Vec<(Hex, Vec<usize>)>> = Vec::new();
    let mut weighted_replay_frames: Vec<(f32, Vec<(Hex, Vec<usize>)>)> = Vec::new();
    {
        let se = gnn.se_hub.lock().unwrap();

        for frame in &se.hot_buffer {
            let timeline_frame: Vec<(Hex, Vec<usize>)> =
                frame.iter().cloned().map(|hex| (hex, Vec::new())).collect();
            if !timeline_frame.is_empty() {
                replay_frames.push(timeline_frame);
            }
        }

        if replay_frames.is_empty() {
            let mut ordered_memories: Vec<_> = se.memory_index.iter().collect();
            ordered_memories.sort_by(|(a, _), (b, _)| {
                a.temporal_bucket
                    .cmp(&b.temporal_bucket)
                    .then(a.structural_hash.cmp(&b.structural_hash))
            });
            for (memory_key, patterns) in ordered_memories {
                let frame: Vec<(Hex, Vec<usize>)> = patterns
                    .iter()
                    .map(|entry| (entry.hex.clone(), entry.neurons.clone()))
                    .collect();
                if !frame.is_empty() {
                    weighted_replay_frames.push((
                        if matches!(memory_key.source, PatternSource::Audio) {
                            2.0
                        } else {
                            1.0
                        },
                        frame,
                    ));
                }
            }
        }
    }

    if replay_frames.is_empty() {
        weighted_replay_frames.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (idx, (source_weight, frame)) in weighted_replay_frames.into_iter().enumerate() {
            let audio_prior = frame_audio_presence_score(&frame);
            let weight = (source_weight * (0.55 + 1.45 * audio_prior)).clamp(0.25, 3.0);
            let repeats = if weight >= 2.0 {
                2
            } else if weight <= 0.8 {
                if idx % 2 == 0 {
                    1
                } else {
                    0
                }
            } else {
                1
            };

            for _ in 0..repeats {
                replay_frames.push(frame.clone());
            }
        }
    }

    if replay_frames.is_empty() {
        println!("No memories found to readout.");
        return;
    }

    let total_frames = replay_frames.len();
    let frame_seconds =
        (TARGET_SECONDS_PER_WINDOW / REPLAY_FRAMES_PER_WINDOW as f32).max(MIN_FRAME_SECONDS);

    println!(
        "Replay timeline frames: {} | target policy: {:.2}s per {} frames (~{:.0}ms/frame)",
        total_frames,
        TARGET_SECONDS_PER_WINDOW,
        REPLAY_FRAMES_PER_WINDOW,
        frame_seconds * 1000.0
    );

    // Prepare an audio spec for Hound (16kHz mono).
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: READOUT_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create("broca_output.wav", spec).unwrap();

    let mut carrier_phase = 0.0_f32;
    let mut noise_phase = 0.0_f32;
    let base_samples_per_frame = (READOUT_SAMPLE_RATE as f32 * frame_seconds) as usize;
    let mut decoder_state = FrameSpeechParams::silence();

    for frame in replay_frames {
        judged_currents.fill(0.0);
        let mut frame_hexes = Vec::with_capacity(frame.len());

        for (hex, neurons) in frame {
            for n in neurons {
                if n < judged_currents.len() {
                    judged_currents[n] = 10.0;
                }
            }
            frame_hexes.push(hex);
        }

        if frame_hexes.is_empty() {
            continue;
        }

        let te_filtered = frame_hexes.clone();
        let fe_filtered = frame_hexes;

        let mut broca = gnn.broca_hub.lock().unwrap();
        let reconstructed = broca.reconstruct(&judged_currents, &te_filtered, &fe_filtered);
        drop(broca);

        if debug_readout {
            for h in reconstructed.temporal_salience_map {
                for val in &h.embedding.values {
                    let sample = (val.clamp(-1.0, 1.0) * 32767.0) as i16;
                    for _ in 0..10 {
                        writer.write_sample(sample).unwrap();
                    }
                }
            }
            continue;
        }

        // Stateful frame decoder + lightweight vocoder front-end.
        let frame_values: Vec<f32> = reconstructed
            .temporal_salience_map
            .iter()
            .flat_map(|h| h.embedding.values.iter().copied())
            .collect();

        if frame_values.is_empty() {
            for _ in 0..base_samples_per_frame {
                writer.write_sample(0i16).unwrap();
            }
            continue;
        }

        let decoded = decode_speech_params(&frame_values);
        decoder_state = decoder_state.blend(decoded, 0.28);

        let attack = (base_samples_per_frame as f32 * 0.08) as usize;
        let release = (base_samples_per_frame as f32 * 0.15) as usize;
        let harmonics = 5;

        for i in 0..base_samples_per_frame {
            let env = if i < attack && attack > 0 {
                i as f32 / attack as f32
            } else if i > base_samples_per_frame.saturating_sub(release) && release > 0 {
                (base_samples_per_frame.saturating_sub(i)) as f32 / release as f32
            } else {
                1.0
            };

            let mut voiced_carrier = 0.0_f32;
            for h in 0..harmonics {
                let formant = decoder_state.formants[h % decoder_state.formants.len()];
                let harmonic = h as f32 + 1.0;
                let freq = decoder_state.f0_hz * harmonic;
                let formant_band = 1.0 / (1.0 + ((freq - formant).abs() / 850.0));
                let tilt = (1.0 + decoder_state.tilt * 0.25).clamp(0.6, 1.35);
                let amp = formant_band * tilt / harmonic;
                let phase =
                    carrier_phase + 2.0 * PI * freq * (i as f32 / READOUT_SAMPLE_RATE as f32);
                voiced_carrier += amp * phase.sin();
            }

            // Noise generation for aspiration and frication.
            noise_phase = (noise_phase + 0.371).fract();
            let raw_noise = noise_phase * 2.0 - 1.0;

            // Frication uses filtered/amplified high-frequency noise.
            let frication_noise = raw_noise * decoder_state.frication * 0.8;

            // Plosives add a sharp noise burst at the start of the frame.
            let plosive_burst = if i < (base_samples_per_frame / 8) {
                raw_noise * decoder_state.plosive * 1.2
            } else {
                0.0
            };

            let aspiration = raw_noise * (1.0 - decoder_state.voiced) * 0.35;

            let s = (decoder_state.voiced * voiced_carrier) + aspiration + frication_noise + plosive_burst;

            carrier_phase += 2.0 * PI * decoder_state.f0_hz / READOUT_SAMPLE_RATE as f32;
            if carrier_phase > 2.0 * PI {
                carrier_phase -= 2.0 * PI;
            }

            let sample = (s * decoder_state.gain * env).clamp(-1.0, 1.0);
            writer
                .write_sample((sample * i16::MAX as f32) as i16)
                .unwrap();
        }
    }

    writer.finalize().unwrap();
    println!("Readout audio saved to `broca_output.wav`");
}

pub async fn fetch_nature_cams(api_endpoint: &str) -> Result<Vec<ExploreCam>, Box<dyn Error>> {
    let client = reqwest::Client::new();
    let response = client.get(api_endpoint).send().await?;

    if !response.status().is_success() {
        return Err(format!("Failed to fetch cams: HTTP {}", response.status()).into());
    }

    let cams = response.json::<Vec<ExploreCam>>().await?;
    Ok(cams)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();

    let mut gnn = if std::path::Path::new("stm.zst").exists() && !cli.process {
        println!("Loading SNN checkpoint from stm.zst...");
        match Gnn::load_checkpoint(std::path::Path::new("stm.zst")) {
            Ok(loaded_gnn) => {
                println!("Checkpoint loaded successfully.");
                loaded_gnn
            }
            Err(e) => {
                eprintln!("Failed to load stm.zst: {}. Trying ltm.zst...", e);
                if std::path::Path::new("ltm.zst").exists() {
                    Gnn::load_checkpoint(std::path::Path::new("ltm.zst"))
                        .unwrap_or_else(|_| Gnn::new())
                } else {
                    Gnn::new()
                }
            }
        }
    } else if std::path::Path::new("ltm.zst").exists() {
        println!("Loading SNN checkpoint from ltm.zst...");
        match Gnn::load_checkpoint(std::path::Path::new("ltm.zst")) {
            Ok(loaded_gnn) => {
                println!("Checkpoint loaded successfully.");
                loaded_gnn
            }
            Err(e) => {
                eprintln!("Failed to load ltm.zst: {}. Starting fresh.", e);
                Gnn::new()
            }
        }
    } else {
        Gnn::new()
    };

    let shutdown_flag = Arc::new(AtomicBool::new(false));
    let r = shutdown_flag.clone();

    ctrlc::set_handler(move || {
        r.store(true, Ordering::Relaxed);
    })
    .expect("Error setting Ctrl-C handler");

    println!("Starting mini GNN runtime...");

    if let Some(mode) = cli.get_mode() {
        if let cli::StreamMode::Readout = mode {
            println!("Executing Readout...");
            perform_readout(&mut gnn, cli.debug_readout);
            return Ok(());
        } else if let cli::StreamMode::Process = mode {
            println!("Executing Short-Term Memory Process (STM -> LTM)...");
            if !std::path::Path::new("stm.zst").exists() {
                println!("No stm.zst found to process. Returning.");
                return Ok(());
            }

            println!("Loading stm.zst to find new memories...");
            let stm_gnn = match Gnn::load_checkpoint(std::path::Path::new("stm.zst")) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("Failed to load stm.zst for processing: {}", e);
                    return Ok(());
                }
            };

            // Compare stm_gnn against ltm_gnn (which is `gnn` loaded at boot)
            let mut new_memories = Vec::new();
            {
                let stm_se = stm_gnn.se_hub.lock().unwrap();
                let ltm_se = gnn.se_hub.lock().unwrap();

                for (hash, patterns) in &stm_se.hash_recall_cache {
                    if !ltm_se.hash_recall_cache.contains_key(hash) {
                        for (hex, _) in patterns {
                            new_memories.push(hex.clone());
                        }
                    }
                }
            }

            println!(
                "Found {} new memories in STM to process into LTM.",
                new_memories.len()
            );

            for (i, memory_hex) in new_memories.into_iter().enumerate() {
                println!("Processing memory {}...", i + 1);
                gnn.process_free_flow(vec![memory_hex]).await;
            }

            println!("Processing complete. Saving fully consolidated LTM to ltm.zst...");
            if let Err(e) = gnn.save_checkpoint(std::path::Path::new("ltm.zst")) {
                eprintln!("Failed to save ltm.zst: {}", e);
            } else {
                println!("ltm.zst saved successfully.");
                if let Err(e) = std::fs::remove_file("stm.zst") {
                    eprintln!("Could not remove stm.zst after processing: {}", e);
                } else {
                    println!("Cleaned up stm.zst.");
                }
            }
            return Ok(());
        } else if let cli::StreamMode::ScrapeGoofbox = mode {
            println!("Scraping Goofbox for cartoons...");
            let mut scraper = scraper::GoofboxScraper::new();
            match scraper.scrape_all_new_cartoons().await {
                Ok(mp4s) => {
                    println!("Found {} new cartoons to stream.", mp4s.len());
                    for direct_url in mp4s {
                        println!("Streaming cartoon: {}", direct_url);
                        let mut retries = 0;
                        while retries < 3 {
                            match spawn_ffmpeg(&direct_url) {
                                Ok(child) => {
                                    let success =
                                        stream_to_gnn(child, &mut gnn, shutdown_flag.clone()).await;
                                    if shutdown_flag.load(std::sync::atomic::Ordering::Relaxed) {
                                        break; // Don't retry if shutting down
                                    }
                                    if success {
                                        println!("FFmpeg stream completed successfully.");
                                        break; // Success, move on
                                    } else {
                                        println!("FFmpeg process exited with an error. Attempting to restart stream if incomplete.");
                                        retries += 1;
                                        if retries >= 3 {
                                            break;
                                        }
                                        tokio::time::sleep(tokio::time::Duration::from_secs(5))
                                            .await;
                                    }
                                }
                                Err(e) => {
                                    eprintln!(
                                        "Failed to spawn FFmpeg for {} (attempt {}): {}",
                                        direct_url,
                                        retries + 1,
                                        e
                                    );
                                    retries += 1;
                                    if retries >= 3 {
                                        break;
                                    }
                                    tokio::time::sleep(tokio::time::Duration::from_secs(2)).await;
                                }
                            }
                        }
                        if !shutdown_flag.load(std::sync::atomic::Ordering::Relaxed) {
                            scraper.mark_seen(direct_url.clone());
                        }
                    }
                }
                Err(e) => {
                    eprintln!("Failed to scrape Goofbox: {}", e);
                }
            }
        } else {
            // Stream mode
            match resolve_stream_url(&mode).await {
                Ok(direct_url) => {
                    println!("Successfully resolved direct stream URL.");
                    let mut retries = 0;
                    while retries < 3 {
                        match spawn_ffmpeg(&direct_url) {
                            Ok(child) => {
                                let success =
                                    stream_to_gnn(child, &mut gnn, shutdown_flag.clone()).await;
                                if shutdown_flag.load(std::sync::atomic::Ordering::Relaxed) {
                                    break;
                                }
                                if success {
                                    println!("FFmpeg stream completed successfully.");
                                    break;
                                } else {
                                    println!("FFmpeg process exited with an error. Attempting to restart stream if incomplete.");
                                    retries += 1;
                                    if retries >= 3 {
                                        break;
                                    }
                                    tokio::time::sleep(tokio::time::Duration::from_secs(5)).await;
                                }
                            }
                            Err(e) => {
                                eprintln!(
                                    "Failed to spawn FFmpeg for stream (attempt {}): {}",
                                    retries + 1,
                                    e
                                );
                                retries += 1;
                                if retries >= 3 {
                                    break;
                                }
                                tokio::time::sleep(tokio::time::Duration::from_secs(2)).await;
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("Failed to resolve stream URL: {}", e);
                }
            }
        }
    } else {
        // Default / Fallback Mode: Explore.org cams
        println!("No stream arguments provided. Falling back to default explore.org mode.");
        let api_endpoint = "https://api.explore.org/api/v1/cams/";

        println!("Fetching cams from explore.org...");
        match fetch_nature_cams(api_endpoint).await {
            Ok(cams) => {
                println!("Fetched {} cams", cams.len());
                for cam in cams.iter().take(3) {
                    println!("- {} (Active: {})", cam.name, cam.active);
                }
            }
            Err(e) => {
                eprintln!("Failed to fetch cams: {}", e);
            }
        }

        // Just use dummy data for the fallback mode to show GNN runs without args
        let dummy_video_features: Vec<f32> = (0..64)
            .map(|x| ((x * 4) as f32 / 255.0).clamp(0.0, 1.0))
            .collect();
        let dummy_packet = IngestPacket {
            timestamp_ms: 0,
            video_features: dummy_video_features,
            audio_features: vec![AUDIO_NULL_MARKER; 9],
            video_source_id: "fallback:dummy_video".to_string(),
            audio_source_id: "fallback:no_audio".to_string(),
        };
        println!("Ingesting dummy sensory data...");
        gnn.ingest(&dummy_packet).await;

        println!(
            "SNN network has grown to {} neurons",
            gnn.global_hub.lock().unwrap().neurons.len()
        );
    }

    Ok(())
}
