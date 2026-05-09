use mini_gnn::{Gnn, IngestPacket, AUDIO_NULL_MARKER};
use std::error::Error;
use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

pub struct FfmpegChildren {
    pub video: std::process::Child,
    pub audio: Option<std::process::Child>,
}

/// Spawns FFmpeg processes to stream and decode the given media URL.
/// Video is mandatory; audio is optional and falls back safely when unavailable.
pub fn spawn_ffmpeg(stream_url: &str) -> Result<FfmpegChildren, Box<dyn Error>> {
    println!("Spawning FFmpeg to capture and decode stream...");

    let video = Command::new("ffmpeg")
        .args(build_ffmpeg_args(stream_url))
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit()) // Let stderr go to console so we can see FFmpeg errors if any
        .spawn()?;

    let audio = match Command::new("ffmpeg")
        .args(build_ffmpeg_audio_args(stream_url))
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
    {
        Ok(child) => Some(child),
        Err(e) => {
            eprintln!("Audio FFmpeg spawn failed; continuing with null audio features: {e}");
            None
        }
    };

    Ok(FfmpegChildren { video, audio })
}

fn build_ffmpeg_args(stream_url: &str) -> Vec<String> {
    let is_remote = stream_url.starts_with("http://")
        || stream_url.starts_with("https://")
        || stream_url.starts_with("rtsp://")
        || stream_url.starts_with("rtmp://");

    let mut args: Vec<String> = Vec::new();
    if is_remote {
        args.extend([
            "-reconnect".to_string(),
            "1".to_string(),
            "-reconnect_streamed".to_string(),
            "1".to_string(),
            "-reconnect_delay_max".to_string(),
            "5".to_string(),
        ]);
    } else {
        // Local media should loop continuously so training doesn't stall at EOF.
        args.extend(["-stream_loop".to_string(), "-1".to_string()]);
    }

    args.extend([
        "-i".to_string(),
        stream_url.to_string(),
        "-v".to_string(),
        "error".to_string(),
        "-f".to_string(),
        "image2pipe".to_string(),
        "-vcodec".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "rgb24".to_string(),
        "-r".to_string(),
        "10".to_string(),
        "-s".to_string(),
        "64x64".to_string(),
        "-".to_string(),
    ]);

    args
}

fn build_ffmpeg_audio_args(stream_url: &str) -> Vec<String> {
    let is_remote = stream_url.starts_with("http://")
        || stream_url.starts_with("https://")
        || stream_url.starts_with("rtsp://")
        || stream_url.starts_with("rtmp://");

    let mut args: Vec<String> = Vec::new();
    if is_remote {
        args.extend([
            "-reconnect".to_string(),
            "1".to_string(),
            "-reconnect_streamed".to_string(),
            "1".to_string(),
            "-reconnect_delay_max".to_string(),
            "5".to_string(),
        ]);
    } else {
        args.extend(["-stream_loop".to_string(), "-1".to_string()]);
    }

    args.extend([
        "-i".to_string(),
        stream_url.to_string(),
        "-v".to_string(),
        "error".to_string(),
        "-vn".to_string(),
        "-ac".to_string(),
        "1".to_string(),
        "-ar".to_string(),
        "16000".to_string(),
        "-f".to_string(),
        "s16le".to_string(),
        "-".to_string(),
    ]);

    args
}

/// Ingests the stdout of the FFmpeg process continuously into the GNN
use std::sync::atomic::{AtomicBool, Ordering};

const FRAME_WIDTH: usize = 64;
const FRAME_HEIGHT: usize = 64;
const FRAME_CHANNELS: usize = 3;
const FRAME_RATE_HZ: u64 = 10;
const VIDEO_SOURCE_ID: &str = "ffmpeg:video";
const AUDIO_SOURCE_ID_PRESENT: &str = "ffmpeg:audio:pcm_s16le_16k_mono";
const AUDIO_SOURCE_ID: &str = "ffmpeg:audio:none";
const AUDIO_FEATURE_DIM: usize = 9;
const AUDIO_SAMPLE_RATE: f32 = 16_000.0;
const AUDIO_WINDOW_SAMPLES: usize = 1024;

#[cfg(test)]
mod tests {
    use super::{
        build_ffmpeg_args, build_ffmpeg_audio_args, make_packet, AUDIO_NULL_MARKER,
        AUDIO_SOURCE_ID_PRESENT,
    };

    #[test]
    fn local_file_uses_stream_loop_and_not_reconnect() {
        let args = build_ffmpeg_args("/media/hedgehog.mp4");
        assert!(args.windows(2).any(|w| w == ["-stream_loop", "-1"]));
        assert!(!args.iter().any(|a| a == "-reconnect"));
    }

    #[test]
    fn remote_stream_uses_reconnect_and_not_stream_loop() {
        let args = build_ffmpeg_args("https://example.com/live.m3u8");
        assert!(args.iter().any(|a| a == "-reconnect"));
        assert!(!args.iter().any(|a| a == "-stream_loop"));
    }

    #[test]
    fn audio_args_match_local_stream_rules() {
        let args = build_ffmpeg_audio_args("/media/hedgehog.mp4");
        assert!(args.windows(2).any(|w| w == ["-stream_loop", "-1"]));
        assert!(!args.iter().any(|a| a == "-reconnect"));
        assert!(args.iter().any(|a| a == "-vn"));
    }

    #[test]
    fn make_packet_uses_real_audio_source_when_features_present() {
        let frame = vec![0u8; 64 * 64 * 3];
        let packet = make_packet(&frame, 2, Some(vec![0.1; 9]));
        assert_eq!(packet.audio_source_id, AUDIO_SOURCE_ID_PRESENT);
        assert_eq!(packet.audio_features.len(), 9);
    }

    #[test]
    fn make_packet_falls_back_to_null_audio_when_extraction_fails() {
        let frame = vec![0u8; 64 * 64 * 3];
        let packet = make_packet(&frame, 2, None);
        assert!(packet
            .audio_features
            .iter()
            .all(|v| *v == AUDIO_NULL_MARKER));
    }
}

fn extract_video_features(frame: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(FRAME_WIDTH * FRAME_HEIGHT);
    for y in 0..FRAME_HEIGHT {
        for x in 0..FRAME_WIDTH {
            let idx = (y * FRAME_WIDTH + x) * FRAME_CHANNELS;
            if idx + 2 >= frame.len() {
                out.push(0.0);
                continue;
            }
            let r = frame[idx] as f32 / 255.0;
            let g = frame[idx + 1] as f32 / 255.0;
            let b = frame[idx + 2] as f32 / 255.0;
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            out.push(luma);
        }
    }
    out
}

fn null_audio_features() -> Vec<f32> {
    vec![AUDIO_NULL_MARKER; AUDIO_FEATURE_DIM]
}

fn goertzel_power(samples: &[f32], sample_rate: f32, target_hz: f32) -> f32 {
    if samples.is_empty() || target_hz <= 0.0 || target_hz >= sample_rate * 0.5 {
        return 0.0;
    }
    let omega = 2.0 * std::f32::consts::PI * target_hz / sample_rate;
    let coeff = 2.0 * omega.cos();
    let mut s_prev = 0.0f32;
    let mut s_prev2 = 0.0f32;
    for &x in samples {
        let s = x + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s;
    }
    s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2
}

fn extract_audio_features(samples: &[f32]) -> Option<Vec<f32>> {
    if samples.len() < AUDIO_WINDOW_SAMPLES {
        return None;
    }

    let window = &samples[samples.len() - AUDIO_WINDOW_SAMPLES..];
    let rms = (window.iter().map(|x| x * x).sum::<f32>() / window.len() as f32).sqrt();
    let mut features = Vec::with_capacity(AUDIO_FEATURE_DIM);
    features.push((rms / 0.25).clamp(0.0, 1.0));

    const BANDS_HZ: [f32; 8] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 3000.0, 4000.0, 6000.0];
    for hz in BANDS_HZ {
        let p = goertzel_power(window, AUDIO_SAMPLE_RATE, hz);
        let norm = (p / (window.len() as f32).powi(2)).max(0.0);
        features.push((norm.log10() + 5.0).clamp(0.0, 1.0));
    }
    Some(features)
}

fn make_packet(frame: &[u8], frame_index: u64, audio_features: Option<Vec<f32>>) -> IngestPacket {
    let timestamp_ms = frame_index.saturating_mul(1000 / FRAME_RATE_HZ);
    let (audio_features, audio_source_id) = match audio_features {
        Some(features) => (features, AUDIO_SOURCE_ID_PRESENT.to_string()),
        None => (null_audio_features(), AUDIO_SOURCE_ID.to_string()),
    };
    IngestPacket {
        timestamp_ms,
        video_features: extract_video_features(frame),
        audio_features,
        video_source_id: VIDEO_SOURCE_ID.to_string(),
        audio_source_id,
    }
}

pub async fn stream_to_gnn(
    mut children: FfmpegChildren,
    gnn: &mut Gnn,
    shutdown_flag: Arc<AtomicBool>,
) -> bool {
    let mut video_stdout = children
        .video
        .stdout
        .take()
        .expect("Failed to open FFmpeg video stdout");

    // Buffer size: 64 * 64 * 3 (rgb24) = 12288 bytes per frame
    let frame_size = FRAME_WIDTH * FRAME_HEIGHT * FRAME_CHANNELS;

    println!("Starting continuous stream ingestion...");

    // We create a channel to send extracted feature packets from the sync reading thread to the async thread
    let (tx, mut rx) = tokio::sync::mpsc::channel::<IngestPacket>(10);
    let latest_audio_features = Arc::new(Mutex::new(None::<Vec<f32>>));

    if let Some(audio_child) = children.audio.as_mut() {
        let mut audio_stdout = audio_child
            .stdout
            .take()
            .expect("Failed to open FFmpeg audio stdout");
        let latest_audio_features = Arc::clone(&latest_audio_features);
        tokio::task::spawn_blocking(move || {
            let mut byte_buf = vec![0u8; 4096];
            let mut sample_buf = Vec::<f32>::with_capacity(AUDIO_WINDOW_SAMPLES * 2);
            loop {
                match audio_stdout.read(&mut byte_buf) {
                    Ok(0) => return,
                    Ok(n) => {
                        for chunk in byte_buf[..n].chunks_exact(2) {
                            let sample = i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32768.0;
                            sample_buf.push(sample);
                        }
                        if sample_buf.len() > AUDIO_WINDOW_SAMPLES * 4 {
                            let drop_n = sample_buf.len() - AUDIO_WINDOW_SAMPLES * 4;
                            sample_buf.drain(0..drop_n);
                        }
                        if let Some(features) = extract_audio_features(&sample_buf) {
                            *latest_audio_features.lock().unwrap() = Some(features);
                        }
                    }
                    Err(e) => {
                        eprintln!("Error reading audio from FFmpeg: {}", e);
                        return;
                    }
                }
            }
        });
    }

    tokio::task::spawn_blocking(move || {
        let mut buffer = vec![0u8; frame_size];
        let mut frame_index = 0u64;
        loop {
            let mut total_read = 0;
            while total_read < frame_size {
                match video_stdout.read(&mut buffer[total_read..]) {
                    Ok(0) => {
                        println!("FFmpeg stream ended (EOF).");
                        return;
                    }
                    Ok(n) => {
                        total_read += n;
                    }
                    Err(e) => {
                        eprintln!("Error reading from FFmpeg: {}", e);
                        return;
                    }
                }
            }

            let audio_snapshot = latest_audio_features.lock().unwrap().clone();
            let packet = make_packet(&buffer, frame_index, audio_snapshot);
            frame_index = frame_index.saturating_add(1);

            if tx.blocking_send(packet).is_err() {
                break;
            }
        }
    });

    while let Some(packet) = rx.recv().await {
        if shutdown_flag.load(Ordering::Relaxed) {
            println!("\n[GNN] Shutdown signal received, saving checkpoint...");
            if let Err(e) = gnn.save_checkpoint(std::path::Path::new("stm.zst")) {
                eprintln!("Failed to save checkpoint: {}", e);
            } else {
                println!("Checkpoint saved successfully to stm.zst.");
            }
            break;
        }

        gnn.ingest(&packet).await;

        let neurons = gnn.global_hub.lock().unwrap().neurons.len();
        if neurons % 100 == 0 {
            println!("SNN network has grown to {} neurons", neurons);
        }

        // Save checkpoint every time the network grows by 1000 neurons
        let checkpoint_interval = 1000000;
        // Check if we need to initialize or just rely on a persistent static
        // To be safe without unsafe code, we can just use an AtomicUsize.
        static LAST_CHECKPOINT_NEURONS: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(256);

        let last = LAST_CHECKPOINT_NEURONS.load(Ordering::Relaxed);
        if neurons >= last + checkpoint_interval {
            println!(
                "\n[GNN] Network grew to {} neurons, saving checkpoint to stm.zst...",
                neurons
            );
            if let Err(e) = gnn.save_checkpoint(std::path::Path::new("stm.zst")) {
                eprintln!("Failed to save checkpoint: {}", e);
            } else {
                println!("Checkpoint saved successfully to stm.zst.");
            }
            LAST_CHECKPOINT_NEURONS.store(neurons, Ordering::Relaxed);
        }
    }

    println!("\n[GNN] Stream ended, saving final checkpoint to stm.zst...");
    if let Err(e) = gnn.save_checkpoint(std::path::Path::new("stm.zst")) {
        eprintln!("Failed to save checkpoint: {}", e);
    } else {
        println!("Checkpoint saved successfully to stm.zst.");
    }

    // Wait for the child to exit and return whether it was successful (true) or failed (false).
    let video_ok = match children.video.wait() {
        Ok(status) => status.success(),
        Err(_) => false,
    };
    let audio_ok = if let Some(mut audio) = children.audio {
        match audio.wait() {
            Ok(status) => status.success(),
            Err(_) => false,
        }
    } else {
        true
    };
    video_ok && audio_ok
}
