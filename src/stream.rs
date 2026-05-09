use std::error::Error;
use std::path::{Path, PathBuf};
use url::Url;
use youtube_dl::YoutubeDl;

use crate::cli::StreamMode;

fn resolve_local_stream_path(input: &str) -> Result<String, Box<dyn Error>> {
    let mut candidates: Vec<PathBuf> = Vec::new();

    // file:///absolute/path.mp4
    if input.starts_with("file://") {
        let parsed = Url::parse(input)?;
        let file_path = parsed
            .to_file_path()
            .map_err(|_| format!("Invalid file:// URL path: {}", input))?;
        candidates.push(file_path);
    } else {
        // /media/foo.mp4, ./clips/foo.mp4, ../foo.mp4, etc.
        candidates.push(PathBuf::from(input));

        // Helpful fallback: if user passes /media/... but only repo-local media/... exists.
        if let Some(stripped) = input.strip_prefix("/media/") {
            candidates.push(Path::new("media").join(stripped));
        }
    }

    let mut tried: Vec<String> = Vec::new();
    for candidate in candidates {
        tried.push(candidate.display().to_string());
        if candidate.exists() {
            let canonical = std::fs::canonicalize(candidate)?;
            // On Windows canonicalize() can emit extended-length verbatim paths like:
            // \\?\C:\path\to\file.mp4
            // Some downstream tools (including ffmpeg builds) don't accept that form.
            let normalized = dunce::simplified(&canonical);
            return Ok(normalized.to_string_lossy().to_string());
        }
    }

    Err(format!("Local stream source not found. Tried: {}", tried.join(", ")).into())
}

/// Resolves a StreamMode into a direct media URL that FFmpeg can ingest.
pub async fn resolve_stream_url(mode: &StreamMode) -> Result<String, Box<dyn Error>> {
    match mode {
        StreamMode::YouTubeVideo(url) => {
            println!("Resolving YouTube video URL: {}", url);
            let output = tokio::task::spawn_blocking({
                let url = url.clone();
                move || -> Result<String, String> {
                    let ytdl = YoutubeDl::new(&url)
                        .extract_audio(false)
                        .run()
                        .map_err(|e| {
                            format!(
                                "yt-dlp error (likely YouTube bot protection): {}",
                                e.to_string()
                            )
                        })?;

                    if let youtube_dl::YoutubeDlOutput::SingleVideo(video) = ytdl {
                        if let Some(formats) = video.formats {
                            // Let's get the highest quality stream with both audio and video, or just the best fallback
                            let best = formats
                                .into_iter()
                                .filter(|f| {
                                    f.vcodec.as_deref().unwrap_or("none") != "none"
                                        && f.acodec.as_deref().unwrap_or("none") != "none"
                                })
                                .max_by(|a, b| {
                                    a.tbr
                                        .partial_cmp(&b.tbr)
                                        .unwrap_or(std::cmp::Ordering::Equal)
                                });

                            if let Some(f) = best {
                                if let Some(url) = f.url {
                                    return Ok(url);
                                }
                            }
                        }

                        // Fallback to the default URL if formats parsing failed
                        if let Some(url) = video.url {
                            return Ok(url);
                        }
                    }
                    Err("Failed to resolve YouTube URL via yt-dlp.".into())
                }
            })
            .await?
            .map_err(|e| e.into());
            output
        }
        StreamMode::YouTubePlaylist(url) => {
            println!("Warning: YouTube playlists fetch will grab the first video...");
            let output = tokio::task::spawn_blocking({
                let url = url.clone();
                move || -> Result<String, String> {
                    let ytdl = YoutubeDl::new(&url)
                        .extract_audio(false)
                        .flat_playlist(true)
                        .run()
                        .map_err(|e| format!("yt-dlp error (likely YouTube bot protection): {}", e.to_string()))?;

                    match ytdl {
                        youtube_dl::YoutubeDlOutput::Playlist(playlist) => {
                            if let Some(entries) = playlist.entries {
                                if let Some(first) = entries.first() {
                                    if let Some(url) = &first.url {
                                         // Now we have to resolve the actual stream URL for the first item
                                         let first_vid = YoutubeDl::new(url)
                                            .extract_audio(false)
                                            .run()
                                            .map_err(|e| format!("yt-dlp error (likely YouTube bot protection): {}", e.to_string()))?;

                                        if let youtube_dl::YoutubeDlOutput::SingleVideo(video) = first_vid {
                                            if let Some(formats) = video.formats {
                                                let best = formats.into_iter()
                                                    .filter(|f| f.vcodec.as_deref().unwrap_or("none") != "none" && f.acodec.as_deref().unwrap_or("none") != "none")
                                                    .max_by(|a, b| a.tbr.partial_cmp(&b.tbr).unwrap_or(std::cmp::Ordering::Equal));

                                                if let Some(f) = best {
                                                    if let Some(u) = f.url {
                                                        return Ok(u);
                                                    }
                                                }
                                            }
                                            if let Some(u) = video.url {
                                                return Ok(u);
                                            }
                                        }
                                    }
                                }
                            }
                            Err("Failed to resolve playlist".into())
                        }
                        youtube_dl::YoutubeDlOutput::SingleVideo(video) => {
                             if let Some(url) = video.url {
                                Ok(url)
                            } else {
                                Err("Failed to resolve video".into())
                            }
                        }
                    }
                }
            }).await?.map_err(|e| e.into());
            output
        }
        StreamMode::GenericStream(url) => {
            // Remote protocols should pass through untouched.
            let is_remote = url.starts_with("http://")
                || url.starts_with("https://")
                || url.starts_with("rtsp://")
                || url.starts_with("rtmp://");
            if is_remote {
                println!("Using generic stream URL: {}", url);
                Ok(url.clone())
            } else {
                let resolved = resolve_local_stream_path(url)?;
                println!("Using local stream file: {}", resolved);
                Ok(resolved)
            }
        }
        StreamMode::ScrapeGoofbox => {
            Err("ScrapeGoofbox mode does not have a single stream URL.".into())
        }
        StreamMode::Readout => Err("Readout mode does not map to a stream URL.".into()),
        StreamMode::Process => Err("Process mode does not map to a stream URL.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_local_stream_path;
    use std::fs;

    #[test]
    fn resolves_existing_relative_file() {
        let base = std::env::temp_dir().join(format!("mini_stream_test_{}", std::process::id()));
        fs::create_dir_all(&base).unwrap();
        let file = base.join("clip.mp4");
        fs::write(&file, b"test").unwrap();

        let cwd = std::env::current_dir().unwrap();
        std::env::set_current_dir(&base).unwrap();
        let resolved = resolve_local_stream_path("clip.mp4").unwrap();
        std::env::set_current_dir(cwd).unwrap();

        assert!(resolved.ends_with("clip.mp4"));
    }

    #[test]
    fn resolves_media_fallback_for_abs_media_prefix() {
        let base =
            std::env::temp_dir().join(format!("mini_stream_media_test_{}", std::process::id()));
        let media_dir = base.join("media");
        fs::create_dir_all(&media_dir).unwrap();
        let file = media_dir.join("hedgehog.mp4");
        fs::write(&file, b"test").unwrap();

        let cwd = std::env::current_dir().unwrap();
        std::env::set_current_dir(&base).unwrap();
        let resolved = resolve_local_stream_path("/media/hedgehog.mp4").unwrap();
        std::env::set_current_dir(cwd).unwrap();

        assert!(resolved.ends_with("media/hedgehog.mp4"));
    }
}
