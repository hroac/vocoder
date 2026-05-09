use clap::Parser;

#[derive(Parser, Debug)]
#[command(author, version, about = "Mini GNN CLI tool for analyzing video streams.", long_about = None)]
pub struct Cli {
    /// Provide a YouTube video URL
    #[arg(long, conflicts_with_all = ["youtube_playlist", "stream"])]
    pub youtube_video: Option<String>,

    /// Provide a YouTube playlist URL
    #[arg(long, conflicts_with_all = ["youtube_video", "stream"])]
    pub youtube_playlist: Option<String>,

    /// Provide a generic stream URL (e.g. explore.org or direct m3u8)
    #[arg(long, conflicts_with_all = ["youtube_video", "youtube_playlist", "scrape_goofbox"])]
    pub stream: Option<String>,

    /// Scrape goofbox for cartoons
    #[arg(long, conflicts_with_all = ["youtube_video", "youtube_playlist", "stream"])]
    pub scrape_goofbox: bool,

    /// Readout what the SNN has learned so far into broca_output.wav
    #[arg(long, conflicts_with_all = ["youtube_video", "youtube_playlist", "stream", "scrape_goofbox", "process"])]
    pub readout: bool,

    /// Keep legacy capped scalar-burst readout for diagnostics.
    #[arg(long, requires = "readout")]
    pub debug_readout: bool,

    /// Process short-term memory (stm.zst) into long-term memory (ltm.zst)
    #[arg(long, conflicts_with_all = ["youtube_video", "youtube_playlist", "stream", "scrape_goofbox", "readout"])]
    pub process: bool,
}

impl Cli {
    pub fn get_mode(&self) -> Option<StreamMode> {
        if self.process {
            Some(StreamMode::Process)
        } else if self.readout {
            Some(StreamMode::Readout)
        } else if self.scrape_goofbox {
            Some(StreamMode::ScrapeGoofbox)
        } else if let Some(ref url) = self.youtube_video {
            Some(StreamMode::YouTubeVideo(url.clone()))
        } else if let Some(ref url) = self.youtube_playlist {
            Some(StreamMode::YouTubePlaylist(url.clone()))
        } else if let Some(ref url) = self.stream {
            Some(StreamMode::GenericStream(url.clone()))
        } else {
            None
        }
    }
}

pub enum StreamMode {
    YouTubeVideo(String),
    YouTubePlaylist(String),
    GenericStream(String),
    ScrapeGoofbox,
    Readout,
    Process,
}
