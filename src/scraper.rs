use reqwest::Client;
use scraper::{Html, Selector};
use std::collections::HashSet;
use std::error::Error;
use std::fs;
use std::path::Path;
use regex::Regex;
use serde::{Deserialize, Serialize};

const STATE_FILE: &str = "seen_urls.json";
const BASE_URL: &str = "https://sites.google.com";
const HOME_URL: &str = "https://sites.google.com/view/goofbox/home";

#[derive(Serialize, Deserialize)]
struct State {
    seen: HashSet<String>,
}

impl State {
    fn load() -> Self {
        if Path::new(STATE_FILE).exists() {
            if let Ok(content) = fs::read_to_string(STATE_FILE) {
                if let Ok(state) = serde_json::from_str(&content) {
                    return state;
                }
            }
        }
        State {
            seen: HashSet::new(),
        }
    }

    fn save(&self) {
        if let Ok(content) = serde_json::to_string(self) {
            let _ = fs::write(STATE_FILE, content);
        }
    }

    fn is_seen(&self, url: &str) -> bool {
        self.seen.contains(url)
    }

    fn mark_seen(&mut self, url: String) {
        self.seen.insert(url);
        self.save();
    }
}

pub struct GoofboxScraper {
    client: Client,
    state: State,
}

impl GoofboxScraper {
    pub fn new() -> Self {
        Self {
            client: Client::new(),
            state: State::load(),
        }
    }

    /// Recursively find all pages, extract archive.org mp4s.
    /// Returns a list of direct mp4 URLs.
    pub async fn scrape_all_new_cartoons(&mut self) -> Result<Vec<String>, Box<dyn Error>> {
        let subpages = self.discover_subpages().await?;
        let mut all_mp4s = Vec::new();

        println!("Discovered {} subpages. Searching for cartoons...", subpages.len());

        for page in subpages {
            let mp4s = self.extract_mp4s_from_page(&page).await?;
            for url in mp4s {
                if !self.state.is_seen(&url) {
                    all_mp4s.push(url);
                }
            }
        }

        Ok(all_mp4s)
    }

    pub fn mark_seen(&mut self, url: String) {
        self.state.mark_seen(url);
    }

    async fn discover_subpages(&self) -> Result<HashSet<String>, Box<dyn Error>> {
        let res = self.client.get(HOME_URL).send().await?.text().await?;
        let document = Html::parse_document(&res);
        let a_selector = Selector::parse("a").unwrap();

        let mut pages = HashSet::new();
        pages.insert(HOME_URL.to_string());

        for element in document.select(&a_selector) {
            if let Some(href) = element.value().attr("href") {
                if href.contains("/view/goofbox/") {
                    let full_url = if href.starts_with("http") {
                        href.to_string()
                    } else {
                        format!("{}{}", BASE_URL, href)
                    };
                    pages.insert(full_url);
                }
            }
        }

        Ok(pages)
    }

    async fn extract_mp4s_from_page(&self, page_url: &str) -> Result<Vec<String>, Box<dyn Error>> {
        let res = self.client.get(page_url).send().await?.text().await?;

        // 1. Find direct mp4 URLs embedded in google user content or archive.org
        let mut mp4s = HashSet::new();

        // Regex for finding archive.org mp4 downloads
        let re_mp4 = Regex::new(r#"(https?://archive\.org/download/[^"']+\.mp4)"#).unwrap();
        for cap in re_mp4.captures_iter(&res) {
            mp4s.insert(cap[1].to_string());
        }

        // 2. Some pages use archive.org embeds like: https://archive.org/embed/disneycartoons-publicdomain
        // For these we need to fetch the embed or parent directory to find the mp4s
        let re_embed = Regex::new(r#"(https?://archive\.org/embed/[a-zA-Z0-9_-]+)"#).unwrap();
        for cap in re_embed.captures_iter(&res) {
            let embed_url = &cap[1];
            let identifier = embed_url.split('/').last().unwrap_or("");
            if !identifier.is_empty() {
                // Fetch archive.org files list for this identifier
                let meta_url = format!("https://archive.org/metadata/{}", identifier);
                if let Ok(meta_res) = self.client.get(&meta_url).send().await {
                    if let Ok(meta_text) = meta_res.text().await {
                        let re_file = Regex::new(r#""name":"([^"]+\.mp4)""#).unwrap();
                        for file_cap in re_file.captures_iter(&meta_text) {
                            let file_name = &file_cap[1];
                            let download_url = format!("https://archive.org/download/{}/{}", identifier, file_name);
                            mp4s.insert(download_url);
                        }
                    }
                }
            }
        }

        // 3. Try to fetch inner-frame-minified contents which some google sites use
        let re_iframe = Regex::new(r#"(https://[a-zA-Z0-9-]+\.googleusercontent\.com/embeds/[a-zA-Z0-9]+/inner-frame-minified\.html)"#).unwrap();
        for cap in re_iframe.captures_iter(&res) {
            let inner_url = &cap[1];
            if let Ok(inner_res) = self.client.get(inner_url).send().await {
                if let Ok(inner_text) = inner_res.text().await {
                    for cap in re_embed.captures_iter(&inner_text) {
                        let embed_url = &cap[1];
                        let identifier = embed_url.split('/').last().unwrap_or("");
                        if !identifier.is_empty() {
                            let meta_url = format!("https://archive.org/metadata/{}", identifier);
                            if let Ok(meta_res) = self.client.get(&meta_url).send().await {
                                if let Ok(meta_text) = meta_res.text().await {
                                    let re_file = Regex::new(r#""name":"([^"]+\.mp4)""#).unwrap();
                                    for file_cap in re_file.captures_iter(&meta_text) {
                                        let file_name = &file_cap[1];
                                        let download_url = format!("https://archive.org/download/{}/{}", identifier, file_name);
                                        mp4s.insert(download_url);
                                    }
                                }
                            }
                        }
                    }

                    // Also check for direct data-code="<iframe src=...
                    let re_data_code = Regex::new(r#"data-code="([^"]+)""#).unwrap();
                    for code_cap in re_data_code.captures_iter(&inner_text) {
                        let decoded = html_escape::decode_html_entities(&code_cap[1]);
                        for embed_cap in re_embed.captures_iter(&decoded) {
                            let embed_url = &embed_cap[1];
                            let identifier = embed_url.split('/').last().unwrap_or("");
                            if !identifier.is_empty() {
                                let meta_url = format!("https://archive.org/metadata/{}", identifier);
                                if let Ok(meta_res) = self.client.get(&meta_url).send().await {
                                    if let Ok(meta_text) = meta_res.text().await {
                                        let re_file = Regex::new(r#""name":"([^"]+\.mp4)""#).unwrap();
                                        for file_cap in re_file.captures_iter(&meta_text) {
                                            let file_name = &file_cap[1];
                                            let download_url = format!("https://archive.org/download/{}/{}", identifier, file_name);
                                            mp4s.insert(download_url);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(mp4s.into_iter().collect())
    }
}
