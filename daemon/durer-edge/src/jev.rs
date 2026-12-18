//! Pinned TypeSafe Jev client (PR-053).
//!
//! Jev supplies judgments as extra signal. It never decides a promotion. Every answer is
//! cached by the BLAKE3 digest of its request, so a run can be replayed without the API.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use durer::DurerError;
use flate2::Compression;
use flate2::write::GzEncoder;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::io::Write;
use tokio::sync::Mutex;
use tokio::time::Instant;

pub const JEV_MODEL: &str = "jev-1.16.0";
pub const JEV_BASE_URL: &str = "https://api.typesafe.ai";
const COMPRESS_ABOVE_BYTES: usize = 2048;
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
const MAX_ATTEMPTS: u32 = 6;

#[derive(Debug, Clone)]
pub struct JevConfig {
    pub base_url: String,
    /// `None` means replay only: a request that is not cached is an error.
    pub api_key: Option<String>,
    pub cache_dir: PathBuf,
    /// Budget: the most requests this client may send. Retries count.
    pub max_live_calls: u64,
    pub min_interval: Duration,
    pub retry_base: Duration,
}

impl JevConfig {
    pub fn new(
        cache_dir: impl Into<PathBuf>,
        api_key: Option<String>,
        max_live_calls: u64,
    ) -> Self {
        Self {
            base_url: JEV_BASE_URL.to_string(),
            api_key,
            cache_dir: cache_dir.into(),
            max_live_calls,
            min_interval: Duration::from_millis(50),
            retry_base: Duration::from_millis(500),
        }
    }
}

/// One stored exchange: the replay record for the loop ledger.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JevRecord {
    pub request_blake3: String,
    pub request: Value,
    pub response: Value,
}

#[derive(Debug, Clone)]
pub struct JevAnswer {
    pub answers: Value,
    pub input_tokens: u64,
    pub request_blake3: String,
    pub cached: bool,
}

pub struct PinnedJevClient {
    config: JevConfig,
    http: Client,
    live_calls: AtomicU64,
    next_slot: Mutex<Option<Instant>>,
}

fn upstream(msg: impl Into<String>) -> DurerError {
    DurerError::InvalidInput(format!("jev: {}", msg.into()))
}

impl PinnedJevClient {
    pub fn new(config: JevConfig) -> Result<Self, DurerError> {
        std::fs::create_dir_all(&config.cache_dir)?;
        let http = Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .map_err(|e| upstream(e.to_string()))?;
        Ok(Self {
            config,
            http,
            live_calls: AtomicU64::new(0),
            next_slot: Mutex::new(None),
        })
    }

    pub fn live_calls(&self) -> u64 {
        self.live_calls.load(Ordering::SeqCst)
    }

    /// Answer `questions` about `state`, from the cache when this exact request was seen.
    pub async fn ask(&self, state: &Value, questions: &Value) -> Result<JevAnswer, DurerError> {
        let names = questions
            .as_object()
            .filter(|q| !q.is_empty())
            .ok_or_else(|| upstream("questions must be a non-empty object"))?;
        let request = json!({"model": JEV_MODEL, "state": state, "questions": questions});
        let body = serde_json::to_vec(&request)?;
        if body.len() > MAX_BODY_BYTES {
            return Err(upstream("request body is over 32 MiB"));
        }
        let digest = blake3::hash(&body).to_hex().to_string();
        let path = self.config.cache_dir.join(format!("{digest}.json"));
        let (response, cached) = match read_record(&path, &request)? {
            Some(record) => (record.response, true),
            None => (self.send(&body).await?, false),
        };
        // A moving alias or a silent upgrade would invalidate every calibrated threshold.
        if response["model"] != JEV_MODEL {
            return Err(upstream(format!(
                "answered by {} instead of {JEV_MODEL}",
                response["model"]
            )));
        }
        for (name, question) in names {
            if response["answers"][name]["type"] != question["type"] {
                return Err(upstream(format!("no valid answer for question {name:?}")));
            }
        }
        if !cached {
            let record = JevRecord {
                request_blake3: digest.clone(),
                request,
                response: response.clone(),
            };
            let tmp = path.with_extension("tmp");
            std::fs::write(&tmp, serde_json::to_vec_pretty(&record)?)?;
            std::fs::rename(&tmp, &path)?;
        }
        Ok(JevAnswer {
            answers: response["answers"].clone(),
            input_tokens: response["usage"]["input_tokens"].as_u64().unwrap_or(0),
            request_blake3: digest,
            cached,
        })
    }

    async fn send(&self, body: &[u8]) -> Result<Value, DurerError> {
        let Some(key) = self.config.api_key.as_deref() else {
            return Err(upstream("request is not cached and no API key was given"));
        };
        let url = format!(
            "{}/v1/systemone",
            self.config.base_url.trim_end_matches('/')
        );
        let payload = if body.len() > COMPRESS_ABOVE_BYTES {
            let mut gz = GzEncoder::new(Vec::new(), Compression::default());
            gz.write_all(body)?;
            Some(gz.finish()?)
        } else {
            None
        };
        let mut last = String::new();
        for attempt in 0..MAX_ATTEMPTS {
            if attempt > 0 {
                tokio::time::sleep(self.config.retry_base * 2u32.pow(attempt - 1)).await;
            }
            self.reserve_call().await?;
            let mut req = self
                .http
                .post(&url)
                .bearer_auth(key)
                .header("content-type", "application/json");
            req = match &payload {
                Some(gz) => req.header("content-encoding", "gzip").body(gz.clone()),
                None => req.body(body.to_vec()),
            };
            let resp = req
                .send()
                .await
                .map_err(|e| upstream(e.without_url().to_string()))?;
            let status = resp.status();
            let text = resp
                .text()
                .await
                .map_err(|e| upstream(e.without_url().to_string()))?;
            if status.is_success() {
                return Ok(serde_json::from_str(&text)?);
            }
            last = format!(
                "HTTP {status}: {}",
                text.chars().take(300).collect::<String>()
            );
            if status != StatusCode::TOO_MANY_REQUESTS && status.as_u16() != 529 {
                break;
            }
        }
        Err(upstream(last))
    }

    /// Spend one call of the budget, then wait for the rate limiter.
    async fn reserve_call(&self) -> Result<(), DurerError> {
        let budget = self.config.max_live_calls;
        if self.live_calls.fetch_add(1, Ordering::SeqCst) >= budget {
            self.live_calls.fetch_sub(1, Ordering::SeqCst);
            return Err(upstream(format!("budget of {budget} live calls is spent")));
        }
        let mut next = self.next_slot.lock().await;
        let slot = next.map_or_else(Instant::now, |t| t.max(Instant::now()));
        *next = Some(slot + self.config.min_interval);
        drop(next);
        tokio::time::sleep_until(slot).await;
        Ok(())
    }
}

fn read_record(path: &Path, request: &Value) -> Result<Option<JevRecord>, DurerError> {
    if !path.is_file() {
        return Ok(None);
    }
    let record: JevRecord = serde_json::from_slice(&std::fs::read(path)?)?;
    if record.request != *request {
        return Err(upstream(format!(
            "cache record {} is for another request",
            path.display()
        )));
    }
    Ok(Some(record))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::body::Bytes;
    use axum::http::{HeaderMap, StatusCode as AxumStatus};
    use axum::routing::post;
    use std::io::Read;
    use std::sync::Arc;

    /// Mock API: answers 429 then 529 first, then echoes `model`.
    async fn mock(model: &'static str, failures: u64) -> (String, Arc<AtomicU64>) {
        let hits = Arc::new(AtomicU64::new(0));
        let seen = hits.clone();
        let handler = move |headers: HeaderMap, body: Bytes| {
            let n = seen.fetch_add(1, Ordering::SeqCst);
            async move {
                assert_eq!(headers["authorization"], "Bearer test-key");
                if n < failures {
                    let code = if n.is_multiple_of(2) { 429 } else { 529 };
                    return (AxumStatus::from_u16(code).unwrap(), "slow down".to_string());
                }
                let mut raw = Vec::new();
                if headers.contains_key("content-encoding") {
                    flate2::read::GzDecoder::new(&body[..])
                        .read_to_end(&mut raw)
                        .unwrap();
                } else {
                    raw = body.to_vec();
                }
                let req: Value = serde_json::from_slice(&raw).unwrap();
                assert_eq!(req["model"], JEV_MODEL);
                let reply = json!({"model": model,
                    "answers": {"joins_right": {"type": "noul", "noul": 0.9}},
                    "usage": {"input_tokens": 12, "output_tokens": 1}});
                (AxumStatus::OK, reply.to_string())
            }
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route("/v1/systemone", post(handler));
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (url, hits)
    }

    fn client(url: &str, dir: &Path, key: Option<&str>, budget: u64) -> PinnedJevClient {
        let mut config = JevConfig::new(dir, key.map(String::from), budget);
        config.base_url = url.to_string();
        config.min_interval = Duration::ZERO;
        config.retry_base = Duration::from_millis(1);
        PinnedJevClient::new(config).unwrap()
    }

    fn questions() -> Value {
        json!({"joins_right": {"type": "noul", "instructions": "Does `query` join the right tables?"}})
    }

    #[tokio::test]
    async fn retries_then_caches_and_replays_without_a_key() {
        let (url, hits) = mock(JEV_MODEL, 2).await;
        let dir = tempfile::tempdir().unwrap();
        let state = json!({"query": "SELECT 1 ".repeat(600)});
        let live = client(&url, dir.path(), Some("test-key"), 5);
        let first = live.ask(&state, &questions()).await.unwrap();
        assert!(!first.cached);
        assert_eq!(first.answers["joins_right"]["noul"], 0.9);
        assert_eq!(live.live_calls(), 3);
        let replay = client(&url, dir.path(), None, 0);
        let second = replay.ask(&state, &questions()).await.unwrap();
        assert!(second.cached);
        assert_eq!(second.request_blake3, first.request_blake3);
        assert_eq!(hits.load(Ordering::SeqCst), 3);
        assert!(replay.ask(&json!("new"), &questions()).await.is_err());
    }

    #[tokio::test]
    async fn refuses_another_model_and_stops_at_the_budget() {
        let (url, _) = mock("jev-1.14.0", 0).await;
        let dir = tempfile::tempdir().unwrap();
        let wrong = client(&url, dir.path(), Some("test-key"), 5);
        let err = wrong.ask(&json!("q"), &questions()).await.unwrap_err();
        assert!(err.to_string().contains("jev-1.14.0"));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);

        let (url, hits) = mock(JEV_MODEL, 100).await;
        let capped = client(&url, dir.path(), Some("test-key"), 2);
        let err = capped.ask(&json!("q"), &questions()).await.unwrap_err();
        assert!(err.to_string().contains("budget of 2"));
        assert_eq!(hits.load(Ordering::SeqCst), 2);
    }
}
