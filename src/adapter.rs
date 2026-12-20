//! The worker adapter: speaks the OpenAI audio API over HTTP to a base URL, whether a worker
//! the core started or a server someone else runs.

use std::time::Duration;

use anyhow::{Context, bail};
use serde::Serialize;

/// A worker that sends nothing for this long is treated as hung.
const READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Error body bytes kept for the log.
const ERROR_BODY_KEPT: usize = 1024;

#[derive(Clone)]
pub struct WorkerAdapter {
    base_url: String,
    client: reqwest::Client,
}

/// A speech request as the worker receives it, already validated by the gateway.
#[derive(Serialize)]
pub struct Speech<'a> {
    pub model: &'a str,
    pub input: &'a str,
    pub voice: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<&'a str>,
}

impl WorkerAdapter {
    pub fn new(base_url: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            // A system or environment proxy must not see loopback traffic.
            .no_proxy()
            .connect_timeout(Duration::from_secs(2))
            .read_timeout(READ_TIMEOUT)
            .build()
            .expect("a client without TLS or proxies always builds");
        Self {
            base_url: base_url.into(),
            client,
        }
    }

    /// Whether `GET /health` answers 200.
    pub async fn healthy(&self) -> bool {
        self.client
            .get(format!("{}/health", self.base_url))
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success())
    }

    /// Start synthesis. The body streams OpenAI's `pcm`: 24 kHz, 16-bit, mono, little-endian.
    /// Dropping the response closes the connection, which tells the worker to stop.
    pub async fn speech(&self, speech: &Speech<'_>) -> anyhow::Result<reqwest::Response> {
        #[derive(Serialize)]
        struct Body<'a> {
            #[serde(flatten)]
            speech: &'a Speech<'a>,
            response_format: &'static str,
        }
        let response = self
            .client
            .post(format!("{}/v1/audio/speech", self.base_url))
            .json(&Body {
                speech,
                response_format: "pcm",
            })
            .send()
            .await
            .with_context(|| format!("sending a speech request to {}", self.base_url))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.bytes().await.unwrap_or_default();
            let kept = String::from_utf8_lossy(&body[..body.len().min(ERROR_BODY_KEPT)]);
            bail!("worker at {} answered {status}: {kept:?}", self.base_url);
        }
        Ok(response)
    }
}
