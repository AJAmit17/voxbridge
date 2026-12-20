//! The worker adapter: speaks the OpenAI audio API over HTTP to a base URL, whether a worker
//! the core started or a server someone else runs.

use std::time::Duration;

use anyhow::{Context, anyhow};
use serde::{Deserialize, Serialize};

/// A worker that sends nothing for this long is treated as hung.
const READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Error body bytes kept for the log.
const ERROR_BODY_KEPT: usize = 1024;

/// What a worker may say, as `error.code` of a 400, to refuse input as the client's mistake,
/// and the fixed message the client gets for each. Anything else a worker says stays in the
/// log. `python/workers/protocol.py` keeps the same codes.
const REJECTIONS: [(&str, &str); 2] = [
    ("invalid_input", "the model could not read `input`"),
    ("input_too_long", "`input` is too long for this model"),
];

#[derive(Clone)]
pub struct WorkerAdapter {
    base_url: String,
    /// Sent as a bearer token on every request: a worker's launch secret, or a remote API key.
    key: String,
    client: reqwest::Client,
}

/// A speech request as the worker receives it, already validated by the gateway.
#[derive(Serialize)]
pub struct Speech<'a> {
    pub model: &'a str,
    pub input: &'a str,
    /// One of the model's own voices; absent when it speaks in a `reference`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<&'a str>,
    /// How to speak, for a model with the `instructions` capability.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<&'a str>,
    /// The voice to speak in, for a model with the `voice_cloning` capability: a stored voice
    /// whose consent the gateway has checked. Nothing else ever fills it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference: Option<Reference<'a>>,
}

/// A stored voice's sample, sent to the worker in the request itself: the worker never reads
/// the store, and is never given a path.
#[derive(Serialize)]
pub struct Reference<'a> {
    /// Base64 of 16-bit little-endian mono PCM at 24 kHz, whatever the model's own rate.
    pub audio: String,
    /// What the sample says, and its ISO 639-1 language, when the voice was made with them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<&'a str>,
}

#[derive(Debug)]
pub enum SpeechError {
    /// The worker refused the input as the client's mistake; the message is from [`REJECTIONS`].
    Rejected(&'static str),
    /// Anything else. The error is for the server log.
    Failed(anyhow::Error),
}

impl WorkerAdapter {
    pub fn new(base_url: impl Into<String>, key: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            // A system or environment proxy must not see loopback traffic.
            .no_proxy()
            .connect_timeout(Duration::from_secs(2))
            .read_timeout(READ_TIMEOUT)
            .build()
            .expect("a client without TLS or proxies always builds");
        Self {
            base_url: base_url.into(),
            key: key.into(),
            client,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Whether `GET /health` answers 200.
    pub async fn healthy(&self) -> bool {
        self.client
            .get(format!("{}/health", self.base_url))
            .bearer_auth(&self.key)
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success())
    }

    /// Start synthesis. The body streams `pcm`: 16-bit, mono, little-endian, at the model's
    /// `sample_rate` (OpenAI's is 24 kHz).
    /// Dropping the response closes the connection, which tells the worker to stop.
    pub async fn speech(&self, speech: &Speech<'_>) -> Result<reqwest::Response, SpeechError> {
        #[derive(Serialize)]
        struct Body<'a> {
            #[serde(flatten)]
            speech: &'a Speech<'a>,
            response_format: &'static str,
        }
        let response = self
            .client
            .post(format!("{}/v1/audio/speech", self.base_url))
            .bearer_auth(&self.key)
            .json(&Body {
                speech,
                response_format: "pcm",
            })
            .send()
            .await
            .with_context(|| format!("sending a speech request to {}", self.base_url))
            .map_err(SpeechError::Failed)?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let body = response.bytes().await.unwrap_or_default();
        if status == reqwest::StatusCode::BAD_REQUEST
            && let Some(message) = rejection(&body)
        {
            return Err(SpeechError::Rejected(message));
        }
        let kept = String::from_utf8_lossy(&body[..body.len().min(ERROR_BODY_KEPT)]);
        Err(SpeechError::Failed(anyhow!(
            "worker at {} answered {status}: {kept:?}",
            self.base_url
        )))
    }
}

/// The fixed message for the rejection code in a worker's error body, if it gave a known one.
fn rejection(body: &[u8]) -> Option<&'static str> {
    #[derive(Deserialize)]
    struct Body {
        error: Error,
    }
    #[derive(Deserialize)]
    struct Error {
        code: Option<String>,
    }
    let code = serde_json::from_slice::<Body>(body).ok()?.error.code?;
    REJECTIONS
        .iter()
        .find(|(known, _)| *known == code)
        .map(|(_, message)| *message)
}

impl std::fmt::Display for SpeechError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rejected(message) => write!(f, "{message}"),
            Self::Failed(e) => write!(f, "{e:#}"),
        }
    }
}
