//! The HTTP API: OpenAI-compatible audio endpoints plus VoxBridge's registry listing.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::body::{Body, Bytes};
use axum::extract::multipart::MultipartError;
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, Multipart, Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::adapter::Speech;
use crate::audio::{self, AudioError};
use crate::manager::{ModelManager, UseError};
use crate::registry::{Manifest, Task};
use crate::supervisor::StartError;

/// OpenAI's own upload limit for transcription.
const MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024;

/// OpenAI's own limit on the text of one speech request, in characters.
const MAX_SPEECH_CHARS: usize = 4096;

/// Seconds a client told to try again should wait.
const RETRY_AFTER_S: u64 = 10;

pub fn router(models: Arc<ModelManager>) -> Router {
    Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/v1/audio/models", get(list_models))
        .route("/v1/audio/voices", get(list_voices))
        .route("/v1/audio/transcriptions", post(transcribe))
        .route("/v1/audio/speech", post(speak))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .with_state(models)
}

async fn list_models(State(models): State<Arc<ModelManager>>) -> Json<Value> {
    let data: Vec<Value> = models
        .registry()
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "tasks": m.tasks,
                "languages": m.languages,
                "capabilities": m.capabilities,
                "license": m.license,
                "class": m.class,
                "limits": m.limits,
                "voices": m.voices,
                // Weights from other repositories the model needs, each under its own license.
                "requires": m.requires,
                "backends": m.backends.iter().map(|b| json!({
                    "platform": b.platform,
                    "runtime": b.runtime,
                    "quantization": b.quantization,
                })).collect::<Vec<_>>(),
                "max_audio_seconds": m.max_audio_seconds,
                // Whether this server serves the model, and if not, why.
                "available": m.backend_here().is_some(),
                "unavailable_reason": m.unavailable_here(),
                "loaded": models.is_loaded(&m.id),
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
}

#[derive(Deserialize)]
struct VoicesQuery {
    model: Option<String>,
}

/// Every named voice, or those of `?model=`.
async fn list_voices(
    State(models): State<Arc<ModelManager>>,
    Query(query): Query<VoicesQuery>,
) -> Result<Json<Value>, ApiError> {
    if let Some(id) = &query.model {
        find_model(&models, id)?;
    }
    let data: Vec<Value> = models
        .registry()
        .iter()
        .filter(|m| query.model.as_ref().is_none_or(|id| *id == m.id))
        .flat_map(|m| {
            m.voices
                .iter()
                .map(|v| json!({"id": v, "object": "voice", "model": m.id}))
        })
        .collect();
    Ok(Json(json!({"object": "list", "data": data})))
}

fn find_model<'a>(models: &'a ModelManager, id: &str) -> Result<&'a Manifest, ApiError> {
    models.registry().get(id).ok_or_else(|| ApiError {
        status: StatusCode::NOT_FOUND,
        message: format!("model `{id}` does not exist"),
        param: Some("model"),
        code: Some("model_not_found"),
        retry_after: false,
    })
}

/// `model`, if it does `task` and has a backend on this server's platform.
fn find_model_for<'a>(
    models: &'a ModelManager,
    id: &str,
    task: Task,
    doing: &str,
) -> Result<&'a Manifest, ApiError> {
    let manifest = find_model(models, id)?;
    if !manifest.has_task(task) {
        return Err(ApiError::invalid(
            "model",
            format!("model `{id}` does not do {doing}"),
        ));
    }
    if let Some(reason) = manifest.unavailable_here() {
        return Err(ApiError::invalid(
            "model",
            format!("model `{id}` is not available: {reason}"),
        ));
    }
    Ok(manifest)
}

#[derive(Deserialize)]
struct SpeechBody {
    model: String,
    input: String,
    voice: Voice,
    response_format: Option<String>,
    speed: Option<f64>,
    /// VoxBridge's extension: an ISO 639-1 code from the model's `languages`.
    language: Option<String>,
    instructions: Option<String>,
    stream_format: Option<String>,
}

/// A voice name, or OpenAI's `{"id": ...}` form of one.
#[derive(Deserialize)]
#[serde(untagged)]
enum Voice {
    Name(String),
    Id { id: String },
}

enum SpeechFormat {
    Wav,
    Pcm,
}

/// Validate everything first, so a bad request never starts a worker; then stream the audio as
/// the worker produces it.
async fn speak(
    State(models): State<Arc<ModelManager>>,
    body: Result<Json<SpeechBody>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(body) = body?;
    let id = &body.model;
    let manifest = find_model_for(&models, id, Task::Tts, "text-to-speech")?;
    if body.input.trim().is_empty() {
        return Err(ApiError::invalid("input", "`input` is empty"));
    }
    if body.input.chars().count() > MAX_SPEECH_CHARS {
        return Err(ApiError::invalid(
            "input",
            format!("`input` is longer than {MAX_SPEECH_CHARS} characters"),
        ));
    }
    let (Voice::Name(voice) | Voice::Id { id: voice }) = &body.voice;
    let voice = manifest.voice(voice).ok_or_else(|| {
        ApiError::invalid(
            "voice",
            format!("model `{id}` has no voice `{voice}`; GET /v1/audio/voices lists them"),
        )
    })?;
    if let Some(language) = &body.language
        && !manifest.languages.contains(language)
    {
        return Err(ApiError::invalid(
            "language",
            format!("model `{id}` does not list language `{language}`"),
        ));
    }
    // A model without the `speed` capability speaks at its own pace only. No model has it yet.
    if let Some(speed) = body.speed
        && speed != 1.0
        && !manifest.capabilities.contains_key("speed")
    {
        return Err(ApiError::invalid(
            "speed",
            format!("model `{id}` speaks at speed 1.0 only"),
        ));
    }
    let format = match body.response_format.as_deref().unwrap_or("wav") {
        "wav" => SpeechFormat::Wav,
        "pcm" => SpeechFormat::Pcm,
        other => {
            return Err(ApiError::invalid(
                "response_format",
                format!("response_format `{other}` is not supported; use wav or pcm"),
            ));
        }
    };
    if body.instructions.as_deref().is_some_and(|i| !i.is_empty()) {
        return Err(ApiError::invalid(
            "instructions",
            format!("model `{id}` does not take instructions"),
        ));
    }
    if body.stream_format.as_deref().is_some_and(|f| f != "audio") {
        return Err(ApiError::invalid(
            "stream_format",
            "only stream_format `audio` is supported",
        ));
    }

    let (worker, in_use) = models
        .text_to_speech(id)
        .await
        .map_err(ApiError::unavailable)?;
    let speech = Speech {
        model: id,
        input: &body.input,
        voice,
        language: body.language.as_deref(),
    };
    let response = worker.speech(&speech).await.map_err(ApiError::internal)?;

    let (content_type, header) = match format {
        SpeechFormat::Wav => (
            "audio/wav",
            Some(audio::streaming_wav_header(crate::SPEECH_SAMPLE_RATE)),
        ),
        SpeechFormat::Pcm => ("audio/pcm", None),
    };
    let header = futures_util::stream::iter(header.map(|h| Ok(Bytes::copy_from_slice(&h))));
    let id = id.clone();
    // Dropped when the client disconnects: that closes the connection to the worker, which
    // stops generating, and releases this request's turn and hold on the model.
    let audio = response.bytes_stream().map(move |chunk| {
        let _held = &in_use;
        chunk.inspect_err(|e| eprintln!("speech from `{id}` broke off: {e:?}"))
    });
    Ok((
        [(header::CONTENT_TYPE, content_type)],
        Body::from_stream(header.chain(audio)),
    )
        .into_response())
}

enum ResponseFormat {
    Json,
    Text,
    VerboseJson,
}

async fn transcribe(
    State(models): State<Arc<ModelManager>>,
    mut multipart: Multipart,
) -> Result<Response, ApiError> {
    let mut file = None;
    let mut model = None;
    let mut language = None;
    let mut format = ResponseFormat::Json;
    while let Some(field) = multipart.next_field().await? {
        let name = field.name().unwrap_or_default().to_owned();
        match name.as_str() {
            "file" => file = Some(field.bytes().await?),
            "model" => model = Some(field.text().await?),
            "language" => language = Some(field.text().await?).filter(|l| !l.is_empty()),
            "response_format" => {
                format = match field.text().await?.as_str() {
                    "json" => ResponseFormat::Json,
                    "text" => ResponseFormat::Text,
                    "verbose_json" => ResponseFormat::VerboseJson,
                    other => {
                        return Err(ApiError::invalid(
                            "response_format",
                            format!(
                                "response_format `{other}` is not supported; use json, text or verbose_json"
                            ),
                        ));
                    }
                }
            }
            "stream" if field.text().await? == "true" => {
                return Err(ApiError::invalid(
                    "stream",
                    "streaming transcription is not supported yet",
                ));
            }
            // Other OpenAI fields (prompt, temperature, ...) are accepted and ignored.
            _ => {}
        }
    }
    let file = file.ok_or_else(|| ApiError::invalid("file", "missing `file`"))?;
    let model_id = model.ok_or_else(|| ApiError::invalid("model", "missing `model`"))?;
    let manifest = find_model_for(&models, &model_id, Task::Stt, "speech-to-text")?;
    if let Some(language) = &language
        && !manifest.languages.contains(language)
    {
        return Err(ApiError::invalid(
            "language",
            format!("model `{model_id}` does not list language `{language}`"),
        ));
    }
    if language.is_none() && !manifest.capabilities.contains_key("language_detection") {
        return Err(ApiError::invalid(
            "language",
            format!("model `{model_id}` does not detect the language; send `language`"),
        ));
    }
    let max_seconds = manifest.max_audio_seconds;

    // Dropped with this future, which happens when the client disconnects: the blocking
    // work below then sees the flag and stops.
    let cancel = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let flag = cancel.0.clone();
    let (stt, in_use) = models
        .speech_to_text(&model_id)
        .await
        .map_err(ApiError::unavailable)?;
    let (transcript, duration) = tokio::task::spawn_blocking(move || {
        let _in_use = in_use;
        let samples = audio::decode(&file, &flag)?;
        drop(file);
        let duration = samples.len() as f64 / f64::from(crate::INPUT_SAMPLE_RATE);
        if let Some(max) = max_seconds
            && duration > max
        {
            return Err(ApiError::invalid(
                "file",
                format!("audio is {duration:.1} seconds; this model takes at most {max} seconds"),
            ));
        }
        let transcript = stt
            .transcribe(&samples, language.as_deref(), &flag)
            .map_err(ApiError::internal)?;
        Ok::<_, ApiError>((transcript, duration))
    })
    .await
    .map_err(ApiError::internal)??;
    drop(cancel);

    Ok(match format {
        ResponseFormat::Json => Json(json!({"text": transcript.text})).into_response(),
        ResponseFormat::Text => (
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            transcript.text,
        )
            .into_response(),
        ResponseFormat::VerboseJson => {
            let segments: Vec<Value> = transcript
                .segments
                .iter()
                .enumerate()
                .map(|(id, s)| json!({"id": id, "start": s.start, "end": s.end, "text": s.text}))
                .collect();
            Json(json!({
                "task": "transcribe",
                "language": transcript.language,
                "duration": duration,
                "text": transcript.text,
                "segments": segments,
            }))
            .into_response()
        }
    })
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// An error in OpenAI's shape: `{"error": {"message", "type", "param", "code"}}`.
struct ApiError {
    status: StatusCode,
    message: String,
    param: Option<&'static str>,
    code: Option<&'static str>,
    /// Sent as `Retry-After`, for a condition that passes.
    retry_after: bool,
}

impl ApiError {
    fn invalid(param: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            param: Some(param),
            code: None,
            retry_after: false,
        }
    }

    /// A model that cannot be used now: 503 when it is busy, still starting, or there is no
    /// memory for it, otherwise an internal error.
    fn unavailable(error: UseError) -> Self {
        let (message, retry_after) = match error {
            UseError::Busy => ("the model is busy; try again shortly".to_owned(), true),
            UseError::Starting => (
                "the model is still starting; try again shortly".to_owned(),
                true,
            ),
            UseError::Start(e @ (StartError::NoRoom { .. } | StartError::Closed)) => {
                (e.to_string(), false)
            }
            UseError::Start(StartError::Failed(e)) => return Self::internal(e),
        };
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message,
            param: None,
            code: None,
            retry_after,
        }
    }

    /// Logs the whole error; the client gets a generic message, since the error can
    /// carry local paths.
    fn internal(error: impl std::fmt::Display) -> Self {
        eprintln!("internal error: {:?}", format!("{error:#}"));
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: "internal server error".to_owned(),
            param: None,
            code: None,
            retry_after: false,
        }
    }
}

impl From<MultipartError> for ApiError {
    fn from(error: MultipartError) -> Self {
        Self {
            status: error.status(),
            message: error.body_text(),
            param: None,
            code: None,
            retry_after: false,
        }
    }
}

impl From<JsonRejection> for ApiError {
    fn from(error: JsonRejection) -> Self {
        // Malformed JSON and wrong field types are the client's mistake, as OpenAI reports them.
        let status = match error.status() {
            StatusCode::UNSUPPORTED_MEDIA_TYPE | StatusCode::PAYLOAD_TOO_LARGE => error.status(),
            _ => StatusCode::BAD_REQUEST,
        };
        Self {
            status,
            message: error.body_text(),
            param: None,
            code: None,
            retry_after: false,
        }
    }
}

impl From<AudioError> for ApiError {
    fn from(error: AudioError) -> Self {
        let status = match error {
            AudioError::Io(_) => return Self::internal(error),
            AudioError::FfmpegMissing => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            // Cancelled only happens once the client is gone and never sees the reply.
            AudioError::Undecodable
            | AudioError::TooShort
            | AudioError::TooLong
            | AudioError::Cancelled => StatusCode::BAD_REQUEST,
        };
        Self {
            status,
            message: error.to_string(),
            param: Some("file"),
            code: None,
            retry_after: false,
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.status.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        };
        let body = json!({"error": {
            "message": self.message,
            "type": kind,
            "param": self.param,
            "code": self.code,
        }});
        let mut response = (self.status, Json(body)).into_response();
        if self.retry_after {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, RETRY_AFTER_S.into());
        }
        response
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::standin::Standins;

    /// Serve stand-in models on a free port; returns the base URL.
    async fn serve(models: Arc<ModelManager>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, router(models)).await });
        base
    }

    async fn speak(base: &str, body: Value) -> reqwest::Response {
        reqwest::Client::new()
            .post(format!("{base}/v1/audio/speech"))
            .json(&body)
            .send()
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn speech_streams_wav_and_hides_worker_errors() {
        let (standins, registry) = Standins::new("gateway", &[("tone", 10, &[])]);
        let models = Arc::new(ModelManager::new(registry, 100, standins.dir.clone()));
        let base = serve(models.clone()).await;

        let wav = speak(
            &base,
            json!({"model": "tone", "input": "hi", "voice": "tone"}),
        )
        .await;
        assert_eq!(wav.status(), StatusCode::OK);
        assert_eq!(wav.headers()[header::CONTENT_TYPE], "audio/wav");
        let wav = wav.bytes().await.unwrap();
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(wav.len(), 44 + 48_000);

        let pcm = json!({"model": "tone", "input": "hi", "voice": {"id": "Tone"}, "response_format": "pcm"});
        assert_eq!(speak(&base, pcm).await.bytes().await.unwrap().len(), 48_000);

        // The stand-in answers voice `fail` with a 500 naming a path.
        let failed = speak(
            &base,
            json!({"model": "tone", "input": "hi", "voice": "fail"}),
        )
        .await;
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = failed.text().await.unwrap();
        assert!(!body.contains("secret"), "{body}");
        models.shutdown().await;
    }

    #[tokio::test]
    async fn a_bad_speech_request_is_rejected_before_any_worker_starts() {
        let (standins, registry) = Standins::new("gateway-bad", &[("tone", 10, &[])]);
        let models = Arc::new(ModelManager::new(registry, 100, standins.dir.clone()));
        let base = serve(models.clone()).await;
        let long = "a".repeat(MAX_SPEECH_CHARS + 1);
        let at_limit = "अ".repeat(MAX_SPEECH_CHARS);
        for (field, value) in [
            ("input", json!("  ")),
            ("input", json!(long)),
            ("voice", json!("alloy")),
            ("language", json!("hi")),
            ("speed", json!(1.5)),
            ("response_format", json!("mp3")),
            ("instructions", json!("whisper")),
            ("stream_format", json!("sse")),
            ("voice", json!(7)),
        ] {
            let mut body = json!({"model": "tone", "input": "hi", "voice": "Tone"});
            body[field] = value;
            let response = speak(&base, body).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{field}");
        }
        let missing = speak(
            &base,
            json!({"model": "nope", "input": "hi", "voice": "Tone"}),
        )
        .await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        assert!(standins.pids("tone").is_empty(), "a worker started");

        // Exactly the limit, counted in characters rather than bytes, is accepted.
        let body = json!({"model": "tone", "input": at_limit, "voice": "Tone", "speed": 1.0});
        assert_eq!(speak(&base, body).await.status(), StatusCode::OK);
        models.shutdown().await;
    }
}
