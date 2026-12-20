//! The HTTP API: OpenAI-compatible audio endpoints plus VoxBridge's registry listing.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::extract::multipart::MultipartError;
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};

use crate::audio::{self, AudioError};
use crate::manager::ModelManager;
use crate::registry::Task;

/// OpenAI's own upload limit for transcription.
const MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024;

pub fn router(models: Arc<ModelManager>) -> Router {
    Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/v1/audio/models", get(list_models))
        .route("/v1/audio/transcriptions", post(transcribe))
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
                "backends": m.backends.iter().map(|b| json!({
                    "platform": b.platform,
                    "runtime": b.runtime,
                    "quantization": b.quantization,
                })).collect::<Vec<_>>(),
                // Whether the model has a backend for the platform this server runs on.
                "available": m.backend_here().is_some(),
                "loaded": models.is_loaded(&m.id),
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data}))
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

    let manifest = models.registry().get(&model_id).ok_or_else(|| ApiError {
        status: StatusCode::NOT_FOUND,
        message: format!("model `{model_id}` does not exist"),
        param: Some("model"),
        code: Some("model_not_found"),
    })?;
    if !manifest.has_task(Task::Stt) {
        return Err(ApiError::invalid(
            "model",
            format!("model `{model_id}` does not do speech-to-text"),
        ));
    }
    if manifest.backend_here().is_none() {
        return Err(ApiError::invalid(
            "model",
            format!("model `{model_id}` has not been run on this server's platform"),
        ));
    }
    if let Some(language) = &language
        && !manifest.languages.contains(language)
    {
        return Err(ApiError::invalid(
            "language",
            format!("model `{model_id}` does not list language `{language}`"),
        ));
    }

    // Dropped with this future, which happens when the client disconnects: the blocking
    // work below then sees the flag and stops.
    let cancel = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let flag = cancel.0.clone();
    let (stt, turn) = models
        .speech_to_text(&model_id)
        .await
        .map_err(ApiError::internal)?;
    let (transcript, duration) = tokio::task::spawn_blocking(move || {
        let _turn = turn;
        let samples = audio::decode(&file, &flag)?;
        drop(file);
        let duration = samples.len() as f64 / f64::from(crate::INPUT_SAMPLE_RATE);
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
}

impl ApiError {
    fn invalid(param: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
            param: Some(param),
            code: None,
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
        (self.status, Json(body)).into_response()
    }
}
