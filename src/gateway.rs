//! The HTTP API: OpenAI-compatible audio endpoints plus VoxBridge's registry listing.

use std::net::{IpAddr, SocketAddr};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow, bail};
use axum::body::{Body, BodyDataStream, Bytes, HttpBody};
use axum::extract::multipart::MultipartError;
use axum::extract::multipart::MultipartRejection;
use axum::extract::rejection::{JsonRejection, QueryRejection};
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, Request, State};
use axum::http::uri::Authority;
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc;

use crate::adapter::{Reference, Speech, SpeechError};
use crate::audio::{self, AudioError};
use crate::manager::{InUse, ModelManager, UseError};
use crate::realtime;
use crate::registry::{Manifest, Task};
use crate::segment;
use crate::supervisor::StartError;
use crate::vad::{Detector, FRAME};
use crate::voices::{self, Refusal, Voices};

/// OpenAI's own upload limit for transcription.
const MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024;

/// OpenAI's own limit on the text of one speech request, in characters.
const MAX_SPEECH_CHARS: usize = 4096;

/// The longest `instructions` a model with the `instructions` capability takes, in characters:
/// several times the model cards' own descriptions of a voice, which run to two or three hundred.
const MAX_INSTRUCTIONS_CHARS: usize = 1000;

/// A speech request is a small JSON object: 4096 characters fit even when every one is escaped.
const MAX_SPEECH_BODY_BYTES: usize = 64 * 1024;

/// A client that accepts no audio for this long is given up on, and its model freed.
const CLIENT_STALL: Duration = Duration::from_secs(if cfg!(test) { 1 } else { 30 });

/// The longest one synthesis may stream. Maya 2's longest output for the longest input is about
/// 22 minutes, generated at about real time; a client playing it as it arrives reads that slowly.
const SYNTHESIS_CAP: Duration = Duration::from_secs(if cfg!(test) { 6 } else { 30 * 60 });

/// How much of an encoder's stderr is kept for the log; the rest is read and dropped.
const STDERR_KEPT: u64 = 4096;

/// Seconds a client told to try again should wait.
const RETRY_AFTER_S: u64 = 10;

/// After a request is answered without reading all of its body (refused by the guard, or over
/// a size limit), the rest is read and dropped for at most this long and this many bytes, so the
/// client, still sending, gets to read the answer instead of a reset connection.
const DRAIN_TIME: Duration = Duration::from_secs(if cfg!(test) { 2 } else { 10 });
const DRAIN_BYTES: usize = 4 * MAX_UPLOAD_BYTES;

/// Response header: milliseconds the request waited for its model to be loaded, 0 when it was
/// in memory already. On every transcription and speech response that has a model. A
/// transcription cut into pieces adds the loading of its voice activity detector.
const LOAD_MS: &str = "voxbridge-load-ms";

/// Response headers on `pcm` speech: samples a second and channels. OpenAI's `pcm` carries no
/// description, and `audio/L16;rate=` would claim big-endian samples.
const SAMPLE_RATE: &str = "voxbridge-sample-rate";
const CHANNELS: &str = "voxbridge-channels";

/// OpenAI's limit on a consent recording or a voice sample.
const MAX_RECORDING_BYTES: usize = 10 * 1024 * 1024;

/// A voice sample, in seconds: OpenAI asks for at least five seconds of speech and takes up to
/// 60; Maya 2's port asks for 3 to 10. Every second is sent with every synthesis in the voice.
const SAMPLE_SECONDS: (f64, f64) = (3.0, 30.0);

/// A consent recording, in seconds: one spoken statement.
const CONSENT_SECONDS: (f64, f64) = (1.0, 60.0);

/// Quieter than this throughout (-60 dBFS RMS) is no recording of anyone.
const SILENCE_RMS: f32 = 0.001;

/// Speech the voice activity detector must find in a consent recording and in a voice sample, in
/// seconds: a consent statement is several seconds of speech, and OpenAI asks a sample for five.
/// A tone, noise or silence holds none.
const CONSENT_SPEECH_SECONDS: f64 = 1.0;
const SAMPLE_SPEECH_SECONDS: f64 = 2.0;

/// A 32 ms frame is speech at this probability or above: live sessions' default threshold.
const SPEECH_PROBABILITY: f32 = 0.5;

/// Makes a fresh voice activity detector: Silero, as live sessions load it, in the server; a
/// stand-in in tests.
pub type Detectors = Arc<
    dyn Fn() -> futures_util::future::BoxFuture<'static, anyhow::Result<Box<dyn Detector>>>
        + Send
        + Sync,
>;

pub fn router(models: Arc<ModelManager>, voices: Arc<Voices>, access: Access) -> Router {
    let engines = models.clone();
    let detectors: Detectors = Arc::new(move || {
        let engines = engines.clone();
        Box::pin(async move { realtime::Engines::detector(&*engines).await })
    });
    router_with(models, voices, detectors, access)
}

/// As [`router`], with the voice activity detector given.
fn router_with(
    models: Arc<ModelManager>,
    voices: Arc<Voices>,
    detectors: Detectors,
    access: Access,
) -> Router {
    let recordings = DefaultBodyLimit::max(MAX_RECORDING_BYTES + 64 * 1024);
    let api = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/v1/audio/models", get(list_models))
        .route(
            "/v1/audio/voices",
            get(list_voices).post(create_voice).layer(recordings),
        )
        .route("/v1/audio/voices/{id}", axum::routing::delete(delete_voice))
        .route(
            "/v1/audio/voice_consents",
            get(list_consents).post(create_consent).layer(recordings),
        )
        .route(
            "/v1/audio/voice_consents/{id}",
            get(get_consent).post(rename_consent).delete(delete_consent),
        )
        .route("/v1/audio/transcriptions", post(transcribe))
        .route(
            "/v1/audio/speech",
            post(speak).layer(DefaultBodyLimit::max(MAX_SPEECH_BODY_BYTES)),
        )
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .method_not_allowed_fallback(|| async {
            ApiError {
                status: StatusCode::METHOD_NOT_ALLOWED,
                message: "this path does not take that method".to_owned(),
                param: None,
                code: None,
                retry_after: false,
            }
        })
        .layer(Extension(voices))
        .layer(Extension(detectors))
        .with_state(models.clone())
        .merge(realtime::router(models, realtime::Limits::default()));
    guard(api, access)
}

/// Who may reach the server. It has no API key, so a web page open in the user's browser could
/// otherwise call it: browsers send cross-site multipart POSTs without asking, and never apply
/// the same-origin policy to WebSockets. A page's requests carry `Origin`; a DNS-rebinding page
/// reaches loopback under its own host name.
#[derive(Clone, Debug)]
pub struct Access {
    /// The address the server listens on.
    pub bound: SocketAddr,
    /// Web page origins allowed to call the API, as browsers send them: `http://localhost:3000`.
    pub origins: Vec<String>,
}

impl Access {
    /// Bound beyond this machine: the operator chose to expose the server, so any host name is
    /// accepted.
    pub fn exposed(&self) -> bool {
        !self.bound.ip().is_loopback()
    }

    fn check(&self, headers: &HeaderMap) -> Result<(), ApiError> {
        // The `openai`, LiveKit and Pipecat clients send no `Origin`; browsers always do.
        if let Some(origin) = headers.get(header::ORIGIN) {
            let origin = origin.to_str().unwrap_or_default();
            if !self.origins.iter().any(|o| o.eq_ignore_ascii_case(origin)) {
                return Err(ApiError::forbidden(
                    "origin_not_allowed",
                    "requests from web pages are refused unless the server is started with \
                     `--allow-origin <origin>`",
                ));
            }
        }
        if self.exposed() {
            return Ok(());
        }
        // A browser always sends `Host`; a request without one is no rebinding page.
        let Some(host) = headers.get(header::HOST) else {
            return Ok(());
        };
        let local = host
            .to_str()
            .ok()
            .and_then(|host| host.parse::<Authority>().ok())
            .is_some_and(|host| {
                let name = host.host().trim_start_matches('[').trim_end_matches(']');
                host.port_u16().unwrap_or(80) == self.bound.port()
                    && (name.eq_ignore_ascii_case("localhost")
                        || name.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback()))
            });
        if local {
            Ok(())
        } else {
            Err(ApiError::forbidden(
                "host_not_allowed",
                "this server answers only to `localhost` or a loopback address on its own port",
            ))
        }
    }
}

/// Every route behind the `Origin` and `Host` checks of `access`. A request answered before its
/// body was read, here or by a size limit, has the rest drained (see [`DrainOnDrop`]).
pub fn guard(router: Router, access: Access) -> Router {
    router.layer(middleware::from_fn_with_state(
        Arc::new(access),
        async |State(access): State<Arc<Access>>, request: Request, next: Next| {
            let request = drain_on_drop(request);
            match access.check(request.headers()) {
                Ok(()) => next.run(request).await,
                Err(error) => error.into_response(),
            }
        },
    ))
}

/// `request` with a body that is drained if dropped unread. A client that waits for
/// `100 Continue` has sent nothing until the body is first read, so is not asked for it then.
fn drain_on_drop(request: Request) -> Request {
    if request.body().is_end_stream() {
        return request;
    }
    let waits = request
        .headers()
        .get(header::EXPECT)
        .is_some_and(|v| v.as_bytes().eq_ignore_ascii_case(b"100-continue"));
    request.map(|body| {
        Body::from_stream(DrainOnDrop {
            body: Some(body.into_data_stream()),
            drain: !waits,
        })
    })
}

/// A request body that, dropped before its end, reads and discards the rest on a task of its
/// own, for at most [`DRAIN_TIME`] and [`DRAIN_BYTES`]. Hyper writes the answer meanwhile, so a
/// client that sends its whole upload before reading, as most do, reads the answer rather
/// than a reset; a client that sends more or slower is cut off as before.
// ponytail: an upload more than [`DRAIN_BYTES`] past where reading stopped, or slower than
// [`DRAIN_TIME`] allows, still ends in a reset for a client that reads only once it has sent.
struct DrainOnDrop {
    /// `None` once ended.
    body: Option<BodyDataStream>,
    drain: bool,
}

impl futures_util::Stream for DrainOnDrop {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let Some(body) = self.body.as_mut() else {
            return std::task::Poll::Ready(None);
        };
        let next = body.poll_next_unpin(cx);
        self.drain = true;
        if let std::task::Poll::Ready(None | Some(Err(_))) = &next {
            self.body = None;
        }
        next
    }
}

impl Drop for DrainOnDrop {
    fn drop(&mut self) {
        let Some(mut body) = self.body.take().filter(|_| self.drain) else {
            return;
        };
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        runtime.spawn(tokio::time::timeout(DRAIN_TIME, async move {
            let mut drained = 0;
            while let Some(Ok(chunk)) = body.next().await {
                drained += chunk.len();
                if drained > DRAIN_BYTES {
                    break;
                }
            }
        }));
    }
}

/// The limits every request is held to, whatever the model, as `GET /v1/audio/models` states
/// them so clients need not copy them.
fn server_limits() -> Value {
    json!({
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "min_audio_seconds": audio::MIN_AUDIO_SECONDS,
        "max_audio_seconds": audio::MAX_AUDIO_SECONDS,
        "max_speech_input_chars": MAX_SPEECH_CHARS,
        "max_speech_body_bytes": MAX_SPEECH_BODY_BYTES,
        "max_instructions_chars": MAX_INSTRUCTIONS_CHARS,
        // Stored voices: the consent recording and voice sample uploads, and the store's bounds.
        "max_recording_bytes": MAX_RECORDING_BYTES,
        "min_consent_seconds": CONSENT_SECONDS.0,
        "max_consent_seconds": CONSENT_SECONDS.1,
        "min_voice_sample_seconds": SAMPLE_SECONDS.0,
        "max_voice_sample_seconds": SAMPLE_SECONDS.1,
        "max_consents": voices::MAX_ENTRIES,
        "max_voices": voices::MAX_ENTRIES,
        "max_voice_name_chars": voices::MAX_NAME_CHARS,
        "max_voice_transcript_chars": voices::MAX_TRANSCRIPT_CHARS,
    })
}

async fn list_models(State(models): State<Arc<ModelManager>>) -> Json<Value> {
    let data: Vec<Value> = models
        .registry()
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                // The weights served, pinned: what a measurement of this model measured.
                "repository": m.repository,
                "revision": m.revision,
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
                    // Footprint and speed from a run on that platform; null until measured.
                    "measured": b.measured,
                })).collect::<Vec<_>>(),
                // Whether a transcription must name `language`.
                "requires_language": m.requires_language(),
                // The longest audio taken, the server's cap included; null for a model that
                // takes no audio.
                "max_audio_seconds": m.effective_max_audio_seconds(),
                // Whether this server serves the model, and if not, why.
                "available": m.backend_here().is_some(),
                "unavailable_reason": m.unavailable_here(),
                "loaded": models.is_loaded(&m.id),
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data, "server_limits": server_limits()}))
}

#[derive(Deserialize)]
struct VoicesQuery {
    model: Option<String>,
}

/// Every model's own voices, or those of `?model=`, each `"object": "voice"` with its `model`;
/// then the stored voices, in OpenAI's `audio.voice` shape, unless `?model=` names a model that
/// cannot speak in them. Neither recordings nor consents are listed here.
async fn list_voices(
    State(models): State<Arc<ModelManager>>,
    Extension(voices): Extension<Arc<Voices>>,
    query: Result<Query<VoicesQuery>, QueryRejection>,
) -> Result<Json<Value>, ApiError> {
    let Query(query) = query?;
    let clones = match &query.model {
        Some(id) => clones(find_model(&models, id)?),
        None => true,
    };
    let mut data: Vec<Value> = models
        .registry()
        .iter()
        .filter(|m| query.model.as_ref().is_none_or(|id| *id == m.id))
        .flat_map(|m| {
            m.voices
                .iter()
                .map(|v| json!({"id": v, "object": "voice", "model": m.id}))
        })
        .collect();
    if clones {
        let stored = blocking(move || Ok(voices.voices()?)).await?;
        data.extend(stored.iter().map(voice_object));
    }
    Ok(Json(json!({"object": "list", "data": data})))
}

/// Whether `manifest` declares that it speaks in stored voices.
fn clones(manifest: &Manifest) -> bool {
    manifest.capabilities.contains_key("voice_cloning")
}

/// OpenAI's `Voice` object. The consent it was made under, its transcript and its sample stay
/// out of every response.
fn voice_object(voice: &voices::Voice) -> Value {
    json!({
        "id": voice.id,
        "object": "audio.voice",
        "type": "audio_sample",
        "name": voice.name,
        "created_at": voice.created_at,
    })
}

/// OpenAI's `VoiceConsent` object. The recording stays out of every response.
fn consent_object(consent: &voices::Consent) -> Value {
    json!({
        "id": consent.id,
        "object": "audio.voice_consent",
        "name": consent.name,
        "language": consent.language,
        "created_at": consent.created_at,
    })
}

/// A recording uploaded for the store: decoded through the same path as any upload, to mono at
/// the store's rate, and refused unless it lasts within `seconds` and is not silent.
async fn recording(
    bytes: Option<Bytes>,
    field: &'static str,
    seconds: (f64, f64),
) -> Result<Vec<f32>, ApiError> {
    let bytes = bytes.ok_or_else(|| ApiError::invalid(field, format!("missing `{field}`")))?;
    if bytes.len() > MAX_RECORDING_BYTES {
        return Err(ApiError {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            message: format!(
                "`{field}` is larger than {} MiB",
                MAX_RECORDING_BYTES / (1024 * 1024)
            ),
            param: Some(field),
            code: None,
            retry_after: false,
        });
    }
    let (shortest, longest) = seconds;
    let cancel = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let flag = cancel.0.clone();
    // Decoding stops a second past the longest allowed, not at the 30 minutes a transcription
    // may run to: a small, low-bitrate file must not unpack into hundreds of megabytes.
    let most = longest as usize + 1;
    let decoded = tokio::task::spawn_blocking(move || {
        audio::decode_at(&bytes, voices::SAMPLE_RATE, most, &flag)
    })
    .await
    .map_err(ApiError::internal)?;
    drop(cancel);
    let samples = match decoded {
        Err(AudioError::TooLong(_)) => {
            return Err(ApiError::invalid(
                field,
                format!("`{field}` is longer than {longest} seconds"),
            ));
        }
        decoded => decoded.map_err(|e| ApiError {
            param: Some(field),
            ..ApiError::from(e)
        })?,
    };
    let duration = samples.len() as f64 / f64::from(voices::SAMPLE_RATE);
    if !(shortest..=longest).contains(&duration) {
        return Err(ApiError::invalid(
            field,
            format!("`{field}` is {duration:.1} seconds; it must be {shortest} to {longest}"),
        ));
    }
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
    if rms < SILENCE_RMS {
        return Err(ApiError::invalid(field, format!("`{field}` is silent")));
    }
    Ok(samples)
}

/// `samples`, if the voice activity detector finds at least `least` seconds of speech in them.
/// This is all VoxBridge checks of a recording's content: not what is said, nor who says it.
async fn speech(
    detectors: &Detectors,
    samples: Vec<f32>,
    field: &'static str,
    least: f64,
) -> Result<Vec<f32>, ApiError> {
    let mut detector = detectors().await.map_err(|e| ApiError {
        status: StatusCode::SERVICE_UNAVAILABLE,
        message: format!(
            "consents and voices are refused here: confirming that `{field}` holds speech needs \
             a voice activity detector, and none could be loaded: {e:#}"
        ),
        param: None,
        code: None,
        retry_after: false,
    })?;
    let (samples, frames) = blocking(move || {
        let mut resampled = Vec::with_capacity(samples.len() * 2 / 3 + 1);
        let mut resampler = realtime::Resampler::new();
        resampler.push(&samples, &mut resampled);
        let mut frames = 0;
        for frame in resampled.as_chunks::<FRAME>().0 {
            let probability = detector
                .speech_probability(frame)
                .map_err(ApiError::internal)?;
            frames += usize::from(probability >= SPEECH_PROBABILITY);
        }
        Ok((samples, frames))
    })
    .await?;
    let found = (frames * FRAME) as f64 / f64::from(crate::INPUT_SAMPLE_RATE);
    if found < least {
        return Err(ApiError::invalid(
            field,
            format!(
                "`{field}` holds {found:.1} seconds of speech; it needs at least {least}: a \
                 recording of the speaker talking"
            ),
        ));
    }
    Ok(samples)
}

/// A label: present, not blank, at most [`voices::MAX_NAME_CHARS`].
fn label(name: Option<String>) -> Result<String, ApiError> {
    let name = name.filter(|n| !n.trim().is_empty());
    let name = name.ok_or_else(|| ApiError::invalid("name", "missing `name`"))?;
    if name.chars().count() > voices::MAX_NAME_CHARS {
        return Err(ApiError::invalid(
            "name",
            format!(
                "`name` is longer than {} characters",
                voices::MAX_NAME_CHARS
            ),
        ));
    }
    Ok(name)
}

fn full(kind: &str) -> ApiError {
    ApiError::invalid(
        "name",
        format!(
            "the store holds {} {kind} already; delete one first",
            voices::MAX_ENTRIES
        ),
    )
}

/// `POST /v1/audio/voice_consents`, multipart: `name`, `language` (BCP 47) and `recording`, the
/// speaker reading a consent statement. VoxBridge keeps the recording as evidence and checks only
/// that it holds speech: not what it says, nor whose voice it is.
async fn create_consent(
    Extension(voices): Extension<Arc<Voices>>,
    Extension(detectors): Extension<Detectors>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Json<Value>, ApiError> {
    let mut multipart = multipart?;
    let (mut name, mut language, mut file) = (None, None, None);
    while let Some(field) = multipart.next_field().await? {
        match field.name().unwrap_or_default() {
            "name" => name = Some(field.text().await?),
            "language" => language = Some(field.text().await?),
            "recording" => file = Some(field.bytes().await?),
            _ => {}
        }
    }
    let name = label(name)?;
    let language = language.unwrap_or_default();
    // BCP 47: subtags of letters and digits joined by `-`; RFC 5646 bounds a tag at 35.
    let tag = !language.is_empty()
        && language.len() <= 35
        && language
            .split('-')
            .all(|t| (1..=8).contains(&t.len()) && t.bytes().all(|b| b.is_ascii_alphanumeric()));
    if !tag {
        return Err(ApiError::invalid(
            "language",
            "`language` must be a BCP 47 tag, such as `en-US` or `hi`",
        ));
    }
    let samples = recording(file, "recording", CONSENT_SECONDS).await?;
    let samples = speech(&detectors, samples, "recording", CONSENT_SPEECH_SECONDS).await?;
    let consent = blocking(move || {
        voices
            .create_consent(&name, &language, &samples)
            .map_err(|e| match e {
                Refusal::Full => full("consents"),
                Refusal::Io(e) => ApiError::internal(e),
                Refusal::NotFound | Refusal::NoConsent => unreachable!("a new consent"),
            })
    })
    .await?;
    Ok(Json(consent_object(&consent)))
}

#[derive(Deserialize)]
struct ListQuery {
    after: Option<String>,
    limit: Option<usize>,
}

/// `GET /v1/audio/voice_consents`: OpenAI's cursor page, oldest first.
async fn list_consents(
    Extension(voices): Extension<Arc<Voices>>,
    query: Result<Query<ListQuery>, QueryRejection>,
) -> Result<Json<Value>, ApiError> {
    let Query(query) = query?;
    let limit = query.limit.unwrap_or(20);
    if !(1..=100).contains(&limit) {
        return Err(ApiError::invalid("limit", "`limit` must be 1 to 100"));
    }
    let all = blocking(move || Ok(voices.consents()?)).await?;
    // Ids sort in creation order, so a cursor whose consent has since been deleted still places
    // the page.
    let start = match &query.after {
        Some(after) => all.partition_point(|c| c.id <= *after),
        None => 0,
    };
    let page = &all[start..(start + limit).min(all.len())];
    Ok(Json(json!({
        "object": "list",
        "data": page.iter().map(consent_object).collect::<Vec<_>>(),
        "first_id": page.first().map(|c| &c.id),
        "last_id": page.last().map(|c| &c.id),
        "has_more": start + page.len() < all.len(),
    })))
}

/// Why a stored voice cannot be spoken in, as the API says it.
fn unusable(voice: &str, refusal: Refusal) -> ApiError {
    match refusal {
        Refusal::NotFound | Refusal::Full => ApiError::not_found(
            "voice",
            "voice_not_found",
            format!("voice `{voice}` does not exist"),
        ),
        Refusal::NoConsent => ApiError::invalid(
            "voice",
            format!("voice `{voice}` has no complete consent record; it cannot be used"),
        ),
        Refusal::Io(e) => ApiError::internal(e),
    }
}

fn no_consent(id: &str) -> ApiError {
    ApiError::not_found(
        "consent_id",
        "consent_not_found",
        format!("consent `{id}` does not exist"),
    )
}

async fn get_consent(
    Extension(voices): Extension<Arc<Voices>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let consent = blocking(move || voices.consent(&id).ok_or_else(|| no_consent(&id))).await?;
    Ok(Json(consent_object(&consent)))
}

#[derive(Deserialize)]
struct Rename {
    name: Option<String>,
}

/// `POST /v1/audio/voice_consents/{id}`: a new label; nothing else of a consent changes.
async fn rename_consent(
    Extension(voices): Extension<Arc<Voices>>,
    Path(id): Path<String>,
    body: Result<Json<Rename>, JsonRejection>,
) -> Result<Json<Value>, ApiError> {
    let name = label(body?.0.name)?;
    let consent = blocking(move || {
        voices.rename_consent(&id, &name).map_err(|e| match e {
            Refusal::Io(e) => ApiError::internal(e),
            _ => no_consent(&id),
        })
    })
    .await?;
    Ok(Json(consent_object(&consent)))
}

/// `DELETE /v1/audio/voice_consents/{id}`: the consent, its recording, and every voice made
/// under it, with their samples. This is how consent is revoked. Its audit lines are written if
/// they can be; a deletion never fails for want of them.
async fn delete_consent(
    Extension(voices): Extension<Arc<Voices>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let id = blocking(move || match voices.delete_consent(&id)? {
        true => Ok(id),
        false => Err(no_consent(&id)),
    })
    .await?;
    Ok(Json(
        json!({"id": id, "deleted": true, "object": "audio.voice_consent"}),
    ))
}

/// `POST /v1/audio/voices`, multipart: `name`, `consent` (a consent's id) and `audio_sample`,
/// the same speaker, as OpenAI's; `type`, if sent, must be `audio_sample`. VoxBridge's
/// extension fields `transcript`, what the sample says, and `language`, its ISO 639-1 code,
/// let a model follow the sample more closely; one needs the other.
async fn create_voice(
    Extension(voices): Extension<Arc<Voices>>,
    Extension(detectors): Extension<Detectors>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Json<Value>, ApiError> {
    let mut multipart = multipart?;
    let (mut name, mut consent, mut file) = (None, None, None);
    let (mut transcript, mut language) = (None, None);
    while let Some(field) = multipart.next_field().await? {
        match field.name().unwrap_or_default() {
            "name" => name = Some(field.text().await?),
            "consent" => consent = Some(field.text().await?),
            "audio_sample" => file = Some(field.bytes().await?),
            "transcript" => transcript = Some(field.text().await?).filter(|t| !t.trim().is_empty()),
            "language" => language = Some(field.text().await?).filter(|l| !l.is_empty()),
            "type" => {
                let kind = field.text().await?;
                if kind != "audio_sample" {
                    return Err(ApiError::invalid(
                        "type",
                        format!(
                            "`type` `{kind}` is not supported; voices are made from audio samples"
                        ),
                    ));
                }
            }
            _ => {}
        }
    }
    let name = label(name)?;
    let consent = consent.ok_or_else(|| ApiError::invalid("consent", "missing `consent`"))?;
    let transcript = match (transcript, language) {
        (None, None) => None,
        (Some(text), Some(language)) => {
            if text.chars().count() > voices::MAX_TRANSCRIPT_CHARS {
                return Err(ApiError::invalid(
                    "transcript",
                    format!(
                        "`transcript` is longer than {} characters",
                        voices::MAX_TRANSCRIPT_CHARS
                    ),
                ));
            }
            if !(2..=3).contains(&language.len())
                || !language.bytes().all(|b| b.is_ascii_lowercase())
            {
                return Err(ApiError::invalid(
                    "language",
                    "`language` must be an ISO 639-1 code, such as `hi`",
                ));
            }
            Some((text, language))
        }
        (Some(_), None) => {
            return Err(ApiError::invalid(
                "language",
                "`transcript` needs `language`",
            ));
        }
        (None, Some(_)) => {
            return Err(ApiError::invalid(
                "transcript",
                "`language` needs `transcript`",
            ));
        }
    };
    let samples = recording(file, "audio_sample", SAMPLE_SECONDS).await?;
    let samples = speech(&detectors, samples, "audio_sample", SAMPLE_SPEECH_SECONDS).await?;
    let voice = blocking(move || {
        let transcript = transcript.as_ref().map(|(t, l)| (t.as_str(), l.as_str()));
        voices
            .create_voice(&name, &consent, &samples, transcript)
            .map_err(|e| match e {
                Refusal::NotFound | Refusal::NoConsent => {
                    ApiError::invalid("consent", format!("consent `{consent}` does not exist"))
                }
                Refusal::Full => full("voices"),
                Refusal::Io(e) => ApiError::internal(e),
            })
    })
    .await?;
    Ok(Json(voice_object(&voice)))
}

/// `DELETE /v1/audio/voices/{id}`: the voice and its sample. Its consent stays, as OpenAI's
/// does, and can still authorise new voices; deleting the consent deletes its voices too.
async fn delete_voice(
    Extension(voices): Extension<Arc<Voices>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let id = blocking(move || match voices.delete_voice(&id)? {
        true => Ok(id),
        false => Err(ApiError::not_found(
            "voice_id",
            "voice_not_found",
            format!("voice `{id}` does not exist"),
        )),
    })
    .await?;
    Ok(Json(
        json!({"id": id, "deleted": true, "object": "audio.voice.deleted"}),
    ))
}

/// Run store work, which touches the disk, off the async threads.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(ApiError::internal)?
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

#[derive(Clone, Copy, PartialEq)]
enum SpeechFormat {
    Mp3,
    Opus,
    Aac,
    Flac,
    Wav,
    Pcm,
}

impl SpeechFormat {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "mp3" => Self::Mp3,
            "opus" => Self::Opus,
            "aac" => Self::Aac,
            "flac" => Self::Flac,
            "wav" => Self::Wav,
            "pcm" => Self::Pcm,
            _ => return None,
        })
    }

    /// As OpenAI labels each.
    fn content_type(self) -> &'static str {
        match self {
            Self::Mp3 => "audio/mpeg",
            Self::Opus => "audio/opus",
            Self::Aac => "audio/aac",
            Self::Flac => "audio/flac",
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
        }
    }
}

/// Validate everything first, so a bad request never starts a worker; then stream the audio as
/// the worker produces it.
async fn speak(
    State(models): State<Arc<ModelManager>>,
    Extension(voices): Extension<Arc<Voices>>,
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
    // A stored voice is named by its id, as OpenAI's custom voices are; any other name is one of
    // the model's own.
    let (Voice::Name(voice) | Voice::Id { id: voice }) = &body.voice;
    let stored = voice.starts_with("voice_");
    if stored && !clones(manifest) {
        return Err(ApiError::invalid(
            "voice",
            format!("model `{id}` cannot speak in a stored voice; use one of its own"),
        ));
    }
    let preset = if stored {
        None
    } else {
        Some(manifest.voice(voice).ok_or_else(|| {
            ApiError::invalid(
                "voice",
                format!("model `{id}` has no voice `{voice}`; GET /v1/audio/voices lists them"),
            )
        })?)
    };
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
    // OpenAI's default.
    let format_name = body.response_format.as_deref().unwrap_or("mp3");
    let format = SpeechFormat::parse(format_name).ok_or_else(|| {
        ApiError::invalid(
            "response_format",
            format!(
                "response_format `{format_name}` is not supported; use mp3, opus, aac, flac, \
                 wav or pcm"
            ),
        )
    })?;
    // How to speak, for a model steered by a description of the voice; others take none.
    let instructions = body
        .instructions
        .as_deref()
        .filter(|i| !i.trim().is_empty());
    if let Some(instructions) = instructions {
        if !manifest.capabilities.contains_key("instructions") {
            return Err(ApiError::invalid(
                "instructions",
                format!("model `{id}` does not take instructions"),
            ));
        }
        if instructions.chars().count() > MAX_INSTRUCTIONS_CHARS {
            return Err(ApiError::invalid(
                "instructions",
                format!("`instructions` is longer than {MAX_INSTRUCTIONS_CHARS} characters"),
            ));
        }
    }
    let sse = match body.stream_format.as_deref() {
        None | Some("audio") => false,
        Some("sse") => true,
        Some(other) => {
            return Err(ApiError::invalid(
                "stream_format",
                format!("stream_format `{other}` is not supported; use audio or sse"),
            ));
        }
    };
    // The worker's audio is at the model's own rate. A server without ffmpeg says so before any
    // worker starts. Nothing is spawned yet.
    let sample_rate = manifest.sample_rate;
    let encoder = audio::encoder_command(format_name, sample_rate);
    if encoder.is_some() && !audio::on_path("ffmpeg") {
        return Err(ApiError::invalid(
            "response_format",
            format!(
                "response_format `{format_name}` needs ffmpeg for model `{id}`, and it is not \
                 installed on the server; use wav"
            ),
        ));
    }

    // The stored voice last: its consent is checked, and the synthesis audited, only for a request
    // that is otherwise sound. A voice that is gone, or whose consent is, is refused here, before
    // any worker starts.
    let reference = if stored {
        let (voice, voices) = (voice.clone(), voices.clone());
        let found =
            blocking(move || voices.reference(&voice).map_err(|e| unusable(&voice, e))).await?;
        if let Some(language) = &found.voice.language
            && !manifest.languages.contains(language)
        {
            return Err(ApiError::invalid(
                "voice",
                format!("model `{id}` does not list the voice's language `{language}`"),
            ));
        }
        Some(found)
    } else {
        None
    };

    let (worker, in_use) = models
        .text_to_speech(id)
        .await
        .map_err(ApiError::unavailable)?;
    let loading = in_use.loading();
    // Checked again now that the request has its turn, which can take minutes: a consent deleted
    // meanwhile wins. Only the sample loaded here is used. A synthesis already streaming when its
    // consent is deleted finishes.
    let reference = match reference {
        Some(earlier) => {
            let (voice, model, voices) = (earlier.voice.id, id.clone(), voices.clone());
            let begun = blocking(move || {
                voices
                    .begin_synthesis(&voice, &model)
                    .map_err(|e| unusable(&voice, e))
            });
            Some(begun.await?)
        }
        None => None,
    };
    // Only now that the request has its turn, so requests waiting for one hold no process.
    // Killed on drop; `stream_speech` kills and reaps it.
    let encoder = encoder
        .map(|command| {
            tokio::process::Command::from(command)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
        })
        .transpose()
        .map_err(|e| ApiError::internal(format!("starting the encoder: {e}")))?;
    let speech = Speech {
        model: id,
        input: &body.input,
        voice: preset,
        language: body.language.as_deref(),
        instructions,
        reference: reference.as_ref().map(|r| Reference {
            audio: base64(&r.pcm),
            text: r.voice.transcript.as_deref(),
            language: r.voice.language.as_deref(),
        }),
    };
    let response = worker.speech(&speech).await.map_err(|e| match e {
        SpeechError::Rejected(message) => ApiError::invalid("input", message),
        SpeechError::Failed(e) => ApiError::internal(e),
    })?;

    let (sender, receiver) = mpsc::channel(4);
    let complete = Arc::new(AtomicBool::new(false));
    let delivery = Delivery { sender, sse };
    // `wav` declares the model's own rate; it streams, so its sizes are unknown.
    let header = (format == SpeechFormat::Wav).then(|| audio::streaming_wav_header(sample_rate));
    tokio::spawn(stream_speech(
        id.clone(),
        response,
        header,
        encoder,
        delivery,
        complete.clone(),
        in_use,
    ));
    let content_type = if sse {
        "text/event-stream"
    } else {
        format.content_type()
    };
    let mut response = (
        [(header::CONTENT_TYPE, content_type)],
        Body::from_stream(body_stream(receiver, complete)),
    )
        .into_response();
    let headers = response.headers_mut();
    headers.insert(LOAD_MS, (loading.as_millis() as u64).into());
    // `pcm` has no header of its own to say what it is.
    if format == SpeechFormat::Pcm {
        headers.insert(SAMPLE_RATE, crate::SPEECH_SAMPLE_RATE.into());
        headers.insert(CHANNELS, 1.into());
    }
    Ok(response)
}

/// Carry one synthesis from the worker, through the encoder if the format has one, to the
/// client's response body; then end the encoder and let go of the model. A client that stops
/// reading for [`CLIENT_STALL`], or a synthesis that runs past [`SYNTHESIS_CAP`], is given up
/// on: the connection to the worker closes, which stops it, and the model is free for the next
/// request. Only a synthesis that finished marks `complete`.
async fn stream_speech(
    id: String,
    response: reqwest::Response,
    header: Option<[u8; 44]>,
    mut encoder: Option<tokio::process::Child>,
    delivery: Delivery,
    complete: Arc<AtomicBool>,
    in_use: InUse,
) {
    let relayed = tokio::time::timeout(
        SYNTHESIS_CAP,
        relay(response, header, encoder.as_mut(), &delivery),
    )
    .await
    .unwrap_or_else(|_| Err(anyhow!("stopped after the cap of {SYNTHESIS_CAP:?}")));
    if let Some(mut encoder) = encoder {
        let _ = encoder.start_kill();
        let _ = encoder.wait().await;
    }
    match relayed {
        Ok(()) => complete.store(true, Ordering::Release),
        Err(e) => eprintln!("speech from `{id}` ended early: {e:#}"),
    }
    drop(in_use);
}

/// `header` goes first, when there is one and no encoder.
async fn relay(
    response: reqwest::Response,
    header: Option<[u8; 44]>,
    encoder: Option<&mut tokio::process::Child>,
    out: &Delivery,
) -> anyhow::Result<()> {
    let mut pcm = response.bytes_stream();
    match encoder {
        None => {
            if let Some(header) = header {
                out.send(&header).await?;
            }
            while let Some(chunk) = pcm.next().await {
                out.send(&chunk.context("reading the worker's audio")?)
                    .await?;
            }
        }
        Some(encoder) => {
            let mut stdin = encoder.stdin.take().expect("stdin is piped");
            let mut stdout = encoder.stdout.take().expect("stdout is piped");
            let mut stderr = encoder.stderr.take().expect("stderr is piped");
            let feed = async {
                while let Some(chunk) = pcm.next().await {
                    let chunk = chunk.context("reading the worker's audio")?;
                    stdin
                        .write_all(&chunk)
                        .await
                        .context("writing to the encoder")?;
                }
                // End of input: the encoder flushes and exits.
                drop(stdin);
                anyhow::Ok(())
            };
            let drain = async {
                let mut buffer = vec![0; 16 * 1024];
                loop {
                    let read = stdout
                        .read(&mut buffer)
                        .await
                        .context("reading the encoder")?;
                    if read == 0 {
                        return anyhow::Ok(());
                    }
                    out.send(&buffer[..read]).await?;
                }
            };
            let messages = async {
                let mut kept = Vec::new();
                let _ = (&mut stderr).take(STDERR_KEPT).read_to_end(&mut kept).await;
                let _ = tokio::io::copy(&mut stderr, &mut tokio::io::sink()).await;
                anyhow::Ok(String::from_utf8_lossy(&kept).trim().to_owned())
            };
            let ((), (), messages) = tokio::try_join!(feed, drain, messages)?;
            let status = encoder.wait().await.context("waiting for the encoder")?;
            anyhow::ensure!(status.success(), "encoder failed ({status}): {messages:?}");
        }
    }
    if out.sse {
        // VoxBridge does not count tokens.
        let done = json!({"type": "speech.audio.done", "usage": {
            "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
        }});
        out.deliver(sse_event(&done)).await?;
    }
    Ok(())
}

/// The sending side of a speech response body.
struct Delivery {
    sender: mpsc::Sender<Bytes>,
    /// Frame audio as server-sent `speech.audio.delta` events rather than sending it as is.
    sse: bool,
}

impl Delivery {
    async fn send(&self, audio: &[u8]) -> anyhow::Result<()> {
        if self.sse {
            let delta = json!({"type": "speech.audio.delta", "audio": base64(audio)});
            self.deliver(sse_event(&delta)).await
        } else {
            self.deliver(Bytes::copy_from_slice(audio)).await
        }
    }

    async fn deliver(&self, chunk: Bytes) -> anyhow::Result<()> {
        match tokio::time::timeout(CLIENT_STALL, self.sender.send(chunk)).await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(_)) => bail!("the client went away"),
            Err(_) => bail!("the client accepted no audio for {CLIENT_STALL:?}"),
        }
    }
}

/// What `receiver` gets, then an error unless the synthesis was `complete`: a response cut off
/// early must fail for the client rather than end as if it were whole.
fn body_stream(
    receiver: mpsc::Receiver<Bytes>,
    complete: Arc<AtomicBool>,
) -> impl futures_util::Stream<Item = std::io::Result<Bytes>> {
    futures_util::stream::unfold(Some(receiver), move |receiver| {
        let complete = complete.clone();
        async move {
            let mut receiver = receiver?;
            match receiver.recv().await {
                Some(chunk) => Some((Ok(chunk), Some(receiver))),
                None if complete.load(Ordering::Acquire) => None,
                None => Some((Err(std::io::Error::other("speech broke off")), None)),
            }
        }
    })
}

fn sse_event(event: &Value) -> Bytes {
    Bytes::from(format!("data: {event}\n\n"))
}

/// Standard base64 with padding.
pub(crate) fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0_u32, |n, (i, &b)| n | u32::from(b) << (16 - 8 * i));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(ALPHABET[(n >> (18 - 6 * i) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

enum ResponseFormat {
    Json,
    Text,
    VerboseJson,
}

async fn transcribe(
    State(models): State<Arc<ModelManager>>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Response, ApiError> {
    let mut multipart = multipart?;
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
    if language.is_none() && manifest.requires_language() {
        return Err(ApiError::invalid(
            "language",
            format!("model `{model_id}` does not detect the language; send `language`"),
        ));
    }
    // A model with a limit gets longer audio in pieces cut at pauses (`segment::split`).
    let max_samples = manifest
        .max_audio_seconds
        .map(|s| (s * f64::from(crate::INPUT_SAMPLE_RATE)) as usize);

    // Dropped with this future, which happens when the client disconnects: the blocking
    // work below then sees the flag and stops.
    let cancel = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let flag = cancel.0.clone();
    let (stt, in_use) = models
        .speech_to_text(&model_id)
        .await
        .map_err(ApiError::unavailable)?;
    let mut loading = in_use.loading();
    // The hold on the model goes into each piece of blocking work, so that it outlives the work
    // even when the client leaves first.
    let decoding = flag.clone();
    let (samples, in_use) = tokio::task::spawn_blocking(move || {
        let samples = audio::decode(&file, &decoding)?;
        Ok::<_, ApiError>((samples, in_use))
    })
    .await
    .map_err(ApiError::internal)??;
    let duration = samples.len() as f64 / f64::from(crate::INPUT_SAMPLE_RATE);
    // Audio over the model's limit also waits for a voice activity detector of its own, which is
    // loaded for each such request: that wait is loading too, not transcribing.
    let detector = if segment::needs_splitting(max_samples, samples.len()) {
        let started = Instant::now();
        let detector = models.detector().await.map_err(ApiError::internal)?;
        loading += started.elapsed();
        Some(detector)
    } else {
        None
    };
    let transcript = tokio::task::spawn_blocking(move || {
        let _in_use = in_use;
        let mut detector = detector;
        segment::transcribe(
            &*stt,
            &samples,
            language.as_deref(),
            max_samples,
            detector.as_deref_mut(),
            &flag,
        )
    })
    .await
    .map_err(ApiError::internal)?
    .map_err(ApiError::internal)?;
    drop(cancel);

    let mut response = match format {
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
    };
    response
        .headers_mut()
        .insert(LOAD_MS, (loading.as_millis() as u64).into());
    Ok(response)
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
    fn forbidden(code: &'static str, message: &str) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            message: message.to_owned(),
            param: None,
            code: Some(code),
            retry_after: false,
        }
    }

    fn not_found(param: &'static str, code: &'static str, message: String) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message,
            param: Some(param),
            code: Some(code),
            retry_after: false,
        }
    }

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

/// A query string, or a multipart body, that cannot be read: the client's mistake, in OpenAI's
/// error shape rather than axum's plain text.
fn unreadable(status: StatusCode, message: String) -> ApiError {
    ApiError {
        status: if status.is_server_error() {
            status
        } else {
            StatusCode::BAD_REQUEST
        },
        message,
        param: None,
        code: None,
        retry_after: false,
    }
}

impl From<QueryRejection> for ApiError {
    fn from(error: QueryRejection) -> Self {
        unreadable(error.status(), error.body_text())
    }
}

impl From<MultipartRejection> for ApiError {
    fn from(error: MultipartRejection) -> Self {
        unreadable(error.status(), error.body_text())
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

impl From<std::io::Error> for ApiError {
    fn from(error: std::io::Error) -> Self {
        Self::internal(error)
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
            | AudioError::TooLong(_)
            | AudioError::NotFinite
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
    use std::time::Instant;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;
    use crate::standin::{ENCODERS, Standins};

    /// The one web page origin the test servers allow.
    const ALLOWED: &str = "http://localhost:5173";

    /// Serve stand-in models on a free port, with a voice store in `data`; returns the base URL.
    async fn serve(models: Arc<ModelManager>, data: &std::path::Path) -> String {
        let detectors: Detectors = Arc::new(|| Box::pin(async { Ok(Box::new(Loudness) as _) }));
        serve_with(models, data, detectors).await
    }

    async fn serve_with(
        models: Arc<ModelManager>,
        data: &std::path::Path,
        detectors: Detectors,
    ) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let access = Access {
            bound,
            origins: vec![ALLOWED.to_owned()],
        };
        let voices = Arc::new(Voices::open(data).unwrap());
        let app = router_with(models, voices, detectors, access);
        tokio::spawn(async move { axum::serve(listener, app).await });
        format!("http://{bound}")
    }

    /// Speech, for the voice store's check, is any frame louder than -40 dBFS RMS. Silero itself
    /// (which tells a tone or noise from speech) runs in the contract test.
    struct Loudness;

    impl Detector for Loudness {
        fn speech_probability(&mut self, frame: &[f32; FRAME]) -> anyhow::Result<f32> {
            let power = frame.iter().map(|s| s * s).sum::<f32>() / FRAME as f32;
            Ok(if power.sqrt() > 0.01 { 0.97 } else { 0.02 })
        }
    }

    /// A server for stand-in models `(id, footprint_mb, stand-in arguments)`, budget 100 MB.
    async fn server(
        name: &str,
        models: &[(&str, u64, &[&str])],
    ) -> (Standins, Arc<ModelManager>, String) {
        server_with(name, models, "").await
    }

    /// As [`server`], with `fields` added to every stand-in's manifest.
    async fn server_with(
        name: &str,
        models: &[(&str, u64, &[&str])],
        fields: &str,
    ) -> (Standins, Arc<ModelManager>, String) {
        let (standins, registry) = Standins::with_fields(name, models, fields);
        let models = Arc::new(ModelManager::new(registry, 100, standins.dir.clone()));
        let base = serve(models.clone(), &standins.dir.join("data")).await;
        (standins, models, base)
    }

    async fn speak(base: &str, body: Value) -> reqwest::Response {
        reqwest::Client::new()
            .post(format!("{base}/v1/audio/speech"))
            .json(&body)
            .send()
            .await
            .unwrap()
    }

    fn tone(extra: Value) -> Value {
        let mut body = json!({"model": "tone", "input": "hi", "voice": "Tone"});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        body
    }

    /// Wait up to `seconds` for `done`.
    async fn eventually(seconds: u64, mut done: impl FnMut() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(seconds);
        while !done() {
            if Instant::now() > deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        true
    }

    #[tokio::test]
    async fn speech_streams_each_format_and_hides_worker_errors() {
        let _encoders = ENCODERS.lock().await;
        let (_standins, models, base) = server("gateway", &[("tone", 10, &[])]).await;

        let wav = speak(&base, tone(json!({"response_format": "wav"}))).await;
        assert_eq!(wav.status(), StatusCode::OK);
        assert_eq!(wav.headers()[header::CONTENT_TYPE], "audio/wav");
        let wav = wav.bytes().await.unwrap();
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(wav.len(), 44 + 48_000);

        let pcm = json!({"model": "tone", "input": "hi", "voice": {"id": "Tone"}, "response_format": "pcm"});
        assert_eq!(speak(&base, pcm).await.bytes().await.unwrap().len(), 48_000);

        // mp3 when no format is named, as OpenAI does; each encoded format decodes back to the
        // second of tone the stand-in speaks.
        for (format, content_type) in [
            (None, "audio/mpeg"),
            (Some("opus"), "audio/opus"),
            (Some("aac"), "audio/aac"),
            (Some("flac"), "audio/flac"),
        ] {
            let body = match format {
                Some(format) => tone(json!({"response_format": format})),
                None => tone(json!({})),
            };
            let response = speak(&base, body).await;
            assert_eq!(response.status(), StatusCode::OK, "{format:?}");
            assert_eq!(response.headers()[header::CONTENT_TYPE], content_type);
            let encoded = response.bytes().await.unwrap();
            let samples = audio::decode(&encoded, &AtomicBool::new(false)).unwrap();
            assert!(
                (15_800..=17_200).contains(&samples.len()),
                "{format:?}: {}",
                samples.len()
            );
        }

        // The stand-in answers voice `fail` with a 500 naming a path.
        let failed = speak(&base, tone(json!({"voice": "fail"}))).await;
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = failed.text().await.unwrap();
        assert!(!body.contains("secret"), "{body}");

        // And voice `reject` with a 400 `invalid_input`, also naming a path: the client gets the
        // fixed message for that code and none of the worker's text.
        let rejected = speak(&base, tone(json!({"voice": "reject"}))).await;
        assert_eq!(rejected.status(), StatusCode::BAD_REQUEST);
        let body: Value = rejected.json().await.unwrap();
        assert_eq!(body["error"]["message"], "the model could not read `input`");
        assert_eq!(body["error"]["param"], "input");
        models.shutdown().await;
    }

    /// Fails if the limit is removed: the too-long request would start the worker.
    #[tokio::test]
    async fn instructions_reach_a_model_that_takes_them_within_a_bound() {
        let takes = r#"capabilities = { instructions = "native" }"#;
        let (standins, models, base) =
            server_with("gateway-instructions", &[("tone", 10, &[])], takes).await;
        let over = "a".repeat(MAX_INSTRUCTIONS_CHARS + 1);
        let response = speak(&base, tone(json!({"instructions": over}))).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["error"]["param"], "instructions");
        assert!(standins.pids("tone").is_empty(), "a worker started");

        // Exactly the limit, counted in characters rather than bytes, reaches the worker as is;
        // blank instructions are none.
        let at_limit = "अ".repeat(MAX_INSTRUCTIONS_CHARS);
        for (given, sent) in [
            (json!(at_limit), json!(at_limit)),
            (json!("  "), Value::Null),
        ] {
            let body = tone(json!({"response_format": "pcm", "instructions": given}));
            let response = speak(&base, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            response.bytes().await.unwrap();
            let events = standins.events("tone");
            assert!(
                events.contains(&format!("instructions {sent}\n")),
                "{events}"
            );
        }
        models.shutdown().await;
    }

    /// A model that speaks at 44.1 kHz: `wav` says so, encoded formats keep the length, and
    /// `pcm`, which has no header to say so, is OpenAI's 24 kHz.
    #[tokio::test]
    async fn speech_at_another_rate_is_labelled_or_resampled() {
        let _encoders = ENCODERS.lock().await;
        let wide = &["--sample-rate", "44100"][..];
        let (_standins, models, base) =
            server_with("gateway-rate", &[("tone", 10, wide)], "sample_rate = 44100").await;

        let wav = speak(&base, tone(json!({"response_format": "wav"}))).await;
        let wav = wav.bytes().await.unwrap();
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 44_100);
        assert_eq!(wav.len(), 44 + 88_200);

        for sse in [false, true] {
            let mut body = tone(json!({"response_format": "pcm"}));
            if sse {
                body["stream_format"] = json!("sse");
            }
            let response = speak(&base, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = response.bytes().await.unwrap();
            let pcm = if sse {
                let text = String::from_utf8(bytes.to_vec()).unwrap();
                let decoded: Vec<u8> = text
                    .split("\n\n")
                    .filter_map(|e| e.strip_prefix("data: "))
                    .map(|e| serde_json::from_str::<Value>(e).unwrap())
                    .filter(|e| e["type"] == "speech.audio.delta")
                    .flat_map(|e| unbase64(e["audio"].as_str().unwrap()))
                    .collect();
                decoded
            } else {
                bytes.to_vec()
            };
            // One second at 24 kHz, give or take the resampler's edge.
            assert!(
                (47_800..=48_200).contains(&pcm.len()),
                "sse {sse}: {}",
                pcm.len()
            );
        }

        let mp3 = speak(&base, tone(json!({}))).await.bytes().await.unwrap();
        let samples = audio::decode(&mp3, &AtomicBool::new(false)).unwrap();
        assert!(
            (15_800..=17_200).contains(&samples.len()),
            "{}",
            samples.len()
        );
        models.shutdown().await;
    }

    /// Standard base64 back to bytes, for the tests.
    fn unbase64(text: &str) -> Vec<u8> {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let values: Vec<u32> = text
            .bytes()
            .filter(|&b| b != b'=')
            .map(|b| ALPHABET.iter().position(|&a| a == b).unwrap() as u32)
            .collect();
        values
            .chunks(4)
            .flat_map(|c| {
                let n = c
                    .iter()
                    .enumerate()
                    .fold(0, |n, (i, v)| n | v << (18 - 6 * i));
                (0..c.len() - 1).map(move |i| (n >> (16 - 8 * i)) as u8)
            })
            .collect()
    }

    #[tokio::test]
    async fn speech_streams_as_server_sent_events() {
        let (_standins, models, base) = server("gateway-sse", &[("tone", 10, &[])]).await;
        let response = speak(
            &base,
            tone(json!({"response_format": "pcm", "stream_format": "sse"})),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/event-stream"
        );
        let text = response.text().await.unwrap();
        let events: Vec<Value> = text
            .split("\n\n")
            .filter(|e| !e.is_empty())
            .map(|e| serde_json::from_str(e.strip_prefix("data: ").unwrap()).unwrap())
            .collect();
        let (done, deltas) = events.split_last().unwrap();
        assert_eq!(done["type"], "speech.audio.done");
        assert_eq!(done["usage"]["total_tokens"], 0);
        let audio: String = deltas
            .iter()
            .map(|d| {
                assert_eq!(d["type"], "speech.audio.delta");
                d["audio"].as_str().unwrap()
            })
            .collect::<Vec<_>>()
            .join("|");
        // Every delta is padded base64 of whole bytes, and together they are the 1 s of audio.
        // A delta follows each read of the worker's body, so under load two of its 0.1 s chunks
        // can arrive as one: the count of deltas is not fixed.
        assert!(
            audio.split('|').all(|a| !a.is_empty() && a.len() % 4 == 0),
            "{}",
            &audio[..80]
        );
        let bytes: usize = audio.split('|').map(|a| unbase64(a).len()).sum();
        assert_eq!(bytes, 48_000);
        models.shutdown().await;
    }

    #[test]
    fn base64_matches_the_standard_vectors() {
        for (plain, encoded) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(base64(plain.as_bytes()), encoded);
            assert_eq!(unbase64(encoded), plain.as_bytes());
        }
        assert_eq!(base64(&[0xff, 0xfe, 0xfd]), "//79");
    }

    /// Fails if the gateway (or the encoder) holds audio back until the worker has finished:
    /// the stand-in sends one chunk, then waits for the gate this test opens only once that
    /// chunk has arrived.
    #[tokio::test]
    async fn the_first_audio_reaches_the_client_before_the_worker_finishes() {
        let _encoders = ENCODERS.lock().await;
        let gate = std::env::temp_dir().join(format!("voxbridge-gate-{}", std::process::id()));
        let _ = std::fs::remove_file(&gate);
        let gate_arg = gate.display().to_string();
        let (standins, models, base) =
            server("gateway-first", &[("tone", 10, &["--gate", &gate_arg])]).await;
        for (finished, format) in ["pcm", "mp3"].into_iter().enumerate() {
            let _ = std::fs::remove_file(&gate);
            let mut response = speak(&base, tone(json!({"response_format": format}))).await;
            let first = tokio::time::timeout(Duration::from_secs(5), response.chunk())
                .await
                .unwrap_or_else(|_| panic!("{format}: no audio while the worker was held"))
                .unwrap()
                .unwrap();
            assert!(!first.is_empty());
            let events = standins.events("tone");
            assert_eq!(events.matches("finished").count(), finished, "{format}");
            std::fs::write(&gate, b"").unwrap();
            while response.chunk().await.unwrap().is_some() {}
        }
        std::fs::remove_file(&gate).unwrap();
        models.shutdown().await;
    }

    /// Send a speech request over a bare connection and read `bytes` of the response.
    async fn raw_speech(base: &str, body: Value, bytes: usize) -> tokio::net::TcpStream {
        let host = base.trim_start_matches("http://");
        let mut stream = tokio::net::TcpStream::connect(host).await.unwrap();
        let body = body.to_string();
        let request = format!(
            "POST /v1/audio/speech HTTP/1.1\r\nhost: {host}\r\ncontent-type: application/json\r\n\
             content-length: {}\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut buffer = vec![0; bytes];
        stream.read_exact(&mut buffer).await.unwrap();
        assert!(
            buffer.starts_with(b"HTTP/1.1 200"),
            "{:?}",
            String::from_utf8_lossy(&buffer)
        );
        stream
    }

    /// Encoders this test process runs now. Tests that start encoders hold [`ENCODERS`], so the
    /// list is their own.
    fn encoders() -> Vec<u32> {
        let ps = std::process::Command::new("ps")
            .args(["-A", "-o", "pid=,ppid=,args="])
            .output()
            .unwrap();
        String::from_utf8_lossy(&ps.stdout)
            .lines()
            .filter_map(|line| {
                let mut fields = line.split_whitespace();
                let pid = fields.next()?.parse().ok()?;
                let ppid: u32 = fields.next()?.parse().ok()?;
                let args: Vec<_> = fields.collect();
                (ppid == std::process::id() && args.contains(&"s16le")).then_some(pid)
            })
            .collect()
    }

    #[tokio::test]
    async fn a_client_that_disconnects_stops_the_worker_and_the_encoder() {
        let _encoders = ENCODERS.lock().await;
        let long = &["--seconds", "600"][..];
        let (standins, models, base) = server("gateway-gone", &[("tone", 10, long)]).await;
        for format in ["pcm", "mp3"] {
            let client = raw_speech(&base, tone(json!({"response_format": format})), 2000).await;
            // Other tests' encoders may be listed too; they finish within a second or two.
            let running = encoders();
            assert!(
                format == "pcm" || !running.is_empty(),
                "{format}: no encoder"
            );
            drop(client);
            let n = if format == "pcm" { 1 } else { 2 };
            let stopped = || standins.events("tone").matches("stopped").count() == n;
            assert!(
                eventually(5, stopped).await,
                "{format}: the worker kept generating"
            );
            // SAFETY: signal 0 only checks that the process exists.
            let gone = || {
                running
                    .iter()
                    .all(|&p| unsafe { libc::kill(p as _, 0) } != 0)
            };
            assert!(
                eventually(5, gone).await,
                "{format}: the encoder outlived the request"
            );
        }
        models.shutdown().await;
    }

    /// Requests queued for a busy model hold no encoder: one starts only once its request has
    /// the model's turn.
    #[tokio::test]
    async fn an_encoder_starts_only_once_its_request_has_a_turn() {
        let _encoders = ENCODERS.lock().await;
        let long = &["--seconds", "600"][..];
        let (_standins, models, base) = server("gateway-queued", &[("tone", 10, long)]).await;
        // The model's one turn, held by a request that keeps reading.
        let mut first = speak(&base, tone(json!({"response_format": "pcm"}))).await;
        let reader = tokio::spawn(async move { while let Ok(Some(_)) = first.chunk().await {} });
        let queued = tokio::spawn({
            let base = base.clone();
            async move {
                let body = tone(json!({"response_format": "mp3"}));
                speak(&base, body).await.status()
            }
        });
        tokio::time::sleep(Duration::from_secs(1)).await;
        let running = encoders();
        assert!(
            running.is_empty(),
            "encoders for a request still waiting: {running:?}"
        );
        // It never gets the turn.
        assert_eq!(queued.await.unwrap(), StatusCode::SERVICE_UNAVAILABLE);
        reader.abort();
        models.shutdown().await;
    }

    #[tokio::test]
    async fn a_client_that_stops_reading_is_given_up_on_and_frees_the_model() {
        let fast = &["--seconds", "600", "--chunk-delay", "0"][..];
        let (standins, models, base) = server("gateway-stall", &[("tone", 10, fast)]).await;
        // Read the headers and a little audio, then nothing more.
        let asked = Instant::now();
        let stalled = raw_speech(&base, tone(json!({"response_format": "pcm"})), 2000).await;
        // Given up on well before the overall cap would end it.
        let given_up = SYNTHESIS_CAP - CLIENT_STALL - asked.elapsed();
        assert!(
            eventually(given_up.as_secs(), || standins
                .events("tone")
                .contains("stopped"))
            .await,
            "the worker is still blocked writing for a client that stopped reading"
        );
        // The model's only turn is free again.
        let next = tokio::time::timeout(
            Duration::from_secs(2),
            speak(
                &base,
                tone(json!({"response_format": "pcm", "input": "again"})),
            ),
        )
        .await
        .expect("the stalled request still holds the model");
        assert_eq!(next.status(), StatusCode::OK);
        drop(stalled);
        models.shutdown().await;
    }

    #[tokio::test]
    async fn a_synthesis_past_its_cap_is_cut_off_as_a_failure() {
        let slow = &["--seconds", "600"][..];
        let (_standins, models, base) = server("gateway-cap", &[("tone", 10, slow)]).await;
        let started = Instant::now();
        let mut response = speak(&base, tone(json!({"response_format": "pcm"}))).await;
        let ended = loop {
            match response.chunk().await {
                Ok(Some(_)) => continue,
                ended => break ended,
            }
        };
        assert!(ended.is_err(), "a cut-off synthesis ended as if whole");
        assert!(
            started.elapsed() >= SYNTHESIS_CAP,
            "{:?}",
            started.elapsed()
        );
        models.shutdown().await;
    }

    #[tokio::test]
    async fn a_worker_that_dies_mid_stream_fails_the_response() {
        let _encoders = ENCODERS.lock().await;
        let dies = &["--die-after", "3"][..];
        let (standins, models, base) = server("gateway-dies", &[("tone", 10, dies)]).await;
        for format in ["pcm", "mp3", "wav"] {
            let response = speak(&base, tone(json!({"response_format": format}))).await;
            assert_eq!(response.status(), StatusCode::OK, "{format}");
            assert!(
                response.bytes().await.is_err(),
                "{format}: ended as if whole"
            );
        }
        // Each request found the last worker dead and started a fresh one.
        assert_eq!(standins.pids("tone").len(), 3);
        models.shutdown().await;
    }

    #[tokio::test]
    async fn a_cold_start_past_the_wait_is_503_with_retry_after() {
        let slow = &["--slow-start", "5"][..];
        let (_standins, models, base) = server("gateway-cold", &[("tone", 10, slow)]).await;
        let response = speak(&base, tone(json!({"response_format": "pcm"}))).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.headers()[header::RETRY_AFTER], "10");
        let body: Value = response.json().await.unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("still starting"),
            "{body}"
        );
        models.shutdown().await;
    }

    #[tokio::test]
    async fn a_bad_speech_request_is_rejected_before_any_worker_starts() {
        let (standins, models, base) = server("gateway-bad", &[("tone", 10, &[])]).await;
        let long = "a".repeat(MAX_SPEECH_CHARS + 1);
        let at_limit = "अ".repeat(MAX_SPEECH_CHARS);
        for (field, value) in [
            ("input", json!("  ")),
            ("input", json!(long)),
            ("voice", json!("alloy")),
            ("language", json!("hi")),
            ("speed", json!(1.5)),
            ("response_format", json!("ogg")),
            ("instructions", json!("whisper")),
            ("stream_format", json!("chunks")),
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
        // The speech body limit is 64 KiB, not the 25 MiB upload limit.
        let padding = "x".repeat(MAX_SPEECH_BODY_BYTES);
        let large = speak(&base, tone(json!({"padding": padding}))).await;
        assert_eq!(large.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert!(standins.pids("tone").is_empty(), "a worker started");

        // Exactly the limit, counted in characters rather than bytes, is accepted.
        let body = json!({"model": "tone", "input": at_limit, "voice": "Tone", "speed": 1.0});
        assert_eq!(speak(&base, body).await.status(), StatusCode::OK);
        models.shutdown().await;
    }

    #[tokio::test]
    async fn web_pages_and_foreign_hosts_are_refused_before_any_model_work() {
        let (standins, _models, base) = server("gateway-access", &[("tone", 10, &[])]).await;
        let port = base.rsplit(':').next().unwrap().to_owned();
        let client = reqwest::Client::new();
        let refused = async |response: reqwest::Response, code: &str| {
            assert_eq!(response.status(), StatusCode::FORBIDDEN);
            let body: Value = response.json().await.unwrap();
            assert_eq!(body["error"]["code"], code, "{body}");
            assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
        };

        // A page's speech request and its multipart upload, which needs no preflight.
        let speech = client
            .post(format!("{base}/v1/audio/speech"))
            .header(header::ORIGIN, "http://evil.test")
            .json(&tone(json!({"response_format": "pcm"})))
            .send()
            .await
            .unwrap();
        refused(speech, "origin_not_allowed").await;
        let upload = client
            .post(format!("{base}/v1/audio/transcriptions"))
            .header(header::ORIGIN, "http://evil.test")
            .header(header::CONTENT_TYPE, "multipart/form-data; boundary=x")
            .body("--x\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nfake\r\n--x--\r\n")
            .send()
            .await
            .unwrap();
        refused(upload, "origin_not_allowed").await;
        assert!(standins.pids("tone").is_empty(), "a worker started");

        // A DNS-rebinding page reaches loopback under its own name.
        for host in [
            format!("evil.test:{port}"),
            "127.0.0.1:1".to_owned(),
            "localhost".to_owned(),
        ] {
            let response = client
                .get(format!("{base}/health"))
                .header(header::HOST, &host)
                .send()
                .await
                .unwrap();
            refused(response, "host_not_allowed").await;
        }

        // Loopback names on the server's port, without an origin or with the allowed one.
        for host in [
            format!("localhost:{port}"),
            format!("LocalHost:{port}"),
            format!("127.0.0.1:{port}"),
            format!("127.1.2.3:{port}"),
            format!("[::1]:{port}"),
        ] {
            let response = client
                .get(format!("{base}/health"))
                .header(header::HOST, &host)
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{host}");
        }
        let allowed = client
            .post(format!("{base}/v1/audio/speech"))
            .header(header::ORIGIN, ALLOWED)
            .json(&tone(json!({"response_format": "pcm"})))
            .send()
            .await
            .unwrap();
        assert_eq!(allowed.status(), StatusCode::OK);
        assert!(!allowed.bytes().await.unwrap().is_empty());
    }

    /// Send `head` and then `body_bytes` of upload as a client that reads nothing until it has
    /// sent everything, as Python's `requests` and `http.client` do; then read the answer.
    async fn upload_then_read(base: &str, head: &str, body_bytes: usize) -> String {
        let host = base.trim_start_matches("http://");
        let mut stream = tokio::net::TcpStream::connect(host).await.unwrap();
        let head = head.replace("{host}", host);
        stream.write_all(head.as_bytes()).await.unwrap();
        let chunk = vec![b'x'; 64 * 1024];
        let mut sent = 0;
        while sent < body_bytes {
            let n = chunk.len().min(body_bytes - sent);
            stream
                .write_all(&chunk[..n])
                .await
                .unwrap_or_else(|e| panic!("the server stopped reading after {sent} bytes: {e}"));
            sent += n;
        }
        let mut answer = vec![0; 1024];
        let read = stream
            .read(&mut answer)
            .await
            .unwrap_or_else(|e| panic!("the answer was lost: {e}"));
        String::from_utf8_lossy(&answer[..read]).into_owned()
    }

    fn upload_head(origin: Option<&str>, length: usize) -> String {
        let origin = origin.map_or(String::new(), |o| format!("origin: {o}\r\n"));
        format!(
            "POST /v1/audio/transcriptions HTTP/1.1\r\nhost: {{host}}\r\n{origin}\
             content-type: multipart/form-data; boundary=x\r\ncontent-length: {length}\r\n\r\n\
             --x\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n"
        )
    }

    /// Fails without the bounded drain: the server answers before reading the upload, closes,
    /// and the client's writes or its read of the answer end in a reset.
    #[tokio::test]
    async fn a_refused_or_oversized_upload_gets_a_readable_answer() {
        let (standins, _models, base) = server("gateway-drain", &[("tone", 10, &[])]).await;
        let length = 20 * 1024 * 1024;
        let head = upload_head(Some("http://evil.test"), length);
        let answer = upload_then_read(&base, &head, length - 100).await;
        assert!(answer.starts_with("HTTP/1.1 403"), "{answer}");
        assert!(answer.contains("origin_not_allowed"), "{answer}");

        let length = MAX_UPLOAD_BYTES + 5 * 1024 * 1024;
        let answer = upload_then_read(&base, &upload_head(None, length), length - 100).await;
        assert!(answer.starts_with("HTTP/1.1 413"), "{answer}");
        assert!(standins.pids("tone").is_empty(), "a worker started");
    }

    /// A client that says it waits for `100 Continue` is answered at once and never asked
    /// for the upload it would be refused.
    #[tokio::test]
    async fn a_refused_upload_that_waits_to_continue_is_not_asked_for() {
        let (_standins, _models, base) = server("gateway-continue", &[("tone", 10, &[])]).await;
        let host = base.trim_start_matches("http://");
        let mut stream = tokio::net::TcpStream::connect(host).await.unwrap();
        let head = upload_head(Some("http://evil.test"), 20 * 1024 * 1024)
            .replace("{host}", host)
            .replacen("\r\n\r\n", "\r\nexpect: 100-continue\r\n\r\n", 1);
        let head = &head[..head.find("\r\n\r\n").unwrap() + 4];
        stream.write_all(head.as_bytes()).await.unwrap();
        let mut answer = vec![0; 1024];
        let read = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut answer))
            .await
            .unwrap()
            .unwrap();
        let answer = String::from_utf8_lossy(&answer[..read]);
        assert!(answer.starts_with("HTTP/1.1 403"), "{answer}");
    }

    /// A client that stops sending, or never stops, holds the connection for a bounded time.
    #[tokio::test]
    async fn a_refused_upload_is_drained_for_a_bounded_time_only() {
        let (_standins, _models, base) = server("gateway-hostile", &[("tone", 10, &[])]).await;
        let host = base.trim_start_matches("http://");
        let mut stream = tokio::net::TcpStream::connect(host).await.unwrap();
        let head = upload_head(Some("http://evil.test"), 1 << 30).replace("{host}", host);
        stream.write_all(head.as_bytes()).await.unwrap();
        let asked = Instant::now();
        // Read the answer, then wait for the server to close; send nothing more.
        let mut answer = Vec::new();
        let ended = tokio::time::timeout(
            DRAIN_TIME + Duration::from_secs(3),
            stream.read_to_end(&mut answer),
        )
        .await;
        assert!(
            ended.is_ok(),
            "the connection was held past the drain's bound"
        );
        assert!(asked.elapsed() >= DRAIN_TIME, "{:?}", asked.elapsed());
        assert!(answer.starts_with(b"HTTP/1.1 403"));
    }

    #[tokio::test]
    async fn the_listing_states_pins_measurements_needs_and_server_limits() {
        let (_standins, models, base) = server("gateway-listing", &[("tone", 10, &[])]).await;
        let listing: Value = reqwest::get(format!("{base}/v1/audio/models"))
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let tone = &listing["data"][0];
        assert_eq!(tone["repository"], "test/standin");
        assert_eq!(tone["revision"], "0".repeat(40));
        assert_eq!(tone["backends"][0]["measured"]["footprint_mb"], 10.0);
        assert_eq!(tone["requires_language"], false);
        assert_eq!(tone["max_audio_seconds"], Value::Null);
        assert_eq!(
            listing["server_limits"],
            json!({
                "max_upload_bytes": 25 * 1024 * 1024,
                "min_audio_seconds": 0.1,
                "max_audio_seconds": 1800,
                "max_speech_input_chars": 4096,
                "max_speech_body_bytes": 65536,
                "max_instructions_chars": 1000,
                "max_recording_bytes": 10 * 1024 * 1024,
                "min_consent_seconds": 1.0,
                "max_consent_seconds": 60.0,
                "min_voice_sample_seconds": 3.0,
                "max_voice_sample_seconds": 30.0,
                "max_consents": 100,
                "max_voices": 100,
                "max_voice_name_chars": 256,
                "max_voice_transcript_chars": 1000,
            })
        );
        models.shutdown().await;
    }

    #[tokio::test]
    async fn speech_says_how_long_loading_took_and_what_pcm_is() {
        let slow = &["--slow-start", "1"][..];
        let (_standins, models, base) = server("gateway-load", &[("tone", 10, slow)]).await;
        let cold = speak(&base, tone(json!({"response_format": "pcm"}))).await;
        let load_ms = |r: &reqwest::Response| -> u64 {
            r.headers()[LOAD_MS].to_str().unwrap().parse().unwrap()
        };
        assert!(load_ms(&cold) >= 1000, "{}", load_ms(&cold));
        assert_eq!(cold.headers()[SAMPLE_RATE], "24000");
        assert_eq!(cold.headers()[CHANNELS], "1");
        cold.bytes().await.unwrap();
        for format in ["wav", "pcm"] {
            let body = tone(json!({"response_format": format, "stream_format": "sse"}));
            let warm = speak(&base, body).await;
            assert!(load_ms(&warm) < 50, "{}", load_ms(&warm));
            // Only `pcm` needs describing, whichever way it streams.
            assert_eq!(warm.headers().contains_key(SAMPLE_RATE), format == "pcm");
            warm.bytes().await.unwrap();
        }
        models.shutdown().await;
    }

    #[test]
    fn an_exposed_server_takes_any_host_but_still_refuses_web_pages() {
        let access = Access {
            bound: "0.0.0.0:8000".parse().unwrap(),
            origins: Vec::new(),
        };
        let headers = |pairs: &[(header::HeaderName, &str)]| {
            pairs
                .iter()
                .map(|(name, value)| (name.clone(), value.parse().unwrap()))
                .collect::<HeaderMap>()
        };
        assert!(access.exposed());
        assert!(
            access
                .check(&headers(&[(header::HOST, "voice.lan:8000")]))
                .is_ok()
        );
        assert!(
            access
                .check(&headers(&[
                    (header::HOST, "voice.lan:8000"),
                    (header::ORIGIN, "http://voice.lan:8000"),
                ]))
                .is_err()
        );
    }

    // Stored voices and their consent.

    const CLONES: &str = r#"capabilities = { voice_cloning = "native" }"#;

    /// `seconds` of a tone at 24 kHz, as 16-bit WAV, at `level` of full scale.
    fn recording(seconds: f32, level: f32) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 24_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut file = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut file, spec).unwrap();
        for i in 0..(seconds * 24_000.0) as u32 {
            let t = i as f32 / 24_000.0;
            let s = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * level * 32767.0;
            writer.write_sample(s as i16).unwrap();
        }
        writer.finalize().unwrap();
        file.into_inner()
    }

    /// A multipart form of `(name, value, is a file)`.
    async fn upload(base: &str, path: &str, fields: &[(&str, &[u8], bool)]) -> reqwest::Response {
        let mut body = Vec::new();
        for (name, value, file) in fields {
            let filename = if *file { "; filename=\"a.wav\"" } else { "" };
            body.extend(
                format!("--x\r\nContent-Disposition: form-data; name=\"{name}\"{filename}\r\n\r\n")
                    .bytes(),
            );
            body.extend(*value);
            body.extend(b"\r\n");
        }
        body.extend(b"--x--\r\n");
        reqwest::Client::new()
            .post(format!("{base}{path}"))
            .header(header::CONTENT_TYPE, "multipart/form-data; boundary=x")
            .body(body)
            .send()
            .await
            .unwrap()
    }

    async fn new_consent(base: &str) -> String {
        let response = upload(
            base,
            "/v1/audio/voice_consents",
            &[
                ("name", b"Asha", false),
                ("language", b"en-IN", false),
                ("recording", &recording(2.0, 0.3), true),
            ],
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let consent: Value = response.json().await.unwrap();
        consent["id"].as_str().unwrap().to_owned()
    }

    async fn new_voice(base: &str, consent: &str, extra: &[(&str, &[u8], bool)]) -> Response2 {
        let sample = recording(4.0, 0.3);
        let mut fields = vec![
            ("name", &b"Asha"[..], false),
            ("consent", consent.as_bytes(), false),
            ("audio_sample", &sample[..], true),
        ];
        fields.extend_from_slice(extra);
        let response = upload(base, "/v1/audio/voices", &fields).await;
        let status = response.status();
        (status, response.json().await.unwrap())
    }

    type Response2 = (StatusCode, Value);

    /// The stand-in's line for the last request's reference. It is written before any audio,
    /// so it is there once the response has started.
    fn last_reference(standins: &Standins) -> String {
        let events = standins.events("tone");
        let last = events.lines().rfind(|l| l.starts_with("reference "));
        last.unwrap_or_default().to_owned()
    }

    fn json_keys(value: &Value) -> Vec<&str> {
        let mut keys: Vec<_> = value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        keys
    }

    async fn get_json(base: &str, path: &str) -> (StatusCode, Value) {
        let response = reqwest::get(format!("{base}{path}")).await.unwrap();
        (response.status(), response.json().await.unwrap())
    }

    async fn delete(base: &str, path: &str) -> (StatusCode, Value) {
        let response = reqwest::Client::new()
            .delete(format!("{base}{path}"))
            .send()
            .await
            .unwrap();
        (response.status(), response.json().await.unwrap())
    }

    /// The audit log's events, in order.
    fn audit(data: &std::path::Path) -> Vec<Value> {
        std::fs::read_to_string(data.join("audit.log"))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    /// Every file under `dir`, relative to it, but the store's empty lock file.
    fn files(dir: &std::path::Path) -> Vec<String> {
        let mut found = Vec::new();
        let mut pending = vec![dir.to_owned()];
        while let Some(at) = pending.pop() {
            for entry in std::fs::read_dir(&at).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                } else if path != dir.join("lock") {
                    found.push(path.strip_prefix(dir).unwrap().display().to_string());
                }
            }
        }
        found.sort();
        found
    }

    #[tokio::test]
    async fn a_stored_voice_is_made_under_a_consent_and_spoken_in() {
        let (standins, models, base) =
            server_with("gateway-clone", &[("tone", 10, &[])], CLONES).await;
        let data = standins.dir.join("data");
        let consent = new_consent(&base).await;
        let (status, voice) = new_voice(
            &base,
            &consent,
            &[
                ("transcript", "Hello there.".as_bytes(), false),
                ("language", b"en", false),
            ],
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{voice}");
        // OpenAI's `Voice`: no consent, transcript or audio in it.
        assert_eq!(
            json_keys(&voice),
            ["created_at", "id", "name", "object", "type"]
        );
        assert_eq!(voice["object"], "audio.voice");
        assert_eq!(voice["type"], "audio_sample");
        let id = voice["id"].as_str().unwrap().to_owned();

        // Listed among the voices, after the model's own and told apart from them.
        let (_, listed) = get_json(&base, "/v1/audio/voices?model=tone").await;
        let listed = listed["data"].as_array().unwrap();
        assert_eq!(listed.len(), 4);
        assert!(
            listed[..3]
                .iter()
                .all(|v| v["object"] == "voice" && v["model"] == "tone")
        );
        assert_eq!(listed[3], voice);
        let (_, every) = get_json(&base, "/v1/audio/voices").await;
        assert_eq!(every["data"].as_array().unwrap().len(), 4);

        // Spoken in, by id in either of OpenAI's forms: the worker gets the sample (four seconds
        // of 16-bit PCM at 24 kHz) and its transcript, and no voice name.
        for named in [json!({"id": id}), json!(id)] {
            let body =
                json!({"model": "tone", "input": "hi", "voice": named, "response_format": "pcm"});
            let response = speak(&base, body).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.bytes().await.unwrap().len(), 48_000);
        }
        let events = standins.events("tone");
        assert_eq!(
            events
                .matches("reference [192000, \"Hello there.\", \"en\"]")
                .count(),
            2,
            "{events}"
        );
        // A voice of the model's own sends none.
        speak(&base, tone(json!({"response_format": "pcm"})))
            .await
            .bytes()
            .await
            .unwrap();
        assert_eq!(last_reference(&standins), "reference null");

        let audited: Vec<_> = audit(&data)
            .iter()
            .map(|l| (l["event"].as_str().unwrap().to_owned(), l["model"].clone()))
            .collect();
        assert_eq!(
            audited,
            [
                ("consent.created".to_owned(), Value::Null),
                ("voice.created".to_owned(), Value::Null),
                ("speech.cloned".to_owned(), json!("tone")),
                ("speech.cloned".to_owned(), json!("tone")),
            ]
        );

        // Deleting the consent takes the voice with it: it can no longer be spoken in, and no
        // file of the speaker is left.
        let (status, deleted) = delete(&base, &format!("/v1/audio/voice_consents/{consent}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            deleted,
            json!({"id": consent, "deleted": true, "object": "audio.voice_consent"})
        );
        let response = speak(
            &base,
            json!({"model": "tone", "input": "hi", "voice": {"id": id}}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(files(&data), ["audit.log"]);
        let (_, listed) = get_json(&base, "/v1/audio/voices?model=tone").await;
        assert_eq!(listed["data"].as_array().unwrap().len(), 3);
        models.shutdown().await;
    }

    /// Fails if a malformed query, a malformed multipart body or an unsupported method is
    /// answered in any shape but OpenAI's error object.
    #[tokio::test]
    async fn malformed_requests_get_openais_error_shape() {
        let (_standins, models, base) = server("gateway-shapes", &[]).await;
        let client = reqwest::Client::new();
        let voice = format!("/v1/audio/voices/voice_{}", "0".repeat(32));
        for (request, status) in [
            (
                client.get(format!("{base}/v1/audio/voice_consents?limit=abc")),
                400,
            ),
            (
                client
                    .post(format!("{base}/v1/audio/voice_consents"))
                    .header(header::CONTENT_TYPE, "multipart/form-data")
                    .body("no boundary"),
                400,
            ),
            (
                client
                    .post(format!("{base}/v1/audio/transcriptions"))
                    .header(header::CONTENT_TYPE, "text/plain")
                    .body("not multipart"),
                400,
            ),
            (client.get(format!("{base}{voice}")), 405),
            (client.put(format!("{base}/v1/audio/voice_consents")), 405),
        ] {
            let response = request.send().await.unwrap();
            let url = response.url().to_string();
            assert_eq!(response.status().as_u16(), status, "{url}");
            let body: Value = response.json().await.expect("a JSON body");
            assert!(body["error"]["message"].is_string(), "{url}: {body}");
            assert_eq!(body["error"]["type"], "invalid_request_error", "{url}");
        }
        models.shutdown().await;
    }

    /// Fails if a page skips consents, or orders those made in one second at random, or a cursor
    /// whose consent has been deleted ends the list.
    #[tokio::test]
    async fn consent_pages_keep_their_order_past_a_deleted_cursor() {
        let (_standins, models, base) = server("gateway-pages", &[]).await;
        let mut made = Vec::new();
        for _ in 0..6 {
            made.push(new_consent(&base).await);
        }
        let ids = |page: &Value| -> Vec<String> {
            page["data"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c["id"].as_str().unwrap().to_owned())
                .collect()
        };
        let (_, first) = get_json(&base, "/v1/audio/voice_consents?limit=2").await;
        assert_eq!(ids(&first), made[..2]);
        assert_eq!(first["has_more"], true);
        // The cursor's own consent goes; the next page still starts after it.
        let cursor = first["last_id"].as_str().unwrap();
        assert_eq!(
            delete(&base, &format!("/v1/audio/voice_consents/{cursor}"))
                .await
                .0,
            StatusCode::OK
        );
        let (_, rest) = get_json(
            &base,
            &format!("/v1/audio/voice_consents?after={cursor}&limit=3"),
        )
        .await;
        assert_eq!(ids(&rest), made[2..5]);
        assert_eq!(rest["has_more"], true);
        let last = rest["last_id"].as_str().unwrap();
        let (_, end) = get_json(&base, &format!("/v1/audio/voice_consents?after={last}")).await;
        assert_eq!(ids(&end), made[5..]);
        assert_eq!(end["has_more"], false);
        models.shutdown().await;
    }

    #[tokio::test]
    async fn consents_are_listed_read_renamed_and_deleted_in_openais_shapes() {
        let (standins, _models, base) =
            server_with("gateway-consents", &[("tone", 10, &[])], CLONES).await;
        let (first, second) = (new_consent(&base).await, new_consent(&base).await);
        let (status, one) = get_json(&base, &format!("/v1/audio/voice_consents/{first}")).await;
        assert_eq!(status, StatusCode::OK);
        // No recording in any response.
        assert_eq!(
            json_keys(&one),
            ["created_at", "id", "language", "name", "object"]
        );
        assert_eq!(
            (&one["object"], &one["language"]),
            (&json!("audio.voice_consent"), &json!("en-IN"))
        );

        let (_, page) = get_json(&base, "/v1/audio/voice_consents?limit=1").await;
        assert_eq!(page["data"].as_array().unwrap().len(), 1);
        assert_eq!(page["has_more"], true);
        let after = page["last_id"].as_str().unwrap().to_owned();
        let (_, rest) = get_json(&base, &format!("/v1/audio/voice_consents?after={after}")).await;
        assert_eq!(rest["has_more"], false);
        let mut ids = vec![after, rest["data"][0]["id"].as_str().unwrap().to_owned()];
        ids.sort();
        let mut made = vec![first.clone(), second.clone()];
        made.sort();
        assert_eq!(ids, made);
        let (status, _) = get_json(&base, "/v1/audio/voice_consents?limit=101").await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let renamed = reqwest::Client::new()
            .post(format!("{base}/v1/audio/voice_consents/{first}"))
            .json(&json!({"name": "Asha K."}))
            .send()
            .await
            .unwrap();
        assert_eq!(renamed.status(), StatusCode::OK);
        let renamed: Value = renamed.json().await.unwrap();
        assert_eq!(
            (&renamed["name"], &renamed["language"]),
            (&json!("Asha K."), &json!("en-IN"))
        );

        assert_eq!(
            delete(&base, &format!("/v1/audio/voice_consents/{first}"))
                .await
                .0,
            StatusCode::OK
        );
        for path in [
            format!("/v1/audio/voice_consents/{first}"),
            "/v1/audio/voice_consents/cons_..%2F..%2Fvoices".to_owned(),
        ] {
            let (status, body) = get_json(&base, &path).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
            assert_eq!(body["error"]["code"], "consent_not_found");
            assert_eq!(
                delete(&base, &path).await.0,
                StatusCode::NOT_FOUND,
                "{path}"
            );
        }
        // A voice is deleted alone; its consent stays, as OpenAI's does.
        let (_, voice) = new_voice(&base, &second, &[]).await;
        let voice = voice["id"].as_str().unwrap();
        let (status, deleted) = delete(&base, &format!("/v1/audio/voices/{voice}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            deleted,
            json!({"id": voice, "deleted": true, "object": "audio.voice.deleted"})
        );
        assert_eq!(
            delete(&base, &format!("/v1/audio/voices/{voice}")).await.0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            get_json(&base, &format!("/v1/audio/voice_consents/{second}"))
                .await
                .0,
            StatusCode::OK
        );
        drop(standins);
    }

    /// Each refusal comes before any worker starts. Fails if a check is removed: the request
    /// would reach the stand-in.
    #[tokio::test]
    async fn a_voice_without_consent_or_a_model_that_cannot_clone_is_refused_first() {
        let (standins, models, base) =
            server_with("gateway-refuse", &[("tone", 10, &[])], CLONES).await;
        let data = standins.dir.join("data");
        let speak_in = async |voice: &str| {
            let body = json!({"model": "tone", "input": "hi", "voice": {"id": voice}});
            let response = speak(&base, body).await;
            let status = response.status();
            (status, response.json::<Value>().await.unwrap())
        };

        // No such voice.
        let unknown = format!("voice_{}", "0".repeat(32));
        for voice in [unknown.as_str(), "voice_../../consents"] {
            let (status, body) = speak_in(voice).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{voice}");
            assert_eq!(body["error"]["code"], "voice_not_found");
        }

        // A voice whose consent recording is gone from disk.
        let consent = new_consent(&base).await;
        let (_, voice) = new_voice(&base, &consent, &[]).await;
        let voice = voice["id"].as_str().unwrap().to_owned();
        let evidence = data.join("consents").join(&consent).join("recording.wav");
        let kept = std::fs::read(&evidence).unwrap();
        std::fs::remove_file(&evidence).unwrap();
        let (status, body) = speak_in(&voice).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("consent"),
            "{body}"
        );
        std::fs::write(&evidence, kept).unwrap();

        // A deleted voice.
        delete(&base, &format!("/v1/audio/voices/{voice}")).await;
        assert_eq!(speak_in(&voice).await.0, StatusCode::NOT_FOUND);

        // A voice made in a language the model does not list.
        let (_, foreign) = new_voice(
            &base,
            &consent,
            &[
                ("transcript", b"Bonjour.", false),
                ("language", b"fr", false),
            ],
        )
        .await;
        let (status, body) = speak_in(foreign["id"].as_str().unwrap()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            body["error"]["message"].as_str().unwrap().contains("`fr`"),
            "{body}"
        );

        // A voice whose consent is deleted.
        let (_, kept_voice) = new_voice(&base, &consent, &[]).await;
        delete(&base, &format!("/v1/audio/voice_consents/{consent}")).await;
        assert_eq!(
            speak_in(kept_voice["id"].as_str().unwrap()).await.0,
            StatusCode::NOT_FOUND
        );

        assert!(standins.pids("tone").is_empty(), "a worker started");
        assert!(audit(&data).iter().all(|l| l["event"] != "speech.cloned"));
        models.shutdown().await;

        // A model that does not declare cloning, with a sound voice and consent.
        let (standins, models, base) = server("gateway-refuse-plain", &[("tone", 10, &[])]).await;
        let consent = new_consent(&base).await;
        let (_, voice) = new_voice(&base, &consent, &[]).await;
        let voice = voice["id"].as_str().unwrap();
        let response = speak(
            &base,
            json!({"model": "tone", "input": "hi", "voice": {"id": voice}}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: Value = response.json().await.unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("stored voice"),
            "{body}"
        );
        // Nor does it list stored voices as its own.
        let (_, listed) = get_json(&base, "/v1/audio/voices?model=tone").await;
        assert_eq!(listed["data"].as_array().unwrap().len(), 3);
        assert!(standins.pids("tone").is_empty(), "a worker started");
        models.shutdown().await;
    }

    /// There is no way to have a model clone audio the request itself carries: fields that
    /// would carry it are not part of the request the worker gets.
    #[tokio::test]
    async fn audio_sent_with_a_speech_request_is_never_cloned() {
        let (standins, models, base) =
            server_with("gateway-inline", &[("tone", 10, &[])], CLONES).await;
        let pcm = base64(&vec![0x10; 48_000]);
        for extra in [
            json!({"reference": {"audio": pcm, "text": "hi", "language": "en"}}),
            json!({"ref_audio": pcm, "ref_text": "hi"}),
            json!({"audio_sample": pcm, "consent": "cons_x"}),
            json!({"voice": {"id": "Tone", "reference": {"audio": pcm}}}),
            json!({"voice": {"id": "Tone", "audio_sample": pcm}}),
            json!({"extra_body": {"reference": {"audio": pcm}}}),
        ] {
            let mut body = tone(extra.clone());
            body["response_format"] = json!("pcm");
            let response = speak(&base, body).await;
            assert_eq!(response.status(), StatusCode::OK, "{extra}");
            response.bytes().await.unwrap();
            assert_eq!(last_reference(&standins), "reference null", "{extra}");
        }
        // A stored voice's id with audio of its own beside it: not found, nothing started.
        let unknown = format!("voice_{}", "1".repeat(32));
        let response = speak(
            &base,
            json!({"model": "tone", "input": "hi", "voice": {"id": unknown, "audio": pcm}}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        // Making a voice needs a consent the store holds.
        let fake = format!("cons_{}", "2".repeat(32));
        for consent in [fake.as_str(), "", "../consents/x"] {
            let (status, body) = new_voice(&base, consent, &[]).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{consent}: {body}");
            assert_eq!(body["error"]["param"], "consent");
        }
        let sample = recording(4.0, 0.3);
        let response = upload(
            &base,
            "/v1/audio/voices",
            &[("name", b"x", false), ("audio_sample", &sample, true)],
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(files(&standins.dir.join("data")).is_empty());
        assert!(!standins.events("tone").contains("reference ["));
        models.shutdown().await;
    }

    /// Fails if a recording without enough speech, as the detector finds it, is kept as a consent
    /// or a voice sample, or if either is made when no detector can be loaded.
    #[tokio::test]
    async fn consents_and_samples_must_hold_speech() {
        let (standins, models, base) =
            server_with("gateway-speech", &[("tone", 10, &[])], CLONES).await;
        let data = standins.dir.join("data");
        // Above the silence floor, below the stand-in detector's speech.
        let quiet = recording(3.0, 0.005);
        let fields = [
            ("name", &b"Asha"[..], false),
            ("language", &b"en"[..], false),
            ("recording", &quiet[..], true),
        ];
        let response = upload(&base, "/v1/audio/voice_consents", &fields).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["error"]["param"], "recording");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("0.0 seconds of speech"),
            "{body}"
        );
        let consent = new_consent(&base).await;
        // 1.5 s of speech in a 4 s sample: a sample needs two.
        let mut half = recording(1.5, 0.3);
        let quiet = recording(2.5, 0.005);
        half.extend_from_slice(&quiet[44..]);
        let length = (half.len() - 44) as u32;
        half[40..44].copy_from_slice(&length.to_le_bytes());
        let fields = [
            ("name", &b"Asha"[..], false),
            ("consent", consent.as_bytes(), false),
            ("audio_sample", &half[..], true),
        ];
        let response = upload(&base, "/v1/audio/voices", &fields).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["error"]["param"], "audio_sample", "{body}");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains("1.5 seconds of speech"), "{body}");
        assert_eq!(files(&data.join("voices")), Vec::<String>::new());
        models.shutdown().await;

        // No detector: nothing is made unchecked.
        let other = standins.dir.join("data-undetected");
        let detectors: Detectors =
            Arc::new(|| Box::pin(async { Err(anyhow!("no detector here")) }));
        let base = serve_with(models.clone(), &other, detectors).await;
        let fields = [
            ("name", &b"Asha"[..], false),
            ("language", &b"en"[..], false),
            ("recording", &recording(2.0, 0.3)[..], true),
        ];
        let response = upload(&base, "/v1/audio/voice_consents", &fields).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body: Value = response.json().await.unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("no detector here"),
            "{body}"
        );
        assert_eq!(files(&other), Vec::<String>::new());
    }

    /// Fails if a consent deleted while a request waits for the model's turn can still be cloned
    /// from: deleting a consent is how it is revoked.
    #[tokio::test]
    async fn a_consent_deleted_while_a_request_waits_is_not_cloned_from() {
        // Each request takes the model's one turn for about 1.5 s.
        let paced = &["--seconds", "3"][..];
        let (standins, models, base) =
            server_with("gateway-revoked", &[("tone", 10, paced)], CLONES).await;
        let data = standins.dir.join("data");
        let consent = new_consent(&base).await;
        let (_, voice) = new_voice(&base, &consent, &[]).await;
        let mut first = speak(&base, tone(json!({"response_format": "pcm"}))).await;
        assert_eq!(first.status(), StatusCode::OK);
        let reader = tokio::spawn(async move { while let Ok(Some(_)) = first.chunk().await {} });
        let waiting = tokio::spawn({
            let base = base.clone();
            let body = json!({"model": "tone", "input": "hi", "voice": voice["id"], "response_format": "pcm"});
            async move {
                let response = speak(&base, body).await;
                (response.status(), response.json::<Value>().await.ok())
            }
        });
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(!waiting.is_finished(), "it did not wait for the turn");
        let (status, _) = delete(&base, &format!("/v1/audio/voice_consents/{consent}")).await;
        assert_eq!(status, StatusCode::OK);
        let (status, body) = waiting.await.unwrap();
        assert_eq!(status, StatusCode::NOT_FOUND, "{body:?}");
        assert_eq!(body.unwrap()["error"]["code"], "voice_not_found");
        reader.await.unwrap();
        assert_eq!(
            last_reference(&standins),
            "reference null",
            "it was cloned from"
        );
        let events: Vec<_> = audit(&data).iter().map(|l| l["event"].clone()).collect();
        assert!(!events.contains(&json!("speech.cloned")), "{events:?}");
        models.shutdown().await;
    }

    /// Fails if a synthesis in a stored voice, or a new consent, can go unrecorded.
    #[tokio::test]
    async fn nothing_is_cloned_or_stored_that_the_audit_log_cannot_record() {
        let (standins, models, base) =
            server_with("gateway-unaudited", &[("tone", 10, &[])], CLONES).await;
        let data = standins.dir.join("data");
        let consent = new_consent(&base).await;
        let (_, voice) = new_voice(&base, &consent, &[]).await;
        // A directory where the log should be: it cannot be appended to.
        std::fs::remove_file(data.join("audit.log")).unwrap();
        std::fs::create_dir(data.join("audit.log")).unwrap();
        let body =
            json!({"model": "tone", "input": "hi", "voice": voice["id"], "response_format": "pcm"});
        let response = speak(&base, body).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert!(!standins.events("tone").contains("reference"), "it spoke");
        let fields = [
            ("name", &b"Asha"[..], false),
            ("language", &b"en"[..], false),
            ("recording", &recording(2.0, 0.3)[..], true),
        ];
        let response = upload(&base, "/v1/audio/voice_consents", &fields).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let (_, listed) = get_json(&base, "/v1/audio/voice_consents").await;
        assert_eq!(listed["data"].as_array().unwrap().len(), 1);
        models.shutdown().await;
    }

    #[tokio::test]
    async fn recordings_are_bounded_decoded_and_never_kept_when_refused() {
        let (standins, _models, base) =
            server_with("gateway-uploads", &[("tone", 10, &[])], CLONES).await;
        let data = standins.dir.join("data");
        let consent_with = async |name: &[u8], language: &[u8], file: &[u8]| {
            let fields = [
                ("name", name, false),
                ("language", language, false),
                ("recording", file, true),
            ];
            let response = upload(&base, "/v1/audio/voice_consents", &fields).await;
            let status = response.status();
            (status, response.json::<Value>().await.unwrap())
        };
        let ok = recording(2.0, 0.3);
        let long_name = "n".repeat(257);
        for (name, language, file, param) in [
            (&b"Asha"[..], &b"en"[..], recording(0.5, 0.3), "recording"),
            (b"Asha", b"en", recording(61.0, 0.3), "recording"),
            (b"Asha", b"en", recording(2.0, 0.0), "recording"),
            (b"Asha", b"en", b"not audio at all".to_vec(), "recording"),
            (b"", b"en", ok.clone(), "name"),
            (long_name.as_bytes(), b"en", ok.clone(), "name"),
            (b"Asha", b"", ok.clone(), "language"),
            (b"Asha", b"en_US", ok.clone(), "language"),
            (b"Asha", b"../../x", ok.clone(), "language"),
        ] {
            let (status, body) = consent_with(name, language, &file).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{param}: {body}");
            assert_eq!(body["error"]["param"], param, "{body}");
        }
        let over = vec![0_u8; MAX_RECORDING_BYTES + 1];
        let (status, _) = consent_with(b"Asha", b"en", &over).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        // Twenty minutes in 9.6 MB: refused by the decoder at 61 s, not once it is all unpacked
        // (the message is the decoder's limit, not the duration check after it).
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 8000,
            bits_per_sample: 8,
            sample_format: hound::SampleFormat::Int,
        };
        let mut long = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut long, spec).unwrap();
        for i in 0..20 * 60 * 8000 {
            writer.write_sample((i % 50) as i8 - 25).unwrap();
        }
        writer.finalize().unwrap();
        let (status, body) = consent_with(b"Asha", b"en", long.get_ref()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            body["error"]["message"],
            "`recording` is longer than 60 seconds"
        );
        // NaN is not quieter than the silence threshold, nor anything else: refused at decode.
        let spec = hound::WavSpec {
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
            sample_rate: voices::SAMPLE_RATE,
            ..spec
        };
        let mut nan = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut nan, spec).unwrap();
        for _ in 0..2 * voices::SAMPLE_RATE {
            writer.write_sample(f32::NAN).unwrap();
        }
        writer.finalize().unwrap();
        let (status, body) = consent_with(b"Asha", b"en", nan.get_ref()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["param"], "recording");

        let consent = new_consent(&base).await;
        for (extra, param) in [
            (vec![("transcript", &b"Hello."[..], false)], "language"),
            (vec![("language", &b"en"[..], false)], "transcript"),
            (
                vec![
                    ("transcript", &b"Hello."[..], false),
                    ("language", &b"EN"[..], false),
                ],
                "language",
            ),
            (vec![("type", &b"prompt"[..], false)], "type"),
        ] {
            let (status, body) = new_voice(&base, &consent, &extra).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(body["error"]["param"], param, "{body}");
        }
        let short = recording(2.0, 0.3);
        let fields = [
            ("name", &b"x"[..], false),
            ("consent", consent.as_bytes(), false),
            ("audio_sample", &short[..], true),
        ];
        let response = upload(&base, "/v1/audio/voices", &fields).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        // Only the one consent made above is on disk.
        let kept = files(&data);
        assert_eq!(kept.len(), 3, "{kept:?}");
    }

    /// Fails without the bounded drain, as for transcription: the consent and voice uploads are
    /// refused, or found too large, before their recordings are read, and nothing is kept.
    #[tokio::test]
    async fn a_refused_or_oversized_recording_gets_a_readable_answer_and_is_not_kept() {
        let (standins, _models, base) =
            server_with("gateway-recording-drain", &[("tone", 10, &[])], CLONES).await;
        let data = standins.dir.join("data");
        let before = files(&data);
        for (path, field) in [
            ("/v1/audio/voice_consents", "recording"),
            ("/v1/audio/voices", "audio_sample"),
        ] {
            for (origin, length, status) in [
                (Some("http://evil.test"), 5 * 1024 * 1024, "403"),
                (None, MAX_RECORDING_BYTES + 5 * 1024 * 1024, "413"),
            ] {
                let origin = origin.map_or(String::new(), |o| format!("origin: {o}\r\n"));
                let head = format!(
                    "POST {path} HTTP/1.1\r\nhost: {{host}}\r\n{origin}\
                     content-type: multipart/form-data; boundary=x\r\ncontent-length: {length}\r\n\r\n\
                     --x\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\nx\r\n\
                     --x\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"a.wav\"\r\n\r\n"
                );
                let answer = upload_then_read(&base, &head, length - 200).await;
                assert!(
                    answer.starts_with(&format!("HTTP/1.1 {status}")),
                    "{path}: {answer}"
                );
                assert!(answer.contains("\"error\""), "{path}: {answer}");
            }
        }
        assert_eq!(files(&data), before);
        assert!(audit(&data).is_empty());
        assert!(standins.pids("tone").is_empty(), "a worker started");
    }

    #[tokio::test]
    async fn the_voice_routes_refuse_web_pages_and_foreign_hosts() {
        let (standins, _models, base) =
            server_with("gateway-voice-access", &[("tone", 10, &[])], CLONES).await;
        let port = base.rsplit(':').next().unwrap().to_owned();
        let consent = new_consent(&base).await;
        let client = reqwest::Client::new();
        let id = format!("cons_{}", "0".repeat(32));
        let requests = [
            client.get(format!("{base}/v1/audio/voice_consents")),
            client.get(format!("{base}/v1/audio/voice_consents/{consent}")),
            client.delete(format!("{base}/v1/audio/voice_consents/{consent}")),
            client
                .post(format!("{base}/v1/audio/voice_consents/{consent}"))
                .json(&json!({"name": "x"})),
            client
                .post(format!("{base}/v1/audio/voice_consents"))
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=x")
                .body("--x--\r\n"),
            client
                .post(format!("{base}/v1/audio/voices"))
                .header(header::CONTENT_TYPE, "multipart/form-data; boundary=x")
                .body("--x--\r\n"),
            client.delete(format!("{base}/v1/audio/voices/voice_{}", &id[5..])),
        ];
        for request in requests {
            for (name, value, code) in [
                (
                    header::ORIGIN,
                    "http://evil.test".to_owned(),
                    "origin_not_allowed",
                ),
                (
                    header::HOST,
                    format!("evil.test:{port}"),
                    "host_not_allowed",
                ),
            ] {
                let response = request
                    .try_clone()
                    .unwrap()
                    .header(name, &value)
                    .send()
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::FORBIDDEN);
                let body: Value = response.json().await.unwrap();
                assert_eq!(body["error"]["code"], code);
            }
        }
        // The consent is still there, untouched.
        let (status, _) = get_json(&base, &format!("/v1/audio/voice_consents/{consent}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(audit(&standins.dir.join("data")).len(), 1);
    }
}
