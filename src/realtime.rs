//! Live sessions: `WS /v1/realtime`, the transcription form of OpenAI's Realtime protocol in its
//! generally available version (`?intent=transcription`, `session.update` with
//! `session.type = "transcription"`).
//!
//! A client streams 24 kHz 16-bit mono PCM in `input_audio_buffer.append` events. The session
//! resamples it to 16 kHz and runs a voice activity detector on every 32 ms frame. With turn
//! detection on (`server_vad`, the default) the detector decides where each utterance starts and
//! ends; with it off the client commits each utterance itself. Each committed utterance is
//! transcribed whole by the session's speech-to-text model, borrowed from the model manager like
//! any other request, so the memory budget, the per-model turns and the bounded waits all apply.
//! Neither model streams text, so an utterance gets one `delta` carrying its whole transcript and
//! then `completed`.
//!
//! VoxBridge has no language model: conversation sessions and their events (`response.create`
//! and the rest) are refused with an `error` event.

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use anyhow::Context;
use axum::Router;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use futures_util::stream::{SplitSink, SplitStream};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tokio::time::Instant;

use crate::INPUT_SAMPLE_RATE;
use crate::manager::{ModelManager, UseError};
use crate::registry::{Registry, Task};
use crate::stt::SpeechToText;
use crate::supervisor::StartError;
use crate::vad::{Detector, FRAME, Silero};

/// The sample rate the protocol's `audio/pcm` format carries; the only one it allows.
const CLIENT_SAMPLE_RATE: u32 = 24_000;

/// 16 kHz samples per millisecond.
const SAMPLES_PER_MS: u64 = INPUT_SAMPLE_RATE as u64 / 1000;

/// OpenAI's own minimum for a commit.
const MIN_COMMIT_SAMPLES: usize = INPUT_SAMPLE_RATE as usize / 10;

/// How long a connection the server closes stays open for the client to read the end.
const LINGER: Duration = Duration::from_secs(1);

/// Events waiting for the client to read them. Past this the session waits for the client.
const OUTGOING: usize = 64;

/// What `server_vad` means when a field is left out: OpenAI's documented defaults.
const DEFAULT_VAD: Vad = Vad {
    threshold: 0.5,
    prefix_padding_ms: 300,
    silence_duration_ms: 500,
};

/// Turn-detection settings are honoured inside these bounds and clamped to them; the effective
/// values come back in `session.updated`.
const THRESHOLD: (f64, f64) = (0.05, 0.95);
const PREFIX_PADDING_MS: (f64, f64) = (0.0, 2000.0);
const SILENCE_DURATION_MS: (f64, f64) = (100.0, 5000.0);

/// How far below the threshold a frame must fall to count as silence once speech has started:
/// Silero's own rule, so one frame near the threshold does not end an utterance.
const HYSTERESIS: f32 = 0.15;

/// With turn detection off, the probability at which a frame counts as speech when deciding
/// whether audio that reached the utterance limit holds anything to transcribe.
const SPEECH: f32 = 0.5;

/// Every bound on one session, and on how many run at once.
#[derive(Clone, Debug)]
pub struct Limits {
    /// The longest utterance: when speech, or the uncommitted audio with turn detection off,
    /// reaches it, it is committed as is. Lower when the model's `max_audio_seconds` is.
    pub max_utterance: Duration,
    /// Committed audio a session may hold while it waits for, or is in, transcription. Past it
    /// the session stops reading from the client until transcription catches up.
    pub max_buffered: Duration,
    /// The largest message the client may send.
    pub max_message_bytes: usize,
    /// Messages per second a client may send, as a sustained rate with a burst of one second's
    /// worth; faster clients are read more slowly.
    pub messages_per_second: u32,
    /// A session that hears nothing from its client for this long, not even a ping, is ended.
    pub idle: Duration,
    /// The longest a session lasts.
    pub lifetime: Duration,
    /// Sessions open at once; more are refused with 503.
    pub sessions: usize,
    /// A client that accepts no event for this long is given up on.
    pub client_stall: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            // IndicConformer's own limit, and Whisper's window.
            max_utterance: Duration::from_secs(30),
            max_buffered: Duration::from_secs(60),
            // 1 MiB of base64 is 22 s of 24 kHz audio; the clients send 20 to 50 ms at a time.
            // OpenAI allows 15 MiB.
            max_message_bytes: 1024 * 1024,
            // Ten-millisecond chunks are 100 a second; twice that leaves room.
            messages_per_second: 200,
            idle: Duration::from_secs(60),
            lifetime: Duration::from_secs(30 * 60),
            sessions: 16,
            client_stall: Duration::from_secs(30),
        }
    }
}

/// What a live session needs from the server: models to transcribe with, and a detector.
pub trait Engines: Send + Sync + 'static {
    fn registry(&self) -> &Registry;

    /// The speech-to-text model `id`, and a hold on it to keep for as long as it is used.
    fn recognizer(
        &self,
        id: &str,
    ) -> impl Future<Output = Result<(Arc<dyn SpeechToText>, Hold), UseError>> + Send;

    /// A fresh voice activity detector for one session.
    fn detector(&self) -> impl Future<Output = anyhow::Result<Box<dyn Detector>>> + Send;
}

/// Keeps a model in use while it lives.
pub type Hold = Box<dyn Send>;

impl Engines for ModelManager {
    fn registry(&self) -> &Registry {
        ModelManager::registry(self)
    }

    async fn recognizer(&self, id: &str) -> Result<(Arc<dyn SpeechToText>, Hold), UseError> {
        let (model, in_use) = self.speech_to_text(id).await?;
        Ok((model, Box::new(in_use)))
    }

    async fn detector(&self) -> anyhow::Result<Box<dyn Detector>> {
        let (manifest, backend) = self
            .registry()
            .iter()
            .filter(|m| m.has_task(Task::Vad))
            .find_map(|m| Some((m, m.backend_here()?)))
            .context("no voice activity detector has a backend on this platform")?;
        let dir =
            crate::weights::fetch_all(&manifest.repository, &manifest.revision, &backend.files)
                .await?;
        let path = dir.join(&backend.files[0]);
        // ponytail: each session loads its own copy (about 2 MB of weights); a shared session
        // pool would save memory past a few dozen sessions.
        tokio::task::spawn_blocking(move || {
            let silero = Silero::new(&crate::onnx_environment()?, &path)
                .with_context(|| format!("loading {}", path.display()))?;
            Ok(Box::new(silero) as Box<dyn Detector>)
        })
        .await?
    }
}

struct Live<E> {
    engines: Arc<E>,
    limits: Limits,
    sessions: Arc<Semaphore>,
}

/// `WS /v1/realtime`, served by `engines` within `limits`.
pub fn router<E: Engines>(engines: Arc<E>, limits: Limits) -> Router {
    let sessions = Arc::new(Semaphore::new(limits.sessions));
    let live = Arc::new(Live {
        engines,
        limits,
        sessions,
    });
    Router::new()
        .route("/v1/realtime", get(connect::<E>))
        .with_state(live)
}

/// The query of the opening request.
#[derive(Deserialize)]
struct Connect {
    intent: Option<String>,
    /// LiveKit names the model here for hosts other than OpenAI's.
    model: Option<String>,
    call_id: Option<String>,
}

async fn connect<E: Engines>(
    State(live): State<Arc<Live<E>>>,
    Query(query): Query<Connect>,
    upgrade: WebSocketUpgrade,
) -> Response {
    let Ok(slot) = live.sessions.clone().try_acquire_owned() else {
        let body = json!({"error": {
            "message": "every live session is taken; try again shortly",
            "type": "server_error",
            "param": null,
            "code": null,
        }});
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            [(header::RETRY_AFTER, "10")],
            axum::Json(body),
        )
            .into_response();
    };
    let limit = live.limits.max_message_bytes;
    upgrade
        .max_message_size(limit)
        .max_frame_size(limit)
        .on_upgrade(move |socket| run(socket, live, query, slot))
}

/// An event or the closing frame, on its way to the client.
enum Outgoing {
    Event(Value),
    Close(u16, &'static str),
}

/// How a session ended.
enum End {
    /// The client went away or closed the socket.
    Gone,
    /// The opening request asked for something this server does not serve; the error was sent.
    Refused,
    Idle,
    Expired,
    /// A message over the size limit, or a frame that was not valid.
    Unreadable,
    Internal,
}

async fn run<E: Engines>(
    socket: WebSocket,
    live: Arc<Live<E>>,
    query: Connect,
    _slot: OwnedSemaphorePermit,
) {
    let (sink, stream) = socket.split();
    let (out, outgoing) = mpsc::channel(OUTGOING);
    let writer = tokio::spawn(write(sink, outgoing, live.limits.client_stall));
    let end = serve(&live, query, stream, &out).await;
    // The session's transcription has stopped by now: `serve` cancelled it as it returned.
    let limits = &live.limits;
    let farewell = match end {
        End::Gone => None,
        End::Refused => Some((None, 1008, "refused")),
        End::Idle => Some((
            Some(Refusal::request(
                "idle_timeout",
                None,
                format!(
                    "no message from the client for {} seconds; the session is closed",
                    limits.idle.as_secs()
                ),
            )),
            1000,
            "idle",
        )),
        End::Expired => Some((
            Some(Refusal::request(
                "session_expired",
                None,
                format!(
                    "the session reached its maximum duration of {} minutes",
                    limits.lifetime.as_secs() / 60
                ),
            )),
            1000,
            "expired",
        )),
        End::Unreadable => Some((
            Some(Refusal::request(
                "message_unreadable",
                None,
                format!(
                    "a message was larger than {} bytes, or was not a valid WebSocket frame; \
                     the session is closed",
                    limits.max_message_bytes
                ),
            )),
            1009,
            "unreadable",
        )),
        End::Internal => Some((Some(Refusal::internal()), 1011, "internal error")),
    };
    if let Some((refusal, code, reason)) = farewell {
        if let Some(refusal) = refusal {
            let _ = out.send(Outgoing::Event(refusal.event(None))).await;
        }
        let _ = out.send(Outgoing::Close(code, reason)).await;
    }
    drop(out);
    let _ = tokio::time::timeout(live.limits.client_stall, writer).await;
}

/// Send what the session produces, stamping each event with its id, until the session is done
/// or the client stops accepting events.
async fn write(
    mut sink: SplitSink<WebSocket, Message>,
    mut outgoing: mpsc::Receiver<Outgoing>,
    stall: Duration,
) {
    let mut sent = 0_u64;
    while let Some(next) = outgoing.recv().await {
        let (message, last) = match next {
            Outgoing::Event(mut event) => {
                sent += 1;
                event["event_id"] = json!(format!("event_{sent}"));
                (Message::Text(event.to_string().into()), false)
            }
            Outgoing::Close(code, reason) => (
                Message::Close(Some(CloseFrame {
                    code,
                    reason: reason.into(),
                })),
                true,
            ),
        };
        match tokio::time::timeout(stall, sink.send(message)).await {
            Ok(Ok(())) if !last => {}
            Ok(Ok(())) => {
                // Hold the connection open a moment before it is dropped: unread input (the
                // rest of an oversized message) would make the system reset it at once, and
                // the client could lose the last event and the closing frame.
                tokio::time::sleep(LINGER.min(stall)).await;
                return;
            }
            _ => return,
        }
    }
    let _ = tokio::time::timeout(stall, sink.close()).await;
}

/// Read and answer the client until the session ends one way or another. Transcription still
/// running when this returns is cancelled.
async fn serve<E: Engines>(
    live: &Arc<Live<E>>,
    query: Connect,
    mut stream: SplitStream<WebSocket>,
    out: &mpsc::Sender<Outgoing>,
) -> End {
    let limits = &live.limits;
    let refuse = |refusal: Refusal| async move {
        let _ = out.send(Outgoing::Event(refusal.event(None))).await;
        End::Refused
    };
    if query.intent.as_deref() != Some("transcription") || query.call_id.is_some() {
        return refuse(Refusal::request(
            "unsupported_session",
            Some("intent"),
            "VoxBridge has no language model and serves transcription sessions only: connect \
             with `?intent=transcription`",
        ))
        .await;
    }
    let mut config = Config::new(limits.max_utterance);
    if let Some(model) = query.model {
        config.model = Some(model);
        if let Err(refusal) = config.check(live.engines.registry(), false) {
            return refuse(refusal).await;
        }
    }
    let detector = match live.engines.detector().await {
        Ok(detector) => detector,
        Err(e) => {
            eprintln!("live session: no voice activity detector: {e:#}");
            return End::Internal;
        }
    };
    let mut session = Session::new(config, detector);
    let created = json!({"type": "session.created", "session": session.describe()});
    if out.send(Outgoing::Event(created)).await.is_err() {
        return End::Gone;
    }

    // Set when this function returns, however it returns: transcription in progress stops.
    let cancel = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let (queue, queued) = mpsc::unbounded_channel();
    let _transcriber = AbortOnDrop(tokio::spawn(transcribe_all(
        live.engines.clone(),
        queued,
        out.clone(),
        cancel.0.clone(),
    )));
    // Counted in 16 kHz samples; the unbounded queue above holds no more than this.
    let max_buffered = samples(limits.max_buffered);
    let buffered = Arc::new(Semaphore::new(max_buffered));
    let mut bucket = Bucket::new(limits.messages_per_second);
    let lifetime = tokio::time::sleep(limits.lifetime);
    tokio::pin!(lifetime);

    loop {
        let next = tokio::select! {
            () = &mut lifetime => return End::Expired,
            () = out.closed() => return End::Gone,
            next = tokio::time::timeout(limits.idle, stream.next()) => next,
        };
        let message = match next {
            Err(_) => return End::Idle,
            Ok(None) | Ok(Some(Ok(Message::Close(_)))) => return End::Gone,
            Ok(Some(Err(_))) => return End::Unreadable,
            Ok(Some(Ok(message))) => message,
        };
        bucket.take().await;
        let text = match message {
            Message::Text(text) => text,
            Message::Binary(_) => {
                let refusal = Refusal::request(
                    "invalid_message",
                    None,
                    "events are JSON text messages; binary messages are not part of the protocol",
                );
                if out
                    .send(Outgoing::Event(refusal.event(None)))
                    .await
                    .is_err()
                {
                    return End::Gone;
                }
                continue;
            }
            // Pings are answered by the WebSocket layer; they count as activity all the same.
            _ => continue,
        };
        // The detector runs here, off the async threads.
        let engines = live.engines.clone();
        let handled = tokio::task::spawn_blocking(move || {
            let actions = session.handle(&text, engines.registry());
            (session, actions)
        })
        .await;
        let actions;
        (session, actions) = match handled {
            Ok(handled) => handled,
            Err(e) => {
                eprintln!("live session: handling a message failed: {e}");
                return End::Internal;
            }
        };
        for action in actions {
            match action {
                Action::Send(event) => {
                    if out.send(Outgoing::Event(event)).await.is_err() {
                        return End::Gone;
                    }
                }
                Action::Transcribe(utterance) => {
                    // Waits, reading nothing more from the client, while the session already
                    // holds its share of audio.
                    let needed = utterance.samples.len().min(max_buffered) as u32;
                    let permit = tokio::select! {
                        permit = buffered.clone().acquire_many_owned(needed) => {
                            permit.expect("never closed")
                        }
                        () = &mut lifetime => return End::Expired,
                        () = out.closed() => return End::Gone,
                    };
                    let _ = queue.send((utterance, permit));
                }
                Action::Fail(e) => {
                    eprintln!("live session: {e:#}");
                    return End::Internal;
                }
            }
        }
    }
}

/// Transcribe each committed utterance in turn and send its result.
async fn transcribe_all<E: Engines>(
    engines: Arc<E>,
    mut queued: mpsc::UnboundedReceiver<(Utterance, OwnedSemaphorePermit)>,
    out: mpsc::Sender<Outgoing>,
    cancel: Arc<AtomicBool>,
) {
    while let Some((utterance, _buffered)) = queued.recv().await {
        let item_id = utterance.item_id.clone();
        let seconds = utterance.samples.len() as f64 / f64::from(INPUT_SAMPLE_RATE);
        let events = match transcribe(&*engines, utterance, &cancel).await {
            Ok(text) => {
                let mut events = Vec::new();
                // Neither model streams text: one delta carries the whole transcript.
                if !text.is_empty() {
                    events.push(json!({
                        "type": "conversation.item.input_audio_transcription.delta",
                        "item_id": item_id,
                        "content_index": 0,
                        "delta": text,
                    }));
                }
                events.push(json!({
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": item_id,
                    "content_index": 0,
                    "transcript": text,
                    // VoxBridge counts no tokens; the utterance's length is the usage.
                    "usage": {"type": "duration", "seconds": seconds},
                }));
                events
            }
            Err(message) => vec![failed(&item_id, message)],
        };
        for event in events {
            if out.send(Outgoing::Event(event)).await.is_err() {
                return;
            }
        }
    }
}

/// The transcript of `utterance`, or the message to give the client.
async fn transcribe<E: Engines>(
    engines: &E,
    utterance: Utterance,
    cancel: &Arc<AtomicBool>,
) -> Result<String, String> {
    let (model, hold) = engines
        .recognizer(&utterance.model)
        .await
        .map_err(|e| match e {
            UseError::Busy => "the model is busy; try again shortly".to_owned(),
            UseError::Starting => "the model is still starting; try again shortly".to_owned(),
            UseError::Start(e @ (StartError::NoRoom { .. } | StartError::Closed)) => e.to_string(),
            UseError::Start(StartError::Failed(e)) => {
                eprintln!("live session: loading `{}`: {e:#}", utterance.model);
                INTERNAL.to_owned()
            }
        })?;
    let flag = cancel.clone();
    let id = utterance.model.clone();
    let transcribed = tokio::task::spawn_blocking(move || {
        let _hold = hold;
        model.transcribe(&utterance.samples, utterance.language.as_deref(), &flag)
    })
    .await;
    match transcribed {
        Ok(Ok(transcript)) => Ok(transcript.text),
        Ok(Err(e)) => {
            if !cancel.load(Ordering::Relaxed) {
                eprintln!("live session: transcribing with `{id}`: {e:#}");
            }
            Err(INTERNAL.to_owned())
        }
        Err(e) => {
            eprintln!("live session: transcribing with `{id}`: {e}");
            Err(INTERNAL.to_owned())
        }
    }
}

const INTERNAL: &str = "internal server error";

fn failed(item_id: &str, message: impl Into<String>) -> Value {
    json!({
        "type": "conversation.item.input_audio_transcription.failed",
        "item_id": item_id,
        "content_index": 0,
        "error": {"type": "server_error", "code": null, "message": message.into(), "param": null},
    })
}

struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Reads at most `rate` messages a second on average, with a burst of one second's worth.
struct Bucket {
    rate: f64,
    tokens: f64,
    at: Instant,
}

impl Bucket {
    fn new(rate: u32) -> Self {
        let rate = f64::from(rate.max(1));
        Self {
            rate,
            tokens: rate,
            at: Instant::now(),
        }
    }

    async fn take(&mut self) {
        let now = Instant::now();
        self.tokens = (self.tokens + (now - self.at).as_secs_f64() * self.rate).min(self.rate);
        self.at = now;
        if self.tokens < 1.0 {
            let wait = (1.0 - self.tokens) / self.rate;
            tokio::time::sleep(Duration::from_secs_f64(wait)).await;
            self.tokens = 1.0;
            self.at = Instant::now();
        }
        self.tokens -= 1.0;
    }
}

/// 16 kHz samples in `duration`.
fn samples(duration: Duration) -> usize {
    (duration.as_secs_f64() * f64::from(INPUT_SAMPLE_RATE)) as usize
}

/// An `error` event's contents.
#[derive(Debug)]
struct Refusal {
    kind: &'static str,
    code: &'static str,
    param: Option<String>,
    message: String,
}

impl Refusal {
    fn request(code: &'static str, param: Option<&str>, message: impl Into<String>) -> Self {
        Self {
            kind: "invalid_request_error",
            code,
            param: param.map(str::to_owned),
            message: message.into(),
        }
    }

    fn invalid(param: &str, message: impl Into<String>) -> Self {
        Self::request("invalid_value", Some(param), message)
    }

    fn unsupported(param: &str, message: impl Into<String>) -> Self {
        Self::request("unsupported_value", Some(param), message)
    }

    fn internal() -> Self {
        Self {
            kind: "server_error",
            code: "server_error",
            param: None,
            message: INTERNAL.to_owned(),
        }
    }

    /// The `error` event, naming the client event that caused it when it had an id.
    fn event(&self, client_event: Option<&str>) -> Value {
        json!({"type": "error", "error": {
            "type": self.kind,
            "code": self.code,
            "message": self.message,
            "param": self.param,
            "event_id": client_event,
        }})
    }
}

/// `server_vad`'s settings, in force.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Vad {
    threshold: f64,
    prefix_padding_ms: u64,
    silence_duration_ms: u64,
}

/// A session's configuration.
#[derive(Clone)]
struct Config {
    model: Option<String>,
    language: Option<String>,
    /// `None` when turn detection is off.
    vad: Option<Vad>,
    /// The session's limit before the model's own.
    max_utterance: Duration,
    /// The longest utterance for the model in use, in 16 kHz samples.
    max_samples: usize,
    /// The model cannot detect the language and none is set: utterances cannot be transcribed.
    needs_language: bool,
}

impl Config {
    fn new(max_utterance: Duration) -> Self {
        Self {
            model: None,
            language: None,
            vad: Some(DEFAULT_VAD),
            max_utterance,
            max_samples: samples(max_utterance),
            needs_language: false,
        }
    }

    /// Check the model and language against the registry, and take the model's audio limit.
    /// `require_language`: refuse a model that cannot detect the language when none is set.
    fn check(&mut self, registry: &Registry, require_language: bool) -> Result<(), Refusal> {
        const MODEL: &str = "session.audio.input.transcription.model";
        const LANGUAGE: &str = "session.audio.input.transcription.language";
        self.max_samples = samples(self.max_utterance);
        self.needs_language = false;
        let Some(id) = &self.model else {
            return Ok(());
        };
        let manifest = registry.get(id).ok_or_else(|| {
            Refusal::request(
                "model_not_found",
                Some(MODEL),
                format!("model `{id}` does not exist"),
            )
        })?;
        if !manifest.has_task(Task::Stt) {
            return Err(Refusal::invalid(
                MODEL,
                format!("model `{id}` does not do speech-to-text"),
            ));
        }
        if let Some(reason) = manifest.unavailable_here() {
            return Err(Refusal::invalid(
                MODEL,
                format!("model `{id}` is not available: {reason}"),
            ));
        }
        match &self.language {
            Some(language) if !manifest.languages.contains(language) => {
                return Err(Refusal::invalid(
                    LANGUAGE,
                    format!("model `{id}` does not list language `{language}`"),
                ));
            }
            None if !manifest.capabilities.contains_key("language_detection") => {
                if require_language {
                    return Err(Refusal::invalid(
                        LANGUAGE,
                        format!("model `{id}` does not detect the language; set `{LANGUAGE}`"),
                    ));
                }
                self.needs_language = true;
            }
            _ => {}
        }
        if let Some(max) = manifest.max_audio_seconds {
            self.max_samples = self
                .max_samples
                .min((max * f64::from(INPUT_SAMPLE_RATE)) as usize);
        }
        Ok(())
    }

    /// This configuration with `session.update`'s `session` applied, all or nothing.
    fn updated(&self, session: Option<&Value>, registry: &Registry) -> Result<Self, Refusal> {
        let session = object(session.unwrap_or(&Value::Null), "session")?;
        only(session, &["type", "audio", "include"], "session")?;
        match session.get("type").and_then(Value::as_str) {
            Some("transcription") => {}
            Some("realtime") => {
                return Err(Refusal::unsupported(
                    "session.type",
                    "VoxBridge has no language model, so it serves `transcription` sessions only",
                ));
            }
            _ => {
                return Err(Refusal::invalid(
                    "session.type",
                    "`session.type` must be `transcription`",
                ));
            }
        }
        match session.get("include") {
            None | Some(Value::Null) => {}
            Some(Value::Array(include)) if include.is_empty() => {}
            Some(_) => {
                return Err(Refusal::unsupported(
                    "session.include",
                    "log probabilities are not available",
                ));
            }
        }
        let mut config = self.clone();
        let input = match session.get("audio") {
            None => None,
            Some(audio) => {
                let audio = object(audio, "session.audio")?;
                only(audio, &["input"], "session.audio")?;
                audio.get("input")
            }
        };
        if let Some(input) = input {
            let input = object(input, "session.audio.input")?;
            only(
                input,
                &[
                    "format",
                    "transcription",
                    "turn_detection",
                    "noise_reduction",
                ],
                "session.audio.input",
            )?;
            if let Some(format) = input.get("format") {
                check_format(format)?;
            }
            if !matches!(input.get("noise_reduction"), None | Some(Value::Null)) {
                return Err(Refusal::unsupported(
                    "session.audio.input.noise_reduction",
                    "noise reduction is not available",
                ));
            }
            if let Some(transcription) = input.get("transcription") {
                config.apply_transcription(transcription)?;
            }
            if let Some(turn_detection) = input.get("turn_detection") {
                config.vad = turn_detection_from(turn_detection)?;
            }
        }
        config.check(registry, true)?;
        Ok(config)
    }

    fn apply_transcription(&mut self, transcription: &Value) -> Result<(), Refusal> {
        const AT: &str = "session.audio.input.transcription";
        let transcription = object(transcription, AT)?;
        // `prompt`, `keywords` and `delay` are accepted and ignored, as `prompt` is by
        // POST /v1/audio/transcriptions.
        only(
            transcription,
            &[
                "model",
                "language",
                "languages",
                "prompt",
                "keywords",
                "delay",
            ],
            AT,
        )?;
        match transcription.get("model") {
            None => {}
            Some(Value::String(model)) => self.model = Some(model.clone()),
            Some(_) => {
                return Err(Refusal::invalid(
                    "session.audio.input.transcription.model",
                    "`model` must be a model id",
                ));
            }
        }
        let language = match (
            transcription.get("language"),
            transcription.get("languages"),
        ) {
            (Some(_), Some(_)) => {
                return Err(Refusal::invalid(
                    "session.audio.input.transcription.languages",
                    "send `language` or `languages`, not both",
                ));
            }
            (Some(language), None) => Some(language),
            (None, Some(Value::Array(languages))) => match languages.as_slice() {
                [] => Some(&Value::Null),
                [language] => Some(language),
                _ => {
                    return Err(Refusal::unsupported(
                        "session.audio.input.transcription.languages",
                        "one language at a time",
                    ));
                }
            },
            (None, Some(_)) => {
                return Err(Refusal::invalid(
                    "session.audio.input.transcription.languages",
                    "`languages` must be a list of ISO 639-1 codes",
                ));
            }
            (None, None) => None,
        };
        match language {
            None => {}
            Some(Value::Null) => self.language = None,
            Some(Value::String(code)) if code.is_empty() => self.language = None,
            Some(Value::String(code)) => self.language = Some(code.clone()),
            Some(_) => {
                return Err(Refusal::invalid(
                    "session.audio.input.transcription.language",
                    "`language` must be an ISO 639-1 code",
                ));
            }
        }
        Ok(())
    }

    /// The configuration as `session.created` and `session.updated` show it.
    fn describe(&self, id: &str) -> Value {
        let turn_detection = self.vad.map(|vad| {
            json!({
                "type": "server_vad",
                "threshold": vad.threshold,
                "prefix_padding_ms": vad.prefix_padding_ms,
                "silence_duration_ms": vad.silence_duration_ms,
            })
        });
        json!({
            "id": id,
            "object": "realtime.transcription_session",
            "type": "transcription",
            "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": CLIENT_SAMPLE_RATE},
                "transcription": {"model": self.model, "language": self.language},
                "turn_detection": turn_detection,
                "noise_reduction": null,
            }},
            "include": null,
        })
    }
}

fn object<'a>(value: &'a Value, param: &str) -> Result<&'a Map<String, Value>, Refusal> {
    value
        .as_object()
        .ok_or_else(|| Refusal::invalid(param, format!("`{param}` must be an object")))
}

/// Refuse any field of `map` besides `allowed`.
fn only(map: &Map<String, Value>, allowed: &[&str], at: &str) -> Result<(), Refusal> {
    match map.keys().find(|k| !allowed.contains(&k.as_str())) {
        None => Ok(()),
        Some(key) => Err(Refusal::request(
            "unknown_parameter",
            Some(&format!("{at}.{key}")),
            format!("this server does not take `{at}.{key}`"),
        )),
    }
}

fn check_format(format: &Value) -> Result<(), Refusal> {
    const AT: &str = "session.audio.input.format";
    let format = object(format, AT)?;
    only(format, &["type", "rate"], AT)?;
    let pcm = format.get("type").and_then(Value::as_str) == Some("audio/pcm");
    let rate = match format.get("rate") {
        None | Some(Value::Null) => true,
        Some(rate) => rate.as_u64() == Some(u64::from(CLIENT_SAMPLE_RATE)),
    };
    if pcm && rate {
        Ok(())
    } else {
        Err(Refusal::unsupported(
            AT,
            "the only input format is `audio/pcm` at 24000 Hz",
        ))
    }
}

fn turn_detection_from(value: &Value) -> Result<Option<Vad>, Refusal> {
    const AT: &str = "session.audio.input.turn_detection";
    if value.is_null() {
        return Ok(None);
    }
    let settings = object(value, AT)?;
    // `create_response` and `interrupt_response` concern responses, which a transcription
    // session has none of.
    only(
        settings,
        &[
            "type",
            "threshold",
            "prefix_padding_ms",
            "silence_duration_ms",
            "create_response",
            "interrupt_response",
            "idle_timeout_ms",
        ],
        AT,
    )?;
    match settings.get("type").and_then(Value::as_str) {
        None | Some("server_vad") => {}
        Some("semantic_vad") => {
            return Err(Refusal::unsupported(
                "session.audio.input.turn_detection.type",
                "only `server_vad` turn detection is available",
            ));
        }
        Some(_) => {
            return Err(Refusal::invalid(
                "session.audio.input.turn_detection.type",
                "`type` must be `server_vad`",
            ));
        }
    }
    if !matches!(settings.get("idle_timeout_ms"), None | Some(Value::Null)) {
        return Err(Refusal::unsupported(
            "session.audio.input.turn_detection.idle_timeout_ms",
            "`idle_timeout_ms` concerns responses, which a transcription session has none of",
        ));
    }
    let number = |name: &str, default: f64, (low, high): (f64, f64)| match settings.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value.as_f64().map(|v| v.clamp(low, high)).ok_or_else(|| {
            Refusal::invalid(
                &format!("{AT}.{name}"),
                format!("`{name}` must be a number"),
            )
        }),
    };
    Ok(Some(Vad {
        threshold: number("threshold", DEFAULT_VAD.threshold, THRESHOLD)?,
        prefix_padding_ms: number(
            "prefix_padding_ms",
            DEFAULT_VAD.prefix_padding_ms as f64,
            PREFIX_PADDING_MS,
        )?
        .round() as u64,
        silence_duration_ms: number(
            "silence_duration_ms",
            DEFAULT_VAD.silence_duration_ms as f64,
            SILENCE_DURATION_MS,
        )?
        .round() as u64,
    }))
}

/// Committed audio to transcribe.
struct Utterance {
    item_id: String,
    /// 16 kHz mono.
    samples: Vec<f32>,
    model: String,
    language: Option<String>,
}

/// What handling one client message asks of the connection.
enum Action {
    Send(Value),
    Transcribe(Utterance),
    /// The session cannot go on.
    Fail(anyhow::Error),
}

/// Speech in progress, with turn detection on.
struct Speech {
    item_id: String,
    /// Samples of silence since the last frame of speech.
    silence: usize,
}

/// One session's state: its configuration, its audio and where speech is. Synchronous: the
/// connection feeds it each message in turn and carries out what it asks.
struct Session {
    id: String,
    config: Config,
    detector: Box<dyn Detector>,
    resampler: Resampler,
    /// The first byte of a sample that the last append split.
    odd_byte: Option<u8>,
    /// 16 kHz samples short of a whole frame.
    pending: Vec<f32>,
    /// The uncommitted audio of the current item. With turn detection on: the speech so far
    /// and its prefix, or while nobody speaks only the last `prefix_padding_ms`. With it off:
    /// everything since the last commit.
    buffer: Vec<f32>,
    speech: Option<Speech>,
    /// With turn detection off: whether `buffer` holds a frame of speech.
    heard_speech: bool,
    /// 16 kHz samples received in the session.
    received: u64,
    items: u64,
    previous_item: Option<String>,
}

/// Session ids, unique in this process.
static SESSIONS: AtomicU64 = AtomicU64::new(0);

impl Session {
    fn new(config: Config, detector: Box<dyn Detector>) -> Self {
        let n = SESSIONS.fetch_add(1, Ordering::Relaxed) + 1;
        Self {
            id: format!("sess_{}_{n}", std::process::id()),
            config,
            detector,
            resampler: Resampler::new(),
            odd_byte: None,
            pending: Vec::with_capacity(FRAME),
            buffer: Vec::new(),
            speech: None,
            heard_speech: false,
            received: 0,
            items: 0,
            previous_item: None,
        }
    }

    fn describe(&self) -> Value {
        self.config.describe(&self.id)
    }

    /// Handle one text message from the client.
    fn handle(&mut self, text: &str, registry: &Registry) -> Vec<Action> {
        let mut actions = Vec::new();
        let Ok(Value::Object(event)) = serde_json::from_str::<Value>(text) else {
            let refusal = Refusal::request(
                "invalid_json",
                None,
                "the message is not a JSON object; each event is one JSON object",
            );
            actions.push(Action::Send(refusal.event(None)));
            return actions;
        };
        let event_id = event.get("event_id").and_then(Value::as_str);
        let refuse = |refusal: Refusal| Action::Send(refusal.event(event_id));
        match event.get("type").and_then(Value::as_str) {
            Some("session.update") => match self.config.updated(event.get("session"), registry) {
                Ok(config) => {
                    self.reconfigure(config);
                    let updated = json!({"type": "session.updated", "session": self.describe()});
                    actions.push(Action::Send(updated));
                }
                Err(refusal) => actions.push(refuse(refusal)),
            },
            Some("input_audio_buffer.append") => {
                let audio = event.get("audio").and_then(Value::as_str);
                match audio.and_then(base64_decode) {
                    Some(bytes) => {
                        if let Err(e) = self.append(&bytes, &mut actions) {
                            actions.push(Action::Fail(e));
                        }
                    }
                    None => actions.push(refuse(Refusal::invalid(
                        "audio",
                        "`audio` must be base64 of 16-bit PCM",
                    ))),
                }
            }
            Some("input_audio_buffer.commit") => {
                if let Err(refusal) = self.commit_by_client(&mut actions) {
                    actions.push(refuse(refusal));
                }
            }
            Some("input_audio_buffer.clear") => {
                self.clear();
                actions.push(Action::Send(json!({"type": "input_audio_buffer.cleared"})));
            }
            Some(other) if CONVERSATION_EVENTS.contains(&other) => {
                actions.push(refuse(Refusal::unsupported(
                    "type",
                    "VoxBridge has no language model and serves transcription sessions only; \
                     conversation and response events are not available",
                )));
            }
            _ => actions.push(refuse(Refusal::invalid(
                "type",
                "unknown event type; a transcription session takes session.update, \
                 input_audio_buffer.append, input_audio_buffer.commit and \
                 input_audio_buffer.clear",
            ))),
        }
        actions
    }

    fn reconfigure(&mut self, config: Config) {
        if config.vad.is_none() {
            // Speech in progress stays in the buffer for the client to commit.
            self.speech = None;
        }
        self.config = config;
    }

    /// Take in 24 kHz 16-bit PCM, run the detector on each whole 16 kHz frame, and commit
    /// utterances as they end or reach the limit.
    fn append(&mut self, bytes: &[u8], actions: &mut Vec<Action>) -> anyhow::Result<()> {
        let mut joined = Vec::new();
        let bytes = match self.odd_byte.take() {
            Some(first) => {
                joined.reserve(bytes.len() + 1);
                joined.push(first);
                joined.extend_from_slice(bytes);
                &joined[..]
            }
            None => bytes,
        };
        let (whole, rest) = bytes.as_chunks::<2>();
        self.odd_byte = rest.first().copied();
        let pcm: Vec<f32> = whole
            .iter()
            .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0)
            .collect();
        let mut resampled = Vec::with_capacity(pcm.len() * 2 / 3 + 1);
        self.resampler.push(&pcm, &mut resampled);
        for sample in resampled {
            self.pending.push(sample);
            if self.pending.len() == FRAME {
                let frame: [f32; FRAME] = self.pending[..].try_into().expect("a whole frame");
                self.pending.clear();
                self.frame(&frame, actions)?;
            }
        }
        Ok(())
    }

    fn frame(&mut self, frame: &[f32; FRAME], actions: &mut Vec<Action>) -> anyhow::Result<()> {
        let probability = self
            .detector
            .speech_probability(frame)
            .context("voice activity detection")?;
        // The utterance limit: what this frame would take past it is committed first.
        let mut restart = false;
        if self.buffer.len() + FRAME > self.config.max_samples {
            if self.speech.is_some() {
                // Still speaking: commit what there is and go on in a new item, so that every
                // start has its stop.
                self.stop_speech(actions);
                restart = true;
            } else if self.config.vad.is_none() {
                if self.heard_speech {
                    let item_id = self.next_item();
                    self.commit(item_id, actions);
                } else {
                    // Nothing but silence: nothing to commit, and no need to keep it.
                    self.buffer.clear();
                }
            }
        }
        self.received += FRAME as u64;
        self.buffer.extend_from_slice(frame);
        if restart {
            self.start_speech(actions);
        }
        let Some(vad) = self.config.vad else {
            self.heard_speech |= probability >= SPEECH;
            return Ok(());
        };
        // At most half the utterance limit, so speech always has room after its prefix.
        let prefix =
            ((vad.prefix_padding_ms * SAMPLES_PER_MS) as usize).min(self.config.max_samples / 2);
        let Some(speech) = &mut self.speech else {
            if probability >= vad.threshold as f32 {
                self.keep_last(prefix + FRAME);
                self.start_speech(actions);
            } else {
                self.keep_last(prefix);
            }
            return Ok(());
        };
        if probability < (vad.threshold as f32 - HYSTERESIS).max(0.01) {
            speech.silence += FRAME;
        } else {
            speech.silence = 0;
        }
        if speech.silence >= (vad.silence_duration_ms * SAMPLES_PER_MS) as usize {
            self.stop_speech(actions);
        }
        Ok(())
    }

    /// Speech starts at the beginning of the buffer, prefix included.
    fn start_speech(&mut self, actions: &mut Vec<Action>) {
        let item_id = self.next_item();
        let start = self.received - self.buffer.len() as u64;
        actions.push(Action::Send(json!({
            "type": "input_audio_buffer.speech_started",
            "item_id": item_id,
            "audio_start_ms": start / SAMPLES_PER_MS,
        })));
        self.speech = Some(Speech {
            item_id,
            silence: 0,
        });
    }

    /// Speech stops now, trailing silence included, and its item is committed.
    fn stop_speech(&mut self, actions: &mut Vec<Action>) {
        let Some(speech) = self.speech.take() else {
            return;
        };
        actions.push(Action::Send(json!({
            "type": "input_audio_buffer.speech_stopped",
            "item_id": speech.item_id,
            "audio_end_ms": self.received / SAMPLES_PER_MS,
        })));
        self.commit(speech.item_id, actions);
    }

    fn commit_by_client(&mut self, actions: &mut Vec<Action>) -> Result<(), Refusal> {
        if self.speech.is_none() {
            if self.config.vad.is_some() {
                return Err(Refusal::request(
                    "input_audio_buffer_commit_empty",
                    None,
                    "no speech since the last commit: the input audio buffer is empty",
                ));
            }
            if self.buffer.len() + self.pending.len() < MIN_COMMIT_SAMPLES {
                return Err(Refusal::request(
                    "input_audio_buffer_commit_empty",
                    None,
                    "the input audio buffer holds less than 100 ms of audio",
                ));
            }
        }
        // The samples short of a frame go too; the detector never hears them.
        self.received += self.pending.len() as u64;
        self.buffer.append(&mut self.pending);
        if self.speech.is_some() {
            self.stop_speech(actions);
        } else {
            let item_id = self.next_item();
            self.commit(item_id, actions);
        }
        Ok(())
    }

    /// Commit the buffer as item `item_id` and queue it for transcription.
    fn commit(&mut self, item_id: String, actions: &mut Vec<Action>) {
        let samples = std::mem::take(&mut self.buffer);
        self.heard_speech = false;
        actions.push(Action::Send(json!({
            "type": "input_audio_buffer.committed",
            "item_id": item_id,
            "previous_item_id": self.previous_item,
        })));
        self.previous_item = Some(item_id.clone());
        match &self.config.model {
            None => actions.push(Action::Send(failed(
                &item_id,
                "no transcription model is set; send session.update with \
                 session.audio.input.transcription.model",
            ))),
            Some(model) if self.config.needs_language => actions.push(Action::Send(failed(
                &item_id,
                format!(
                    "model `{model}` does not detect the language; send session.update with \
                     session.audio.input.transcription.language"
                ),
            ))),
            Some(model) => actions.push(Action::Transcribe(Utterance {
                item_id,
                samples,
                model: model.clone(),
                language: self.config.language.clone(),
            })),
        }
    }

    fn clear(&mut self) {
        self.buffer.clear();
        self.pending.clear();
        self.speech = None;
        self.heard_speech = false;
    }

    fn keep_last(&mut self, n: usize) {
        if self.buffer.len() > n {
            self.buffer.drain(..self.buffer.len() - n);
        }
    }

    fn next_item(&mut self) -> String {
        self.items += 1;
        format!("item_{}", self.items)
    }
}

/// Client events of conversation sessions, which need a language model.
const CONVERSATION_EVENTS: &[&str] = &[
    "conversation.item.create",
    "conversation.item.delete",
    "conversation.item.retrieve",
    "conversation.item.truncate",
    "output_audio_buffer.clear",
    "response.cancel",
    "response.create",
];

/// 24 kHz to 16 kHz, streaming: each output sample is a windowed-sinc interpolation of the input
/// at its exact position (1.5 input samples apart), low-passed below the new Nyquist frequency so
/// that 8 to 12 kHz does not fold back into speech.
pub(crate) struct Resampler {
    /// Input not yet used up, starting with `TAPS` samples of history.
    input: Vec<f32>,
    /// Where the next output sample sits, in half input samples from `input[0]`.
    position: usize,
}

/// Input samples on each side of an output sample: 1.3 ms of lookahead.
const TAPS: usize = 32;

/// The low-pass cut-off: 7 kHz, as a fraction of the 24 kHz input rate.
const CUTOFF: f64 = 7_000.0 / CLIENT_SAMPLE_RATE as f64;

/// Weights for an output on an input sample (`[0]`) and halfway between two (`[1]`), for input
/// offsets `1 - TAPS ..= TAPS`; each sums to 1.
static KERNELS: std::sync::LazyLock<[[f32; 2 * TAPS]; 2]> = std::sync::LazyLock::new(|| {
    let mut kernels = [[0.0; 2 * TAPS]; 2];
    for (phase, kernel) in kernels.iter_mut().enumerate() {
        let shift = phase as f64 / 2.0;
        for (i, weight) in kernel.iter_mut().enumerate() {
            let x = i as f64 + 1.0 - TAPS as f64 - shift;
            let sinc = if x == 0.0 {
                1.0
            } else {
                (std::f64::consts::TAU * CUTOFF * x).sin()
                    / (std::f64::consts::PI * x)
                    / (2.0 * CUTOFF)
            };
            // Blackman window over -TAPS..TAPS.
            let w = std::f64::consts::PI * x / TAPS as f64;
            let window = 0.42 + 0.5 * w.cos() + 0.08 * (2.0 * w).cos();
            *weight = (sinc * window) as f32;
        }
        let sum: f32 = kernel.iter().sum();
        kernel.iter_mut().for_each(|w| *w /= sum);
    }
    kernels
});

impl Resampler {
    pub(crate) fn new() -> Self {
        Self {
            input: vec![0.0; TAPS],
            position: 2 * TAPS,
        }
    }

    pub(crate) fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        self.input.extend_from_slice(samples);
        loop {
            let centre = self.position / 2;
            if centre + TAPS >= self.input.len() {
                break;
            }
            let kernel = &KERNELS[self.position % 2];
            let window = &self.input[centre + 1 - TAPS..=centre + TAPS];
            out.push(window.iter().zip(kernel).map(|(s, w)| s * w).sum());
            self.position += 3;
        }
        // Keep only what the next output still needs.
        let used = (self.position / 2 + 1).saturating_sub(TAPS);
        self.input.drain(..used);
        self.position -= 2 * used;
    }
}

/// Standard base64 with padding, or `None` if `text` is not exactly that.
fn base64_decode(text: &str) -> Option<Vec<u8>> {
    fn value(c: u8) -> Option<u32> {
        Some(u32::from(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        }))
    }
    let (quads, rest) = text.as_bytes().as_chunks::<4>();
    if !rest.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(quads.len() * 3);
    let last = quads.len().saturating_sub(1);
    for (i, quad) in quads.iter().enumerate() {
        let padding = quad.iter().rev().take_while(|&&c| c == b'=').count();
        if padding > 2 || (padding > 0 && i != last) {
            return None;
        }
        let mut n = 0;
        for &c in &quad[..4 - padding] {
            n = n << 6 | value(c)?;
        }
        n <<= 6 * padding;
        let bytes = n.to_be_bytes();
        out.extend_from_slice(&bytes[1..4 - padding]);
    }
    Some(out)
}

/// Sessions driven over real sockets, with a stand-in detector (loud is speech) and a stand-in
/// recognizer (its transcript counts the samples it was given), so no model is needed.
#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    use tokio_tungstenite::tungstenite::Message as WsMessage;
    use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;

    use super::*;
    use crate::stt::Transcript;

    /// Speech is any frame louder than near silence.
    struct Loudness;

    impl Detector for Loudness {
        fn speech_probability(&mut self, frame: &[f32; FRAME]) -> anyhow::Result<f32> {
            let power = frame.iter().map(|s| s * s).sum::<f32>() / FRAME as f32;
            Ok(if power.sqrt() > 0.01 { 0.97 } else { 0.02 })
        }
    }

    /// Transcribes to "<samples> samples in <language>". While `held` is set it waits, until
    /// cancelled or for at most 20 s.
    #[derive(Default)]
    struct Counter {
        /// Sessions that got as far as loading their detector.
        opened: AtomicUsize,
        held: AtomicBool,
        cancelled: AtomicUsize,
        calls: Mutex<Vec<usize>>,
    }

    impl SpeechToText for Counter {
        fn transcribe(
            &self,
            samples: &[f32],
            language: Option<&str>,
            cancel: &AtomicBool,
        ) -> anyhow::Result<Transcript> {
            self.calls.lock().unwrap().push(samples.len());
            let deadline = std::time::Instant::now() + Duration::from_secs(20);
            while self.held.load(Ordering::Relaxed) {
                if cancel.load(Ordering::Relaxed) {
                    self.cancelled.fetch_add(1, Ordering::Relaxed);
                    anyhow::bail!("cancelled");
                }
                anyhow::ensure!(std::time::Instant::now() < deadline, "held too long");
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(Transcript {
                text: format!(
                    "{} samples in {}",
                    samples.len(),
                    language.unwrap_or("auto")
                ),
                language: None,
                segments: Vec::new(),
            })
        }
    }

    /// Fails with an error that names a path, as a real one might.
    struct Broken;

    impl SpeechToText for Broken {
        fn transcribe(
            &self,
            _: &[f32],
            _: Option<&str>,
            _: &AtomicBool,
        ) -> anyhow::Result<Transcript> {
            anyhow::bail!("could not open /Users/secret/model.bin")
        }
    }

    struct Standin {
        registry: Registry,
        counter: Arc<Counter>,
    }

    impl Engines for Standin {
        fn registry(&self) -> &Registry {
            &self.registry
        }

        async fn recognizer(&self, id: &str) -> Result<(Arc<dyn SpeechToText>, Hold), UseError> {
            let model: Arc<dyn SpeechToText> = if id == "broken" {
                Arc::new(Broken)
            } else {
                self.counter.clone()
            };
            Ok((model, Box::new(())))
        }

        async fn detector(&self) -> anyhow::Result<Box<dyn Detector>> {
            self.counter.opened.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(Loudness))
        }
    }

    /// Manifests for the stand-ins, with a backend on every platform.
    fn registry() -> Registry {
        let backends = |runtime: &str| {
            ["macos-arm64", "linux-cuda", "linux-arm64", "linux-x86_64"]
                .iter()
                .map(|platform| match runtime {
                    "worker" => format!(
                        "[[backends]]\nplatform = \"{platform}\"\nruntime = \"worker\"\ncommand = [\"true\"]\n"
                    ),
                    _ => format!(
                        "[[backends]]\nplatform = \"{platform}\"\nruntime = \"whisper.cpp\"\nfile = \"x.bin\"\n"
                    ),
                })
                .collect::<String>()
        };
        let manifest = |id: &str, head: &str, runtime: &str| {
            format!(
                "id = \"{id}\"\nrepository = \"test/{id}\"\n\
                 revision = \"0000000000000000000000000000000000000000\"\n{head}\n{}",
                backends(runtime)
            )
        };
        let open =
            "license = { code = \"MIT\", weights = \"MIT\", gated = false }\nclass = \"default\"";
        let manifests = [
            manifest(
                "fake",
                &format!(
                    "{open}\ntasks = [\"stt\"]\nlanguages = [\"en\", \"hi\"]\ncapabilities = {{ language_detection = \"native\" }}"
                ),
                "whisper.cpp",
            ),
            manifest(
                "short",
                &format!(
                    "{open}\ntasks = [\"stt\"]\nlanguages = [\"en\"]\nmax_audio_seconds = 0.5\ncapabilities = {{ language_detection = \"native\" }}"
                ),
                "whisper.cpp",
            ),
            manifest(
                "nolang",
                &format!("{open}\ntasks = [\"stt\"]\nlanguages = [\"hi\"]"),
                "whisper.cpp",
            ),
            manifest(
                "broken",
                &format!(
                    "{open}\ntasks = [\"stt\"]\nlanguages = [\"en\"]\ncapabilities = {{ language_detection = \"native\" }}"
                ),
                "whisper.cpp",
            ),
            manifest(
                "gated",
                "license = { code = \"MIT\", weights = \"MIT\", gated = true }\nclass = \"experimental\"\ntasks = [\"stt\"]\nlanguages = [\"hi\"]",
                "whisper.cpp",
            ),
            manifest(
                "speaker",
                &format!("{open}\ntasks = [\"tts\"]\nvoices = [\"Tone\"]"),
                "worker",
            ),
        ];
        static DIRS: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "voxbridge-realtime-{}-{}",
            std::process::id(),
            DIRS.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for (i, text) in manifests.iter().enumerate() {
            std::fs::write(dir.join(format!("{i}.toml")), text).unwrap();
        }
        let registry = Registry::load(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        registry
    }

    /// The one web page origin the test servers allow.
    const ALLOWED: &str = "http://localhost:5173";

    /// Limits that stay out of the way unless a test lowers one.
    fn roomy() -> Limits {
        Limits {
            messages_per_second: 1_000_000,
            idle: Duration::from_secs(30),
            lifetime: Duration::from_secs(120),
            client_stall: Duration::from_secs(5),
            ..Limits::default()
        }
    }

    /// The URL of `WS /v1/realtime` on a fresh server, and its stand-in recognizer.
    async fn serve(limits: Limits) -> (String, Arc<Counter>) {
        let counter = Arc::new(Counter::default());
        let engines = Arc::new(Standin {
            registry: registry(),
            counter: counter.clone(),
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        // Behind the gateway's checks, as the server runs it.
        let access = crate::gateway::Access {
            bound,
            origins: vec![ALLOWED.to_owned()],
        };
        let app = crate::gateway::guard(router(engines, limits), access);
        tokio::spawn(async move { axum::serve(listener, app).await });
        (format!("ws://{bound}/v1/realtime"), counter)
    }

    type Ws = tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >;

    async fn open(url: &str, query: &str) -> Ws {
        tokio_tungstenite::connect_async(format!("{url}?{query}"))
            .await
            .unwrap()
            .0
    }

    /// A transcription session, past its `session.created`.
    async fn session(url: &str) -> Ws {
        let mut ws = open(url, "intent=transcription").await;
        let created = next(&mut ws).await;
        assert_eq!(created["type"], "session.created", "{created}");
        ws
    }

    async fn send(ws: &mut Ws, event: Value) {
        ws.send(WsMessage::Text(event.to_string().into()))
            .await
            .unwrap();
    }

    /// The next event; fails after 5 s without one, or if the session closes.
    async fn next(ws: &mut Ws) -> Value {
        loop {
            let message = tokio::time::timeout(Duration::from_secs(5), ws.next())
                .await
                .expect("no event within 5 s");
            match message {
                Some(Ok(WsMessage::Text(text))) => return serde_json::from_str(&text).unwrap(),
                Some(Ok(WsMessage::Close(frame))) => panic!("closed: {frame:?}"),
                Some(Ok(_)) => continue,
                other => panic!("connection ended: {other:?}"),
            }
        }
    }

    /// The next event, which must be of type `kind`.
    async fn expect(ws: &mut Ws, kind: &str) -> Value {
        let event = next(ws).await;
        assert_eq!(event["type"], kind, "{event}");
        event
    }

    /// The close frame that ends the session, skipping events before it.
    async fn closed(ws: &mut Ws) -> Option<u16> {
        loop {
            match tokio::time::timeout(Duration::from_secs(5), ws.next())
                .await
                .expect("not closed within 5 s")
            {
                Some(Ok(WsMessage::Close(frame))) => return frame.map(|f| u16::from(f.code)),
                Some(Ok(_)) => continue,
                _ => return None,
            }
        }
    }

    async fn update(ws: &mut Ws, input: Value) -> Value {
        let session = json!({"type": "transcription", "audio": {"input": input}});
        send(ws, json!({"type": "session.update", "session": session})).await;
        next(ws).await
    }

    /// 24 kHz 16-bit PCM: `seconds` of a 440 Hz tone, which the stand-in detector hears as
    /// speech.
    fn tone(seconds: f64) -> Vec<u8> {
        (0..(seconds * 24_000.0) as usize)
            .flat_map(|i| {
                let t = i as f64 / 24_000.0;
                (((std::f64::consts::TAU * 440.0 * t).sin() * 0.3 * 32767.0) as i16).to_le_bytes()
            })
            .collect()
    }

    fn silence(seconds: f64) -> Vec<u8> {
        vec![0; (seconds * 24_000.0) as usize * 2]
    }

    /// Append `pcm` in chunks of `bytes`: 2400 is 50 ms, what LiveKit sends.
    async fn stream_in(ws: &mut Ws, pcm: &[u8], bytes: usize) {
        for chunk in pcm.chunks(bytes) {
            let audio = crate::gateway::base64(chunk);
            send(
                ws,
                json!({"type": "input_audio_buffer.append", "audio": audio}),
            )
            .await;
        }
    }

    async fn stream(ws: &mut Ws, pcm: &[u8]) {
        stream_in(ws, pcm, 2400).await;
    }

    /// The sample count in a stand-in transcript.
    fn counted(transcript: &Value) -> usize {
        transcript
            .as_str()
            .unwrap()
            .split(' ')
            .next()
            .unwrap()
            .parse()
            .unwrap()
    }

    fn near(value: &Value, expected: i64, within: i64) -> bool {
        (value.as_i64().unwrap() - expected).abs() <= within
    }

    #[tokio::test]
    async fn speech_is_found_committed_and_transcribed_in_order() {
        let (url, _) = serve(roomy()).await;
        let mut ws = session(&url).await;
        let updated = update(
            &mut ws,
            json!({"transcription": {"model": "fake", "language": "en"}}),
        )
        .await;
        assert_eq!(updated["type"], "session.updated", "{updated}");
        let input = &updated["session"]["audio"]["input"];
        assert_eq!(input["transcription"]["model"], "fake");
        assert_eq!(
            input["turn_detection"],
            json!({"type": "server_vad", "threshold": 0.5, "prefix_padding_ms": 300, "silence_duration_ms": 500})
        );
        assert_eq!(input["format"], json!({"type": "audio/pcm", "rate": 24000}));

        stream(&mut ws, &[silence(1.0), tone(1.0), silence(1.0)].concat()).await;
        let started = expect(&mut ws, "input_audio_buffer.speech_started").await;
        // Speech began at 1000 ms; the 300 ms prefix comes with it. Frames are 32 ms.
        assert!(near(&started["audio_start_ms"], 700, 64), "{started}");
        let stopped = expect(&mut ws, "input_audio_buffer.speech_stopped").await;
        // It ended at 2000 ms, and 500 ms of silence closed it.
        assert!(near(&stopped["audio_end_ms"], 2500, 64), "{stopped}");
        let committed = expect(&mut ws, "input_audio_buffer.committed").await;
        let delta = expect(&mut ws, "conversation.item.input_audio_transcription.delta").await;
        let completed = expect(
            &mut ws,
            "conversation.item.input_audio_transcription.completed",
        )
        .await;
        for event in [&stopped, &committed, &delta, &completed] {
            assert_eq!(event["item_id"], started["item_id"], "{event}");
        }
        assert_eq!(committed["previous_item_id"], Value::Null);
        assert_eq!(delta["delta"], completed["transcript"]);
        assert!(completed["transcript"].as_str().unwrap().ends_with("in en"));
        // Prefix, speech and the silence that ended it: 1.8 s.
        let n = counted(&completed["transcript"]);
        assert!((28_000..=30_000).contains(&n), "{n}");
        assert_eq!(completed["usage"]["type"], "duration");
        assert!(
            (completed["usage"]["seconds"].as_f64().unwrap() - n as f64 / 16_000.0).abs() < 1e-9
        );
        assert!(
            completed["event_id"]
                .as_str()
                .unwrap()
                .starts_with("event_")
        );

        // A second utterance follows the first.
        stream(&mut ws, &[tone(0.5), silence(1.0)].concat()).await;
        let second = expect(&mut ws, "input_audio_buffer.speech_started").await;
        assert_ne!(second["item_id"], started["item_id"]);
        expect(&mut ws, "input_audio_buffer.speech_stopped").await;
        let committed = expect(&mut ws, "input_audio_buffer.committed").await;
        assert_eq!(committed["previous_item_id"], started["item_id"]);
        expect(&mut ws, "conversation.item.input_audio_transcription.delta").await;
        expect(
            &mut ws,
            "conversation.item.input_audio_transcription.completed",
        )
        .await;
    }

    #[tokio::test]
    async fn turn_detection_settings_are_honoured_within_bounds() {
        let (url, _) = serve(roomy()).await;
        let mut ws = session(&url).await;
        let settings = json!({"type": "server_vad", "threshold": 7, "prefix_padding_ms": 0, "silence_duration_ms": 200});
        let updated = update(
            &mut ws,
            json!({"transcription": {"model": "fake"}, "turn_detection": settings}),
        )
        .await;
        let effective = &updated["session"]["audio"]["input"]["turn_detection"];
        assert_eq!(effective["threshold"], 0.95);
        assert_eq!(effective["prefix_padding_ms"], 0);
        assert_eq!(effective["silence_duration_ms"], 200);
        stream(&mut ws, &[silence(1.0), tone(1.0), silence(1.0)].concat()).await;
        let started = expect(&mut ws, "input_audio_buffer.speech_started").await;
        assert!(near(&started["audio_start_ms"], 1000, 40), "{started}");
        let stopped = expect(&mut ws, "input_audio_buffer.speech_stopped").await;
        assert!(near(&stopped["audio_end_ms"], 2200, 64), "{stopped}");
    }

    #[tokio::test]
    async fn the_client_commits_when_turn_detection_is_off() {
        let (url, _) = serve(roomy()).await;
        let mut ws = session(&url).await;
        let updated = update(
            &mut ws,
            json!({"transcription": {"model": "fake"}, "turn_detection": null}),
        )
        .await;
        assert_eq!(
            updated["session"]["audio"]["input"]["turn_detection"],
            Value::Null
        );
        // Split mid-sample: the odd byte waits for the next append.
        stream_in(&mut ws, &[tone(0.5), silence(0.5)].concat(), 2401).await;
        send(
            &mut ws,
            json!({"type": "input_audio_buffer.commit", "event_id": "c1"}),
        )
        .await;
        // No speech events: the client decides.
        let committed = expect(&mut ws, "input_audio_buffer.committed").await;
        expect(&mut ws, "conversation.item.input_audio_transcription.delta").await;
        let completed = expect(
            &mut ws,
            "conversation.item.input_audio_transcription.completed",
        )
        .await;
        assert_eq!(completed["item_id"], committed["item_id"]);
        // A second of audio, all of it: the samples short of a frame too.
        let n = counted(&completed["transcript"]);
        assert!((15_950..=16_000).contains(&n), "{n}");

        send(
            &mut ws,
            json!({"type": "input_audio_buffer.commit", "event_id": "c2"}),
        )
        .await;
        let empty = expect(&mut ws, "error").await;
        assert_eq!(empty["error"]["code"], "input_audio_buffer_commit_empty");
        assert_eq!(empty["error"]["event_id"], "c2");

        stream(&mut ws, &tone(0.5)).await;
        send(&mut ws, json!({"type": "input_audio_buffer.clear"})).await;
        expect(&mut ws, "input_audio_buffer.cleared").await;
        send(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
        let empty = expect(&mut ws, "error").await;
        assert_eq!(empty["error"]["code"], "input_audio_buffer_commit_empty");
    }

    /// What LiveKit sends as a stream ends: a commit with an id, which it expects to fail as
    /// empty when the server already committed the speech, then a clear.
    #[tokio::test]
    async fn a_commit_with_no_speech_in_progress_is_empty() {
        let (url, _) = serve(roomy()).await;
        let mut ws = session(&url).await;
        update(&mut ws, json!({"transcription": {"model": "fake"}})).await;
        stream(&mut ws, &silence(1.0)).await;
        send(
            &mut ws,
            json!({"type": "input_audio_buffer.commit", "event_id": "final"}),
        )
        .await;
        send(&mut ws, json!({"type": "input_audio_buffer.clear"})).await;
        let empty = expect(&mut ws, "error").await;
        assert_eq!(empty["error"]["code"], "input_audio_buffer_commit_empty");
        assert_eq!(empty["error"]["event_id"], "final");
        expect(&mut ws, "input_audio_buffer.cleared").await;

        // Speech in progress is committed at once.
        stream(&mut ws, &tone(0.5)).await;
        expect(&mut ws, "input_audio_buffer.speech_started").await;
        send(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
        expect(&mut ws, "input_audio_buffer.speech_stopped").await;
        expect(&mut ws, "input_audio_buffer.committed").await;
    }

    /// Each completed item's sample count, for everything sent so far: a clear marks the end
    /// of the audio, and every item committed before it must complete.
    async fn completed_lengths(ws: &mut Ws) -> Vec<usize> {
        send(ws, json!({"type": "input_audio_buffer.clear"})).await;
        let (mut cleared, mut committed, mut lengths) = (false, 0, Vec::new());
        while !cleared || lengths.len() < committed {
            let event = next(ws).await;
            match event["type"].as_str().unwrap() {
                "input_audio_buffer.cleared" => cleared = true,
                "input_audio_buffer.committed" => committed += 1,
                "conversation.item.input_audio_transcription.completed" => {
                    lengths.push(counted(&event["transcript"]));
                }
                _ => {}
            }
        }
        lengths
    }

    #[tokio::test]
    async fn long_speech_is_committed_at_the_utterance_limit() {
        let limits = Limits {
            max_utterance: Duration::from_secs(1),
            ..roomy()
        };
        let (url, _) = serve(limits).await;
        let mut ws = session(&url).await;
        update_to(&mut ws, json!({"transcription": {"model": "fake"}})).await;
        stream(&mut ws, &[tone(2.5), silence(1.0)].concat()).await;
        let lengths = completed_lengths(&mut ws).await;
        // Whole 32 ms frames: 31 of them fit in a second.
        assert_eq!(lengths[..3], [15_872; 3], "{lengths:?}");
        assert!(lengths.len() == 4 && lengths[3] <= 16_000, "{lengths:?}");

        // A model with a lower limit of its own: 0.5 s.
        update_to(&mut ws, json!({"transcription": {"model": "short"}})).await;
        stream(&mut ws, &[tone(1.2), silence(1.0)].concat()).await;
        let lengths = completed_lengths(&mut ws).await;
        assert!(lengths.len() >= 3, "{lengths:?}");
        assert!(lengths.iter().all(|&n| n <= 8_000), "{lengths:?}");

        // With turn detection off too; silence alone is dropped at the limit, not committed.
        update_to(
            &mut ws,
            json!({"transcription": {"model": "fake"}, "turn_detection": null}),
        )
        .await;
        stream(&mut ws, &[silence(2.5), tone(1.2)].concat()).await;
        send(&mut ws, json!({"type": "input_audio_buffer.commit"})).await;
        let lengths = completed_lengths(&mut ws).await;
        // 2.5 s of silence went at the limit twice; the third time the audio held speech.
        assert_eq!(lengths.len(), 2, "{lengths:?}");
        assert_eq!(lengths[0], 15_872, "{lengths:?}");
        // The rest, short of the limit: 3.7 s less three times 31 frames. (The resampler's
        // 21 samples of lookahead held back here were held back from the last phase too.)
        assert_eq!(lengths[1], 59_200 - 3 * 15_872, "{lengths:?}");
    }

    /// The recognizer is held, so nothing finishes: the session may hold `max_buffered` of
    /// committed audio, plus the utterance waiting for room, and must then stop reading.
    #[tokio::test]
    async fn a_client_faster_than_transcription_is_read_no_further() {
        let limits = Limits {
            max_utterance: Duration::from_millis(500),
            max_buffered: Duration::from_secs(2),
            ..roomy()
        };
        let (url, counter) = serve(limits).await;
        counter.held.store(true, Ordering::Relaxed);
        let mut ws = session(&url).await;
        update(&mut ws, json!({"transcription": {"model": "fake"}})).await;
        let (mut sender, mut receiver) = ws.split();
        let utterances = 20;
        let feeder = tokio::spawn(async move {
            let pcm = [tone(0.5), silence(0.6)].concat().repeat(utterances);
            for chunk in pcm.chunks(2400) {
                let audio = crate::gateway::base64(chunk);
                let event = json!({"type": "input_audio_buffer.append", "audio": audio});
                if sender
                    .send(WsMessage::Text(event.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
            sender
        });
        let mut committed = 0;
        let deadline = Instant::now() + Duration::from_secs(2);
        while let Ok(Some(Ok(message))) = tokio::time::timeout_at(deadline, receiver.next()).await {
            if let WsMessage::Text(text) = message
                && text.contains("\"input_audio_buffer.committed\"")
            {
                committed += 1;
            }
        }
        // 2 s of 0.5 s utterances, and one more waiting for room.
        assert!(
            (1..=5).contains(&committed),
            "{committed} committed while nothing finished"
        );

        // Once transcription goes again, everything is read and transcribed.
        counter.held.store(false, Ordering::Relaxed);
        let mut completed = 0;
        while completed < utterances {
            let Ok(Some(Ok(WsMessage::Text(text)))) =
                tokio::time::timeout(Duration::from_secs(10), receiver.next()).await
            else {
                panic!("stalled after {completed} completed");
            };
            completed += usize::from(
                text.contains("\"conversation.item.input_audio_transcription.completed\""),
            );
        }
        drop(feeder.await.unwrap());
    }

    #[tokio::test]
    async fn a_message_over_the_size_limit_ends_the_session() {
        let limits = Limits {
            max_message_bytes: 64 * 1024,
            ..roomy()
        };
        let (url, _) = serve(limits).await;
        let mut ws = session(&url).await;
        // Fine within the limit; 2 s of audio is about 128 KB of base64.
        stream_in(&mut ws, &silence(0.5), 24_000).await;
        stream_in(&mut ws, &silence(2.0), 96_000).await;
        let error = expect(&mut ws, "error").await;
        assert_eq!(error["error"]["code"], "message_unreadable");
        assert_eq!(closed(&mut ws).await, Some(1009));
    }

    #[tokio::test]
    async fn messages_past_the_rate_are_read_more_slowly() {
        let limits = Limits {
            messages_per_second: 50,
            ..roomy()
        };
        let (url, _) = serve(limits).await;
        let mut ws = session(&url).await;
        let started = Instant::now();
        for _ in 0..150 {
            send(
                &mut ws,
                json!({"type": "input_audio_buffer.append", "audio": ""}),
            )
            .await;
        }
        send(&mut ws, json!({"type": "input_audio_buffer.clear"})).await;
        expect(&mut ws, "input_audio_buffer.cleared").await;
        // 151 messages at 50 a second, the first 50 at once.
        let elapsed = started.elapsed();
        assert!(elapsed >= Duration::from_millis(1800), "{elapsed:?}");
    }

    #[tokio::test]
    async fn an_idle_session_is_closed() {
        let limits = Limits {
            idle: Duration::from_millis(500),
            ..roomy()
        };
        let (url, _) = serve(limits).await;
        let mut ws = session(&url).await;
        let error = expect(&mut ws, "error").await;
        assert_eq!(error["error"]["code"], "idle_timeout");
        assert_eq!(closed(&mut ws).await, Some(1000));
    }

    #[tokio::test]
    async fn a_session_ends_at_its_lifetime_however_busy() {
        let limits = Limits {
            lifetime: Duration::from_secs(1),
            ..roomy()
        };
        let (url, _) = serve(limits).await;
        let ws = session(&url).await;
        let started = Instant::now();
        let (mut sender, mut receiver) = ws.split();
        let keep_busy = tokio::spawn(async move {
            loop {
                let event = json!({"type": "input_audio_buffer.append", "audio": ""});
                if sender
                    .send(WsMessage::Text(event.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        });
        let message = tokio::time::timeout(Duration::from_secs(5), receiver.next())
            .await
            .unwrap();
        let Some(Ok(WsMessage::Text(text))) = message else {
            panic!("{message:?}");
        };
        let error: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(error["error"]["code"], "session_expired", "{error}");
        assert!(started.elapsed() < Duration::from_secs(2));
        keep_busy.abort();
    }

    #[tokio::test]
    async fn only_allowed_web_pages_open_sessions() {
        use tokio_tungstenite::tungstenite::client::IntoClientRequest;

        let (url, counter) = serve(roomy()).await;
        let from = |origin: &str| {
            let mut request = format!("{url}?intent=transcription")
                .into_client_request()
                .unwrap();
            request
                .headers_mut()
                .insert(header::ORIGIN, origin.parse().unwrap());
            request
        };
        let refused = tokio_tungstenite::connect_async(from("http://evil.test")).await;
        let Err(tokio_tungstenite::tungstenite::Error::Http(response)) = refused else {
            panic!("a page from another origin opened a session");
        };
        assert_eq!(response.status(), 403);
        let body: Value = serde_json::from_slice(response.body().as_deref().unwrap()).unwrap();
        assert_eq!(body["error"]["code"], "origin_not_allowed", "{body}");
        assert_eq!(counter.opened.load(Ordering::Relaxed), 0);

        let (mut ws, _) = tokio_tungstenite::connect_async(from(ALLOWED))
            .await
            .unwrap();
        assert_eq!(next(&mut ws).await["type"], "session.created");
        assert_eq!(counter.opened.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn a_client_that_never_reads_loses_its_session() {
        let limits = Limits {
            sessions: 1,
            client_stall: Duration::from_secs(1),
            ..roomy()
        };
        let (url, _) = serve(limits).await;
        // A small receive buffer, so the server's events back up soon.
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(4096).unwrap();
        let address = url.trim_start_matches("ws://").split('/').next().unwrap();
        let stream = tokio_tungstenite::MaybeTlsStream::Plain(
            socket.connect(address.parse().unwrap()).await.unwrap(),
        );
        let (mut ws, _) =
            tokio_tungstenite::client_async(format!("{url}?intent=transcription"), stream)
                .await
                .unwrap();
        assert_eq!(next(&mut ws).await["type"], "session.created");
        // Streams audio and clears it, so the server always has events to send, and never reads
        // one: the events back up until the server can write no more.
        let (mut sink, unread) = ws.split();
        let flood = tokio::spawn(async move {
            let audio = crate::gateway::base64(&[0u8; 480]);
            loop {
                let append = json!({"type": "input_audio_buffer.append", "audio": audio});
                let clear = json!({"type": "input_audio_buffer.clear"});
                for event in [append, clear] {
                    if sink
                        .send(WsMessage::Text(event.to_string().into()))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
            }
        });

        // Its slot comes back once the server gives up on it.
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        loop {
            match tokio_tungstenite::connect_async(format!("{url}?intent=transcription")).await {
                Ok(_) => break,
                Err(_) if std::time::Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                Err(e) => panic!("the stalled session kept its slot: {e}"),
            }
        }
        flood.abort();
        drop(unread);
    }

    #[tokio::test]
    async fn sessions_past_the_limit_are_refused_with_503() {
        let limits = Limits {
            sessions: 1,
            ..roomy()
        };
        let (url, _) = serve(limits).await;
        let mut first = session(&url).await;
        let refused = tokio_tungstenite::connect_async(format!("{url}?intent=transcription")).await;
        let Err(tokio_tungstenite::tungstenite::Error::Http(response)) = refused else {
            panic!("a second session was let in");
        };
        assert_eq!(response.status(), 503);
        assert_eq!(response.headers()["retry-after"], "10");

        first.close(None).await.unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        loop {
            match tokio_tungstenite::connect_async(format!("{url}?intent=transcription")).await {
                Ok(_) => break,
                Err(_) if std::time::Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                Err(e) => panic!("the slot was not given back: {e}"),
            }
        }
    }

    #[tokio::test]
    async fn a_client_that_disconnects_cancels_its_transcription() {
        let (url, counter) = serve(roomy()).await;
        counter.held.store(true, Ordering::Relaxed);
        let mut ws = session(&url).await;
        update(&mut ws, json!({"transcription": {"model": "fake"}})).await;
        stream(&mut ws, &[tone(0.5), silence(1.0)].concat()).await;
        expect(&mut ws, "input_audio_buffer.speech_started").await;
        expect(&mut ws, "input_audio_buffer.speech_stopped").await;
        expect(&mut ws, "input_audio_buffer.committed").await;
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while counter.calls.lock().unwrap().is_empty() {
            assert!(
                std::time::Instant::now() < deadline,
                "transcription never started"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        drop(ws);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while counter.cancelled.load(Ordering::Relaxed) == 0 {
            assert!(
                std::time::Instant::now() < deadline,
                "the transcription went on after its client left"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn bad_events_get_error_events_and_the_session_goes_on() {
        let (url, _) = serve(roomy()).await;
        let mut ws = session(&url).await;
        let session_with =
            |input: Value| json!({"type": "transcription", "audio": {"input": input}});
        let update = |session: Value| json!({"type": "session.update", "event_id": "e1", "session": session});
        let transcription = |t: Value| update(session_with(json!({"transcription": t})));
        for (event, code, param) in [
            (
                transcription(json!({"model": "nope"})),
                "model_not_found",
                "session.audio.input.transcription.model",
            ),
            (
                transcription(json!({"model": "speaker"})),
                "invalid_value",
                "session.audio.input.transcription.model",
            ),
            (
                transcription(json!({"model": "gated", "language": "hi"})),
                "invalid_value",
                "session.audio.input.transcription.model",
            ),
            (
                transcription(json!({"model": "nolang"})),
                "invalid_value",
                "session.audio.input.transcription.language",
            ),
            (
                transcription(json!({"model": "fake", "language": "xx"})),
                "invalid_value",
                "session.audio.input.transcription.language",
            ),
            (
                transcription(json!({"model": "fake", "languages": ["en", "hi"]})),
                "unsupported_value",
                "session.audio.input.transcription.languages",
            ),
            (
                update(json!({"type": "realtime"})),
                "unsupported_value",
                "session.type",
            ),
            (
                update(json!({"type": "transcription", "instructions": "hi"})),
                "unknown_parameter",
                "session.instructions",
            ),
            (
                update(session_with(json!({"format": {"type": "audio/pcmu"}}))),
                "unsupported_value",
                "session.audio.input.format",
            ),
            (
                update(session_with(
                    json!({"format": {"type": "audio/pcm", "rate": 16000}}),
                )),
                "unsupported_value",
                "session.audio.input.format",
            ),
            (
                update(session_with(
                    json!({"noise_reduction": {"type": "near_field"}}),
                )),
                "unsupported_value",
                "session.audio.input.noise_reduction",
            ),
            (
                update(session_with(
                    json!({"turn_detection": {"type": "semantic_vad"}}),
                )),
                "unsupported_value",
                "session.audio.input.turn_detection.type",
            ),
            (
                update(session_with(
                    json!({"turn_detection": {"threshold": "high"}}),
                )),
                "invalid_value",
                "session.audio.input.turn_detection.threshold",
            ),
            (
                json!({"type": "input_audio_buffer.append", "event_id": "e1", "audio": "not base64!"}),
                "invalid_value",
                "audio",
            ),
            (
                json!({"type": "input_audio_buffer.append", "event_id": "e1", "audio": "QUJD="}),
                "invalid_value",
                "audio",
            ),
            (
                json!({"type": "response.create", "event_id": "e1"}),
                "unsupported_value",
                "type",
            ),
            (
                json!({"type": "transcription_session.update", "event_id": "e1"}),
                "invalid_value",
                "type",
            ),
            (json!({"event_id": "e1"}), "invalid_value", "type"),
        ] {
            send(&mut ws, event.clone()).await;
            let error = expect(&mut ws, "error").await;
            assert_eq!(error["error"]["code"], code, "{event}: {error}");
            assert_eq!(error["error"]["param"], param, "{event}: {error}");
            assert_eq!(error["error"]["event_id"], "e1", "{event}: {error}");
            assert_eq!(error["error"]["type"], "invalid_request_error");
        }
        ws.send(WsMessage::Text("{not json".into())).await.unwrap();
        assert_eq!(
            expect(&mut ws, "error").await["error"]["code"],
            "invalid_json"
        );
        ws.send(WsMessage::Binary(vec![1, 2].into())).await.unwrap();
        assert_eq!(
            expect(&mut ws, "error").await["error"]["code"],
            "invalid_message"
        );

        // Nothing was applied, and the session still works.
        let updated = update_to(
            &mut ws,
            json!({"transcription": {"model": "nolang", "language": "hi"}}),
        )
        .await;
        assert_eq!(
            updated["session"]["audio"]["input"]["transcription"]["language"],
            "hi"
        );
    }

    async fn update_to(ws: &mut Ws, input: Value) -> Value {
        let updated = update(ws, input).await;
        assert_eq!(updated["type"], "session.updated", "{updated}");
        updated
    }

    #[tokio::test]
    async fn a_bad_opening_request_is_refused_with_an_error_event() {
        let (url, _) = serve(roomy()).await;
        for (query, code) in [
            ("intent=transcription&model=nope", "model_not_found"),
            ("intent=transcription&model=speaker", "invalid_value"),
            ("model=fake", "unsupported_session"),
            ("intent=transcription&call_id=x", "unsupported_session"),
        ] {
            let mut ws = open(&url, query).await;
            let error = expect(&mut ws, "error").await;
            assert_eq!(error["error"]["code"], code, "{query}");
            assert_eq!(
                closed(&mut ws).await,
                Some(u16::from(CloseCode::Policy)),
                "{query}"
            );
        }
        // The model in the query, as LiveKit sends it.
        let mut ws = open(&url, "intent=transcription&model=fake").await;
        let created = expect(&mut ws, "session.created").await;
        assert_eq!(
            created["session"]["audio"]["input"]["transcription"]["model"],
            "fake"
        );
    }

    #[tokio::test]
    async fn utterances_that_cannot_be_transcribed_fail_with_a_fixed_message() {
        let (url, _) = serve(roomy()).await;
        // A model that cannot detect the language, named in the query without one.
        let mut ws = open(&url, "intent=transcription&model=nolang").await;
        expect(&mut ws, "session.created").await;
        stream(&mut ws, &[tone(0.5), silence(1.0)].concat()).await;
        expect(&mut ws, "input_audio_buffer.speech_started").await;
        expect(&mut ws, "input_audio_buffer.speech_stopped").await;
        expect(&mut ws, "input_audio_buffer.committed").await;
        let failed = expect(
            &mut ws,
            "conversation.item.input_audio_transcription.failed",
        )
        .await;
        assert!(
            failed["error"]["message"]
                .as_str()
                .unwrap()
                .contains("language"),
            "{failed}"
        );

        // No model at all.
        let mut ws = session(&url).await;
        stream(&mut ws, &[tone(0.5), silence(1.0)].concat()).await;
        let failed = loop {
            let event = next(&mut ws).await;
            if event["type"] == "conversation.item.input_audio_transcription.failed" {
                break event;
            }
        };
        assert!(
            failed["error"]["message"]
                .as_str()
                .unwrap()
                .contains("no transcription model")
        );

        // The model fails: the client gets a generic message, never the error's text.
        update_to(&mut ws, json!({"transcription": {"model": "broken"}})).await;
        stream(&mut ws, &[tone(0.5), silence(1.0)].concat()).await;
        let failed = loop {
            let event = next(&mut ws).await;
            if event["type"] == "conversation.item.input_audio_transcription.failed" {
                break event;
            }
        };
        assert_eq!(failed["error"]["message"], INTERNAL);
        assert!(!failed.to_string().contains("secret"));
    }

    #[test]
    fn resampling_keeps_speech_and_removes_what_would_fold_back() {
        let at_24k = |hz: f64| -> Vec<f32> {
            (0..24_000)
                .map(|i| (std::f64::consts::TAU * hz * i as f64 / 24_000.0).sin() as f32 * 0.5)
                .collect()
        };
        // Fed in uneven pieces, as appends arrive.
        let resample = |input: &[f32]| {
            let mut resampler = Resampler::new();
            let mut out = Vec::new();
            for piece in input.chunks(997) {
                resampler.push(piece, &mut out);
            }
            out
        };
        let out = resample(&at_24k(1000.0));
        // All but the 1.3 ms of lookahead, without delay.
        assert_eq!(out.len(), 16_000 - 21);
        let worst = out
            .iter()
            .enumerate()
            .skip(TAPS)
            .map(|(n, &s)| {
                (s - (std::f64::consts::TAU * 1000.0 * n as f64 / 16_000.0).sin() as f32 * 0.5)
                    .abs()
            })
            .fold(0.0, f32::max);
        assert!(worst < 0.005, "{worst}");
        // 11 kHz is above 8 kHz: it would alias to 5 kHz. Attenuated by more than 40 dB.
        let out = resample(&at_24k(11_000.0));
        let peak = out[TAPS..].iter().fold(0.0_f32, |m, s| m.max(s.abs()));
        assert!(peak < 0.005, "{peak}");
    }

    #[test]
    fn base64_decoding_takes_only_padded_standard_base64() {
        for (encoded, plain) in [
            ("", ""),
            ("Zg==", "f"),
            ("Zm8=", "fo"),
            ("Zm9v", "foo"),
            ("Zm9vYg==", "foob"),
            ("Zm9vYmFy", "foobar"),
        ] {
            assert_eq!(base64_decode(encoded).unwrap(), plain.as_bytes());
        }
        assert_eq!(base64_decode("//79").unwrap(), [0xff, 0xfe, 0xfd]);
        for bad in ["Zg", "Zg=", "Z===", "Zg==Zg==", "Zm9v!A==", "Zm9-", "Zm 9"] {
            assert!(base64_decode(bad).is_none(), "{bad}");
        }
    }
}
