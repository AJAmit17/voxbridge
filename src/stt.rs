//! The interface every speech-to-text adapter implements, native or remote.

use std::sync::atomic::AtomicBool;

pub struct Transcript {
    pub text: String,
    /// ISO 639-1 code: the requested language, or the one the model detected.
    pub language: Option<String>,
    /// Empty when the model does not time its output.
    pub segments: Vec<Segment>,
}

pub struct Segment {
    /// Seconds from the start of the audio.
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// `transcribe` blocks until the whole transcript is ready; async callers run it on
/// `tokio::task::spawn_blocking`.
pub trait SpeechToText: Send + Sync {
    /// Transcribe 16 kHz mono audio. `language` is an ISO 639-1 code; `None` lets the
    /// model detect it. Once `cancel` is set the adapter stops as soon as it can and
    /// returns an error.
    fn transcribe(
        &self,
        samples: &[f32],
        language: Option<&str>,
        cancel: &AtomicBool,
    ) -> anyhow::Result<Transcript>;
}
