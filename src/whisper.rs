//! Whisper speech-to-text on whisper.cpp.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperError,
};

use crate::stt::{Segment, SpeechToText, Transcript};

pub struct Whisper {
    context: WhisperContext,
}

impl Whisper {
    /// Load a GGML model file, for example `ggml-large-v3-turbo.bin`.
    pub fn new(model: &str) -> Result<Self, WhisperError> {
        let context = WhisperContext::new_with_params(model, WhisperContextParameters::default())?;
        Ok(Self { context })
    }
}

impl SpeechToText for Whisper {
    fn transcribe(
        &self,
        samples: &[f32],
        language: Option<&str>,
        cancel: &AtomicBool,
    ) -> anyhow::Result<Transcript> {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        // whisper.cpp polls this between encoder and decoder steps and inside graph compute.
        // SAFETY: the callback only reads the `AtomicBool` behind the pointer, and `cancel`
        // outlives `state.full`, the only call that can invoke it.
        unsafe {
            params.set_abort_callback(Some(cancelled));
            params.set_abort_callback_user_data(std::ptr::from_ref(cancel) as *mut c_void);
        }
        params.set_language(Some(language.unwrap_or("auto")));
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        // One state per call, so concurrent requests share the loaded weights.
        let mut state = self.context.create_state()?;
        state.full(params, samples)?;

        let mut text = String::new();
        let mut segments = Vec::new();
        for segment in state.as_iter() {
            let piece = segment.to_str_lossy()?;
            text.push_str(&piece);
            // whisper.cpp reports times in centiseconds.
            segments.push(Segment {
                start: segment.start_timestamp() as f64 / 100.0,
                end: segment.end_timestamp() as f64 / 100.0,
                text: piece.trim().to_owned(),
            });
        }
        Ok(Transcript {
            text: text.trim().to_owned(),
            language: whisper_rs::get_lang_str(state.full_lang_id_from_state()).map(str::to_owned),
            segments,
        })
    }
}

unsafe extern "C" fn cancelled(cancel: *mut c_void) -> bool {
    // SAFETY: `transcribe` passes a pointer to an `AtomicBool` that outlives the call.
    unsafe { (*(cancel as *const AtomicBool)).load(Ordering::Relaxed) }
}
