//! Whisper speech-to-text on whisper.cpp.

use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperError,
};

pub struct Whisper {
    context: WhisperContext,
}

impl Whisper {
    /// Load a GGML model file, for example `ggml-large-v3-turbo.bin`.
    pub fn new(model: &str) -> Result<Self, WhisperError> {
        let context = WhisperContext::new_with_params(model, WhisperContextParameters::default())?;
        Ok(Self { context })
    }

    /// Transcribe 16 kHz mono audio. `language` is an ISO 639-1 code such as `"ta"`;
    /// `None` lets the model detect it.
    pub fn transcribe(
        &self,
        samples: &[f32],
        language: Option<&str>,
    ) -> Result<String, WhisperError> {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some(language.unwrap_or("auto")));
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        let mut state = self.context.create_state()?;
        state.full(params, samples)?;
        Ok(state
            .as_iter()
            .map(|segment| segment.to_string())
            .collect::<String>()
            .trim()
            .to_owned())
    }
}
