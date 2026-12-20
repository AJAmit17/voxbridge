//! VoxBridge core: a voice runtime that runs open-weight speech models behind one API.

pub mod adapter;
pub mod audio;
pub mod gateway;
pub mod indic_conformer;
pub mod manager;
pub mod realtime;
pub mod registry;
pub mod segment;
#[cfg(test)]
mod standin;
pub mod stt;
pub mod supervisor;
pub mod vad;
pub mod voices;
pub mod weights;
pub mod whisper;
pub mod worker;

/// Sample rate every speech-to-text and voice-activity model in the core takes as input.
pub const INPUT_SAMPLE_RATE: u32 = 16_000;

/// Sample rate of the speech the core serves: OpenAI's `pcm` format, which workers send too.
pub const SPEECH_SAMPLE_RATE: u32 = 24_000;

/// ONNX Runtime's process-wide environment. ONNX Runtime allows one per process, ever, so it is
/// built on first use and kept: ending a model drops its sessions, not this.
pub fn onnx_environment() -> ort::Result<ort::environment::Environment> {
    static SHARED: std::sync::Mutex<Option<ort::environment::Environment>> =
        std::sync::Mutex::new(None);
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(environment) = &*shared {
        return Ok(environment.clone());
    }
    let environment = ort::init().with_name("voxbridge").build()?;
    *shared = Some(environment.clone());
    Ok(environment)
}
