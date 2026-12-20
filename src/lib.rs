//! VoxBridge core: a voice runtime that runs open-weight speech models behind one API.

pub mod adapter;
pub mod audio;
pub mod gateway;
pub mod manager;
pub mod registry;
#[cfg(test)]
mod standin;
pub mod stt;
pub mod supervisor;
pub mod vad;
pub mod weights;
pub mod whisper;
pub mod worker;

/// Sample rate every speech-to-text and voice-activity model in the core takes as input.
pub const INPUT_SAMPLE_RATE: u32 = 16_000;

/// Sample rate of the speech the core serves: OpenAI's `pcm` format, which workers send too.
pub const SPEECH_SAMPLE_RATE: u32 = 24_000;
