//! VoxBridge core: a voice runtime that runs open-weight speech models behind one API.

pub mod audio;
pub mod gateway;
pub mod manager;
pub mod registry;
pub mod stt;
pub mod vad;
pub mod weights;
pub mod whisper;

/// Sample rate every speech-to-text and voice-activity model in the core takes as input.
pub const INPUT_SAMPLE_RATE: u32 = 16_000;
