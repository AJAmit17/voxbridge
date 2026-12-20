//! VoxBridge core: a voice runtime that runs open-weight speech models behind one API.

pub mod vad;
pub mod whisper;

/// Sample rate every speech-to-text and voice-activity model in the core takes as input.
pub const INPUT_SAMPLE_RATE: u32 = 16_000;
