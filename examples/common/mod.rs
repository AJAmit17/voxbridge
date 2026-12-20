//! Shared by the probe examples.

/// Read an audio file as 16 kHz mono samples, as the core's models expect. Anything other
/// than 16 kHz mono WAV is converted with ffmpeg.
pub fn read_audio(path: &str) -> Vec<f32> {
    let file = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    voxbridge::audio::decode(&file, &Default::default()).unwrap_or_else(|e| panic!("{path}: {e}"))
}
