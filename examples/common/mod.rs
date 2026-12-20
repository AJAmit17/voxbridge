//! Shared by the probe examples.

/// Read a WAV file that is already 16 kHz mono, as the core's models expect.
///
/// Convert other audio first: `ffmpeg -i in.wav -ar 16000 -ac 1 out.wav`
pub fn read_wav_16k_mono(path: &str) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let spec = reader.spec();
    assert_eq!(
        (spec.sample_rate, spec.channels),
        (voxbridge::INPUT_SAMPLE_RATE, 1),
        "{path} must be 16 kHz mono"
    );
    match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(Result::unwrap).collect(),
        hound::SampleFormat::Int => {
            let scale = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.unwrap() as f32 / scale)
                .collect()
        }
    }
}
