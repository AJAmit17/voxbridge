//! Silero voice activity detection on ONNX Runtime.

use std::path::Path;

use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

/// Samples per frame. At 16 kHz Silero accepts exactly this many: 32 ms of audio.
pub const FRAME: usize = 512;

/// Trailing samples of the previous frame, which the model expects in front of each new one.
const CONTEXT: usize = 64;

const STATE_SHAPE: [usize; 3] = [2, 1, 128];

/// Something that says how likely a frame of audio is to be speech. Live sessions run Silero;
/// their tests run a stand-in.
pub trait Detector: Send {
    /// Probability, 0 to 1, that this frame of 16 kHz mono audio, which follows the last one
    /// given, contains speech.
    fn speech_probability(&mut self, frame: &[f32; FRAME]) -> anyhow::Result<f32>;

    /// Forget the audio heard so far, as if the next frame began a new stream.
    fn reset(&mut self) {}
}

pub struct Silero {
    session: Session,
    state: Vec<f32>,
    context: [f32; CONTEXT],
}

impl Silero {
    /// `environment` is ONNX Runtime's process-wide handle; create one and share it.
    pub fn new(environment: &Environment, model: impl AsRef<Path>) -> ort::Result<Self> {
        Ok(Self {
            // One thread on the CPU: each live session runs its own detector on 32 ms frames, so
            // a pool of threads per session would only multiply threads. `ort`'s default device
            // policy would register CoreML on macOS builds with that feature.
            session: Session::builder(environment)?
                .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
                .map_err(ort::Error::<()>::from)?
                .with_intra_threads(1)
                .map_err(ort::Error::<()>::from)?
                .commit_from_file(model)?,
            state: vec![0.0; STATE_SHAPE.iter().product()],
            context: [0.0; CONTEXT],
        })
    }

    /// Forget the audio seen so far. Call between unrelated streams.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }

    /// Probability, 0 to 1, that this frame of 16 kHz mono audio contains speech.
    ///
    /// Frames must arrive in order: the model carries state from one to the next.
    pub fn speech_probability(&mut self, frame: &[f32; FRAME]) -> ort::Result<f32> {
        let mut input = Vec::with_capacity(CONTEXT + FRAME);
        input.extend_from_slice(&self.context);
        input.extend_from_slice(frame);
        self.context.copy_from_slice(&frame[FRAME - CONTEXT..]);

        let outputs = self.session.run(ort::inputs![
            "input" => Tensor::from_array(([1, CONTEXT + FRAME], input))?,
            "state" => Tensor::from_array((STATE_SHAPE, std::mem::take(&mut self.state)))?,
            "sr" => Tensor::from_array(([1], vec![i64::from(crate::INPUT_SAMPLE_RATE)]))?,
        ])?;

        self.state = outputs["stateN"].try_extract_tensor::<f32>()?.1.to_vec();
        Ok(outputs["output"].try_extract_tensor::<f32>()?.1[0])
    }
}

impl Detector for Silero {
    fn speech_probability(&mut self, frame: &[f32; FRAME]) -> anyhow::Result<f32> {
        Ok(Silero::speech_probability(self, frame)?)
    }

    fn reset(&mut self) {
        Silero::reset(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs the model: see examples/vad_probe.rs for where to get it"]
    fn silence_is_not_speech() {
        let environment = crate::onnx_environment().unwrap();
        let mut vad = Silero::new(&environment, "scratch/silero_vad.onnx").unwrap();
        for _ in 0..30 {
            assert!(vad.speech_probability(&[0.0; FRAME]).unwrap() < 0.1);
        }
    }
}
