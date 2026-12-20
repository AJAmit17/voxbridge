//! Print where Silero VAD hears speech in a 16 kHz mono WAV file, and how fast it ran.
//!
//! The model is 2 MB and is not kept in the repository:
//!
//!     curl -L -o scratch/silero_vad.onnx \
//!       https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx
//!     cargo run --release --example vad_probe -- scratch/silero_vad.onnx speech.wav

mod common;

use std::time::Instant;

use voxbridge::vad::{FRAME, Silero};

/// Silero's own default: a frame at or above this probability counts as speech.
const THRESHOLD: f32 = 0.5;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, wav] = args.as_slice() else {
        panic!("usage: vad_probe <silero_vad.onnx> <16k-mono.wav>");
    };
    let samples = common::read_wav_16k_mono(wav);
    let environment = ort::init().build().expect("start ONNX Runtime");
    let mut vad = Silero::new(&environment, model).expect("load model");

    let frame_s = FRAME as f32 / voxbridge::INPUT_SAMPLE_RATE as f32;
    let started = Instant::now();
    let mut speech_from: Option<f32> = None;
    let mut frames = 0;
    for (i, frame) in samples.as_chunks::<FRAME>().0.iter().enumerate() {
        let p = vad.speech_probability(frame).expect("run model");
        let t = i as f32 * frame_s;
        match (speech_from, p >= THRESHOLD) {
            (None, true) => speech_from = Some(t),
            (Some(from), false) => {
                println!("speech {from:.2}s - {t:.2}s");
                speech_from = None;
            }
            _ => {}
        }
        frames += 1;
    }
    if let Some(from) = speech_from {
        println!("speech {from:.2}s - end");
    }

    let per_frame_ms = started.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    println!(
        "{frames} frames of {:.0} ms, {per_frame_ms:.3} ms each",
        frame_s * 1000.0
    );
}
