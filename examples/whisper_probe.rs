//! Transcribe an audio file with Whisper and report speed.
//!
//!     hf download ggerganov/whisper.cpp ggml-large-v3-turbo.bin    # prints the model path
//!     cargo run --release --features metal --example whisper_probe -- <model.bin> speech.wav ta

mod common;

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use voxbridge::stt::SpeechToText;
use voxbridge::whisper::Whisper;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (model, wav, language) = match args.as_slice() {
        [_, model, wav] => (model, wav, None),
        [_, model, wav, language] => (model, wav, Some(language.as_str())),
        _ => panic!("usage: whisper_probe <ggml-model.bin> <audio-file> [language]"),
    };
    let samples = common::read_audio(wav);
    let audio_s = samples.len() as f64 / f64::from(voxbridge::INPUT_SAMPLE_RATE);

    let started = Instant::now();
    let whisper = Whisper::new(model).expect("load model");
    let load_s = started.elapsed().as_secs_f64();

    let started = Instant::now();
    let text = whisper
        .transcribe(&samples, language, &AtomicBool::new(false))
        .expect("transcribe")
        .text;
    let transcribe_s = started.elapsed().as_secs_f64();

    println!("{text}");
    // Below 1.0 means faster than real time.
    eprintln!(
        "load {load_s:.2}s, transcribe {transcribe_s:.2}s for {audio_s:.2}s of audio, real-time factor {:.3}",
        transcribe_s / audio_s
    );
}
