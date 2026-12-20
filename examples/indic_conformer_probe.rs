//! Transcribe audio files with IndicConformer and report speed.
//!
//!     cargo run --release --example indic_conformer_probe -- <snapshot-dir> <language> <audio-file>...
//!
//! `<snapshot-dir>` is the repository at the manifest's revision, for example
//! `~/.cache/huggingface/hub/models--ai4bharat--indic-conformer-600m-multilingual/snapshots/<revision>`.
//! Prints one line per file: its name, then the transcript.

mod common;

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use voxbridge::indic_conformer::IndicConformer;
use voxbridge::stt::SpeechToText;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, dir, language, files @ ..] = args.as_slice() else {
        panic!("usage: indic_conformer_probe <snapshot-dir> <language> <audio-file>...");
    };

    let started = Instant::now();
    let model = IndicConformer::new(Path::new(dir)).expect("load model");
    eprintln!("load {:.2}s", started.elapsed().as_secs_f64());

    for file in files {
        let samples = common::read_audio(file);
        let audio_s = samples.len() as f64 / f64::from(voxbridge::INPUT_SAMPLE_RATE);
        let started = Instant::now();
        let text = model
            .transcribe(&samples, Some(language), &AtomicBool::new(false))
            .expect("transcribe")
            .text;
        let transcribe_s = started.elapsed().as_secs_f64();
        println!("{file}\t{text}");
        // Below 1.0 means faster than real time.
        eprintln!(
            "{file}: transcribe {transcribe_s:.2}s for {audio_s:.2}s of audio, real-time factor {:.3}",
            transcribe_s / audio_s
        );
    }
}
