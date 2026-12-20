//! AI4Bharat's IndicConformer 600M multilingual on ONNX Runtime: the audio front end in Rust,
//! the encoder and the CTC decoder as the repository's ONNX graphs, greedy decoding in Rust.
//!
//! Follows the repository's reference script `model_onnx.py` and its TorchScript front end
//! `assets/preprocessor.ts`, whose constants are copied below.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, bail, ensure};
use ort::session::{RunOptions, Session};
use ort::value::Tensor;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use crate::stt::{SpeechToText, Transcript};

const N_FFT: usize = 512;
const HOP: usize = 160;
const WINDOW: usize = 400;
const BINS: usize = N_FFT / 2 + 1;
const MELS: usize = 80;
const PREEMPHASIS: f32 = 0.97;
/// Added before the log, and the floor of the per-feature variance: 2^-24.
const LOG_GUARD: f64 = 5.960_464_477_539_063e-8;
const STD_GUARD: f64 = 1e-5;

/// The encoder's positional table has 2 × 5000 − 1 rows, so it encodes at most 5000 frames of
/// 80 ms: 400 seconds.
const MAX_ENCODER_FRAMES: usize = 5000;
/// Input frames per encoder frame.
const SUBSAMPLING: usize = 8;

/// Each language's tokens sit in its own 257 columns of the decoder's output; the last is blank.
const TOKENS: usize = 257;

/// Log-mel features as the reference's TorchScript front end computes them: pre-emphasis,
/// reflect-padded STFT (512-point, 400-sample symmetric Hann window, hop 160), power, 80
/// Slaney mel bands, log, then each band normalised over the utterance. No dither.
struct FrontEnd {
    /// The Hann window centred in `N_FFT` samples, zero at both ends, as `torch.stft` pads it.
    window: Vec<f32>,
    /// Per mel band, its first frequency bin and its weights from there: a band spans a few bins
    /// and is zero elsewhere.
    mel: Vec<(usize, Vec<f32>)>,
    fft: Arc<dyn Fft<f32>>,
}

impl Default for FrontEnd {
    fn default() -> Self {
        let offset = (N_FFT - WINDOW) / 2;
        let mut window = vec![0.0; N_FFT];
        for i in 0..WINDOW {
            let phase = 2.0 * std::f64::consts::PI * i as f64 / (WINDOW - 1) as f64;
            window[offset + i] = (0.5 - 0.5 * phase.cos()) as f32;
        }
        Self {
            window,
            mel: slaney_mel()
                .as_chunks::<BINS>()
                .0
                .iter()
                .map(|band| {
                    let first = band.iter().position(|&w| w != 0.0).unwrap_or(0);
                    let end = band
                        .iter()
                        .rposition(|&w| w != 0.0)
                        .map_or(first, |i| i + 1);
                    (first, band[first..end].to_vec())
                })
                .collect(),
            fft: FftPlanner::new().plan_fft_forward(N_FFT),
        }
    }
}

impl FrontEnd {
    /// Features of 16 kHz mono `samples`: `MELS` rows of one value per frame, and the number of
    /// frames, one per `HOP` samples plus one.
    fn features(&self, samples: &[f32]) -> anyhow::Result<(Vec<f32>, usize)> {
        let pad = N_FFT / 2;
        // Reflect padding needs more samples than it pads with.
        ensure!(
            samples.len() > pad,
            "audio is too short: {} samples",
            samples.len()
        );
        let frames = samples.len() / HOP + 1;

        let mut emphasised = Vec::with_capacity(samples.len());
        emphasised.push(samples[0]);
        emphasised.extend(samples.windows(2).map(|w| w[1] - PREEMPHASIS * w[0]));
        // Reflect: the edge sample is not repeated.
        let n = emphasised.len();
        let padded = |i: usize| -> f32 {
            match i.checked_sub(pad) {
                None => emphasised[pad - i],
                Some(j) if j < n => emphasised[j],
                Some(j) => emphasised[2 * (n - 1) - j],
            }
        };

        let mut features = vec![0.0f32; MELS * frames];
        let mut buffer = vec![Complex32::default(); N_FFT];
        let mut scratch = vec![Complex32::default(); self.fft.get_inplace_scratch_len()];
        let mut power = [0.0f32; BINS];
        for t in 0..frames {
            for (k, slot) in buffer.iter_mut().enumerate() {
                *slot = Complex32::new(padded(t * HOP + k) * self.window[k], 0.0);
            }
            self.fft.process_with_scratch(&mut buffer, &mut scratch);
            for (p, c) in power.iter_mut().zip(&buffer) {
                *p = c.norm_sqr();
            }
            for (m, (first, weights)) in self.mel.iter().enumerate() {
                let energy: f32 = weights
                    .iter()
                    .zip(&power[*first..])
                    .map(|(w, p)| w * p)
                    .sum();
                features[m * frames + t] = (f64::from(energy) + LOG_GUARD).ln() as f32;
            }
        }

        for band in features.chunks_exact_mut(frames) {
            let mean = band.iter().map(|&x| f64::from(x)).sum::<f64>() / frames as f64;
            let variance = band
                .iter()
                .map(|&x| (f64::from(x) - mean).powi(2))
                .sum::<f64>()
                / (frames as f64 - 1.0);
            let std = variance.max(LOG_GUARD).sqrt() + STD_GUARD;
            for x in band {
                *x = ((f64::from(*x) - mean) / std) as f32;
            }
        }
        Ok((features, frames))
    }
}

/// librosa's default mel filterbank (Slaney scale and area normalisation), 0 to 8 kHz, as
/// `MELS` rows of `BINS` weights.
fn slaney_mel() -> Vec<f32> {
    const SAMPLE_RATE: f64 = crate::INPUT_SAMPLE_RATE as f64;
    // Linear below 1 kHz, logarithmic above.
    let (step, knee_hz) = (200.0 / 3.0, 1000.0);
    let knee_mel = knee_hz / step;
    let log_step = 6.4f64.ln() / 27.0;
    let to_mel = |hz: f64| {
        if hz >= knee_hz {
            knee_mel + (hz / knee_hz).ln() / log_step
        } else {
            hz / step
        }
    };
    let to_hz = |mel: f64| {
        if mel >= knee_mel {
            knee_hz * (log_step * (mel - knee_mel)).exp()
        } else {
            mel * step
        }
    };
    let top = to_mel(SAMPLE_RATE / 2.0);
    let edges: Vec<f64> = (0..MELS + 2)
        .map(|i| to_hz(top * i as f64 / (MELS + 1) as f64))
        .collect();
    let mut bank = vec![0.0; MELS * BINS];
    for m in 0..MELS {
        let (low, centre, high) = (edges[m], edges[m + 1], edges[m + 2]);
        let norm = 2.0 / (high - low);
        for k in 0..BINS {
            let hz = SAMPLE_RATE / 2.0 * k as f64 / (BINS - 1) as f64;
            let rising = (hz - low) / (centre - low);
            let falling = (high - hz) / (high - centre);
            bank[m * BINS + k] = (rising.min(falling).max(0.0) * norm) as f32;
        }
    }
    bank
}

/// One language's slice of the decoder output.
struct Language {
    /// The decoder's output columns that belong to the language, in token order.
    columns: Vec<usize>,
    tokens: Vec<String>,
}

struct Sessions {
    encoder: Session,
    ctc: Session,
}

pub struct IndicConformer {
    front_end: FrontEnd,
    // ponytail: one request runs the graphs at a time (`ort` runs a session through `&mut`);
    // ONNX Runtime's own threads already use every core for that one.
    sessions: Mutex<Sessions>,
    languages: HashMap<String, Language>,
}

impl IndicConformer {
    /// Load from `dir`, the repository's snapshot: `assets/encoder.onnx` with its external
    /// weight files, `assets/ctc_decoder.onnx`, `assets/vocab.json`, `assets/language_masks.json`.
    pub fn new(dir: &Path) -> anyhow::Result<Self> {
        let assets = dir.join("assets");
        let environment = crate::onnx_environment()?;
        let session = |name: &str| -> anyhow::Result<Session> {
            let path = assets.join(name);
            // CPU only, in every build. `ort`'s default device policy would register CoreML on
            // macOS, which takes the encoder in 267 pieces: measured slower than the CPU alone,
            // and three times the memory.
            let mut builder = Session::builder(&environment)?
                .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
                .map_err(ort::Error::<()>::from)?;
            builder
                .commit_from_file(&path)
                .with_context(|| format!("loading {}", path.display()))
        };
        let sessions = Sessions {
            encoder: session("encoder.onnx")?,
            ctc: session("ctc_decoder.onnx")?,
        };

        let read = |name: &str| -> anyhow::Result<Vec<u8>> {
            let path = assets.join(name);
            std::fs::read(&path).with_context(|| format!("reading {}", path.display()))
        };
        let mut vocab: HashMap<String, Vec<String>> = serde_json::from_slice(&read("vocab.json")?)?;
        let masks: HashMap<String, Vec<bool>> =
            serde_json::from_slice(&read("language_masks.json")?)?;
        let mut languages = HashMap::new();
        for (code, mask) in masks {
            let tokens = vocab
                .remove(&code)
                .with_context(|| format!("vocab.json has no language `{code}`"))?;
            let columns: Vec<usize> = (0..mask.len()).filter(|&i| mask[i]).collect();
            ensure!(
                columns.len() == tokens.len() && tokens.len() == TOKENS,
                "language `{code}`: {} columns for {} tokens",
                columns.len(),
                tokens.len()
            );
            languages.insert(code, Language { columns, tokens });
        }
        Ok(Self {
            front_end: FrontEnd::default(),
            sessions: Mutex::new(sessions),
            languages,
        })
    }
}

impl SpeechToText for IndicConformer {
    fn transcribe(
        &self,
        samples: &[f32],
        language: Option<&str>,
        cancel: &AtomicBool,
    ) -> anyhow::Result<Transcript> {
        let code = language.context("IndicConformer needs a language: it does not detect one")?;
        let language = self
            .languages
            .get(code)
            .with_context(|| format!("IndicConformer has no language `{code}`"))?;
        let (features, frames) = self.front_end.features(samples)?;
        ensure!(
            frames.div_ceil(SUBSAMPLING) <= MAX_ENCODER_FRAMES,
            "audio is longer than the encoder's {} frames",
            MAX_ENCODER_FRAMES
        );
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }

        let options = RunOptions::new()?;
        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        let Sessions { encoder, ctc } = &mut *sessions;
        let text = stop_on_cancel(&options, cancel, || {
            let encoded = encoder.run_with_options(
                ort::inputs![
                    "audio_signal" => Tensor::from_array(([1, MELS, frames], features))?,
                    "length" => Tensor::from_array(([1], vec![frames as i64]))?,
                ],
                &options,
            )?;
            let logits = ctc.run_with_options(
                ort::inputs!["encoder_output" => &encoded["outputs"]],
                &options,
            )?;
            let (shape, logits) = logits["logprobs"].try_extract_tensor::<f32>()?;
            Ok(greedy_ctc(logits, shape[2] as usize, language))
        })?;
        Ok(Transcript {
            text,
            language: Some(code.to_owned()),
            segments: Vec::new(),
        })
    }
}

/// Run `work`, telling ONNX Runtime to stop between graph nodes once `cancel` is set.
fn stop_on_cancel<T>(
    options: &RunOptions,
    cancel: &AtomicBool,
    work: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let done = AtomicBool::new(false);
    let result = std::thread::scope(|scope| {
        let watcher = scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                if cancel.load(Ordering::Relaxed) {
                    let _ = options.terminate();
                    return;
                }
                std::thread::park_timeout(Duration::from_millis(10));
            }
        });
        let result = work();
        done.store(true, Ordering::Relaxed);
        watcher.thread().unpark();
        result
    });
    if cancel.load(Ordering::Relaxed) {
        bail!("cancelled");
    }
    result
}

/// The reference's greedy CTC: per frame the best of the language's columns (the first, on a
/// tie, as `torch.argmax`), repeats collapsed, blanks dropped, `▁` read as a space.
fn greedy_ctc(logits: &[f32], width: usize, language: &Language) -> String {
    let blank = language.tokens.len() - 1;
    let mut text = String::new();
    let mut previous = None;
    for frame in logits.chunks_exact(width) {
        let mut best = (0, f32::NEG_INFINITY);
        for (token, &column) in language.columns.iter().enumerate() {
            if frame[column] > best.1 {
                best = (token, frame[column]);
            }
        }
        if previous != Some(best.0) && best.0 != blank {
            text.push_str(&language.tokens[best.0]);
        }
        previous = Some(best.0);
    }
    text.replace('▁', " ").trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `python/tests/fixtures/hindi.wav`: 8 s of 16-bit samples, scaled to ±1.
    fn fixture() -> Vec<f32> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("python/tests/fixtures/hindi.wav");
        let reader = hound::WavReader::open(path).unwrap();
        assert_eq!(reader.spec().sample_rate, crate::INPUT_SAMPLE_RATE);
        reader
            .into_samples::<i16>()
            .map(|s| f32::from(s.unwrap()) / 32768.0)
            .collect()
    }

    /// 1.5 s of [`fixture`] from 1.0 s.
    fn excerpt() -> Vec<f32> {
        fixture()[16_000..40_000].to_vec()
    }

    /// The reference front end's output for [`excerpt`]: `testdata/indic_conformer_features.f32`
    /// holds `MELS` × 151 little-endian `f32`, written by running `assets/preprocessor.ts` at
    /// the manifest's revision with PyTorch 2.8.
    #[test]
    fn features_match_the_reference_front_end() {
        let golden: Vec<f32> = include_bytes!("../testdata/indic_conformer_features.f32")
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let (features, frames) = FrontEnd::default().features(&excerpt()).unwrap();
        assert_eq!(frames, 151);
        assert_eq!(features.len(), golden.len());
        let worst = features
            .iter()
            .zip(&golden)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        // Normalised features span about ±5 and differ only by float rounding: 4.3e-5 at most
        // when this test was written.
        assert!(worst < 5e-4, "largest difference {worst}");
    }

    #[test]
    fn greedy_ctc_collapses_repeats_and_drops_blanks() {
        // Three columns of a five-column output, in the order 4, 0, 2: tokens `▁a`, `b`, blank.
        let language = Language {
            columns: vec![4, 0, 2],
            tokens: vec!["▁a".into(), "b".into(), "|".into()],
        };
        let mut frames = Vec::new();
        for token in [0, 0, 2, 0, 1, 1, 2, 2, 1] {
            let mut frame = [0.0; 5];
            frame[language.columns[token]] = 1.0;
            frames.extend(frame);
        }
        assert_eq!(greedy_ctc(&frames, 5, &language), "a abb");
    }

    /// The model from the Hugging Face cache, downloading it if needed: the repository is
    /// gated, so this needs an accepted licence and `hf auth login`.
    fn model() -> IndicConformer {
        let registry = crate::registry::Registry::load(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("models")
                .as_path(),
        )
        .unwrap();
        let m = registry.get("indic-conformer-600m").unwrap();
        let dir = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(crate::weights::fetch_all(
                &m.repository,
                &m.revision,
                &m.backends[0].files,
            ))
            .unwrap();
        IndicConformer::new(&dir).unwrap()
    }

    // Agreement with the reference beyond this clip, checked 2026-12-20: on 120 human utterances
    // from the Google FLEURS test split (google/fleurs revision
    // 70bb2e84b976b7e960aa89f1c648e09c59f894dd), 24 each of Hindi, Kannada, Tamil, Telugu and
    // Malayalam, 5.2 to 29.8 s, as 16-bit 16 kHz WAV, this adapter's CTC transcripts equal those
    // of `model_onnx.py`'s CTC path (front end `assets/preprocessor.ts` on PyTorch 2.8) exactly,
    // 120 of 120. Per language, 12 were chosen by python/bench/fleurs.py's SELECTION (the first
    // 12 of at most 30 s) and 12 by ascending sentence id (first recording by file name, at most
    // 30 s). Dataset audio is not in the repository.
    #[test]
    #[ignore = "needs the gated indic-conformer-600m weights (2.5 GB)"]
    fn transcribes_as_the_reference_script_does_and_stops_when_cancelled() {
        let model = model();
        let speech = fixture();
        let not_cancelled = AtomicBool::new(false);
        // `model_onnx.py` at the manifest's revision, CTC, on the same 16-bit samples.
        let reference = "नमस्ते आज मौसम बहुत अच्छा है मैं सोच रहा था कि शाम को पार्क में टहलने चले \
                         और उसके बाद साथ में चाय पियिए";
        let transcript = model
            .transcribe(&speech, Some("hi"), &not_cancelled)
            .unwrap();
        assert_eq!(transcript.text, reference);
        assert_eq!(transcript.language.as_deref(), Some("hi"));
        assert!(model.transcribe(&speech, None, &not_cancelled).is_err());
        assert!(
            model
                .transcribe(&speech, Some("en"), &not_cancelled)
                .is_err()
        );

        // Cancelled a quarter of the way into 30 s of audio, the run stops well short of its end.
        let long: Vec<f32> = speech.iter().cycle().take(30 * 16_000).copied().collect();
        let started = std::time::Instant::now();
        model.transcribe(&long, Some("hi"), &not_cancelled).unwrap();
        let whole = started.elapsed();
        let cancel = AtomicBool::new(false);
        let started = std::time::Instant::now();
        let cancelled = std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(whole / 4);
                cancel.store(true, Ordering::Relaxed);
            });
            model.transcribe(&long, Some("hi"), &cancel)
        });
        let stopped = started.elapsed();
        assert!(cancelled.is_err());
        assert!(stopped < whole * 3 / 4, "{stopped:?} of {whole:?}");
    }
}
