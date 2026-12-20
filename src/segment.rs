//! Cutting speech where it pauses, by a voice activity detector: the rule a live session ends an
//! utterance by, and the splitter that cuts an upload longer than a model takes into pieces.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, bail};

use crate::INPUT_SAMPLE_RATE;
use crate::stt::{Segment, SpeechToText, Transcript};
use crate::vad::{Detector, FRAME};

/// 16 kHz samples per millisecond.
const SAMPLES_PER_MS: usize = INPUT_SAMPLE_RATE as usize / 1000;

/// Turn detection settings: OpenAI's `server_vad`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vad {
    pub threshold: f64,
    pub prefix_padding_ms: u64,
    pub silence_duration_ms: u64,
}

/// OpenAI's documented defaults for `server_vad`. Long uploads are cut with these too.
pub const DEFAULT_VAD: Vad = Vad {
    threshold: 0.5,
    prefix_padding_ms: 300,
    silence_duration_ms: 500,
};

/// How far below the threshold a frame must fall to count as silence once speech has started:
/// Silero's own rule, so one frame near the threshold does not end an utterance.
const HYSTERESIS: f32 = 0.15;

impl Vad {
    /// Whether a frame with this speech probability starts speech.
    pub fn starts(&self, probability: f32) -> bool {
        probability >= self.threshold as f32
    }

    /// With speech in progress: count one frame with this probability into `silence`, the
    /// samples since the last frame of speech, and say whether there has now been enough
    /// silence to end the speech.
    pub fn ends(&self, silence: &mut usize, probability: f32) -> bool {
        if probability < (self.threshold as f32 - HYSTERESIS).max(0.01) {
            *silence += FRAME;
        } else {
            *silence = 0;
        }
        *silence >= self.silence_duration_ms as usize * SAMPLES_PER_MS
    }

    /// Samples kept in front of speech: at most half of `max_samples`, so speech always has
    /// room after its prefix.
    pub fn prefix(&self, max_samples: usize) -> usize {
        (self.prefix_padding_ms as usize * SAMPLES_PER_MS).min(max_samples / 2)
    }
}

/// How far back from the limit a forced cut looks for the quietest moment.
const QUIET_SEARCH: usize = 5 * INPUT_SAMPLE_RATE as usize;

/// The quietest moment is the quietest of these blocks: 10 ms.
const QUIET_BLOCK: usize = INPUT_SAMPLE_RATE as usize / 100;

/// Speech in progress while splitting.
struct Speech {
    /// Where its piece starts, prefix included.
    start: usize,
    /// Samples of silence since its last frame of speech.
    silence: usize,
    /// The end of its last frame of speech.
    heard: usize,
}

/// Where to cut `samples`, 16 kHz mono, into pieces of at most `max_samples` each.
///
/// Speech is found as a live session finds it ([`Vad`]): a piece starts `prefix_padding_ms`
/// before speech and ends as long after the speech's last frame, once `silence_duration_ms` of
/// silence has followed it. Audio between pieces is left out. The detector is reset at the end
/// of each piece: Silero's state, after a loud voice, stays deaf to a quieter one for seconds,
/// even across a second of silence. Speech that reaches `max_samples`
/// without such a pause is cut at the quietest 10 ms of the last five seconds before the limit
/// and goes on in the next piece; a word spoken across that cut may be lost or heard twice.
pub fn split(
    samples: &[f32],
    detector: &mut dyn Detector,
    vad: Vad,
    max_samples: usize,
    cancel: &AtomicBool,
) -> anyhow::Result<Vec<Range<usize>>> {
    let pad = vad.prefix(max_samples);
    let search = QUIET_SEARCH.min(max_samples / 2);
    let mut pieces = Vec::new();
    // Pieces never overlap: a prefix reaches back no further than the last piece's end.
    let mut last_end = 0;
    let mut speech: Option<Speech> = None;
    let (frames, _) = samples.as_chunks::<FRAME>();
    for (i, frame) in frames.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let at = i * FRAME;
        let probability = detector
            .speech_probability(frame)
            .context("voice activity detection")?;
        let Some(s) = &mut speech else {
            if vad.starts(probability) {
                speech = Some(Speech {
                    start: at.saturating_sub(pad).max(last_end),
                    silence: 0,
                    heard: at + FRAME,
                });
            }
            continue;
        };
        if at + FRAME - s.start > max_samples {
            // ponytail: the quietest 10 ms by energy, not a word boundary; a model's own
            // alignment would cut cleaner but costs a second pass.
            let cut = quietest(
                samples,
                (s.start + max_samples - search).max(s.start + 1)..at,
            );
            if s.heard > s.start {
                pieces.push(s.start..cut);
            }
            s.start = cut;
            last_end = cut;
        }
        if vad.ends(&mut s.silence, probability) {
            if s.heard > s.start {
                let end = (s.heard + pad).min(at + FRAME);
                pieces.push(s.start..end);
                last_end = end;
            }
            speech = None;
            detector.reset();
        } else if s.silence == 0 {
            s.heard = at + FRAME;
        }
    }
    if let Some(s) = speech
        && s.heard > s.start
    {
        pieces.push(s.start..(s.heard + pad).min(samples.len()));
    }
    Ok(pieces)
}

/// The middle of the 10 ms block in `range` with the least energy; the latest, on a tie.
fn quietest(samples: &[f32], range: Range<usize>) -> usize {
    let energy = |at: usize| -> f32 { samples[at..at + QUIET_BLOCK].iter().map(|x| x * x).sum() };
    (range.start..range.end.saturating_sub(QUIET_BLOCK))
        .step_by(QUIET_BLOCK)
        .rev()
        .min_by(|&a, &b| energy(a).total_cmp(&energy(b)))
        .map_or(range.end, |at| at + QUIET_BLOCK / 2)
}

/// Whether audio of `len` samples is over a model's limit of `max_samples`, and so needs a
/// detector for [`transcribe`] to cut it with.
pub fn needs_splitting(max_samples: Option<usize>, len: usize) -> bool {
    max_samples.is_some_and(|max| len > max)
}

/// Transcribe all of `samples`, 16 kHz mono, with `model`. A model with no limit
/// (`max_samples` is `None`) gets them whole and its transcript is returned as it is. A model
/// with a limit gets them as one piece when they fit it, and otherwise in the pieces [`split`]
/// finds with `detector`; either way through [`transcribe_pieces`], so its segments are pieces.
pub fn transcribe(
    model: &dyn SpeechToText,
    samples: &[f32],
    language: Option<&str>,
    max_samples: Option<usize>,
    detector: Option<&mut (dyn Detector + '_)>,
    cancel: &AtomicBool,
) -> anyhow::Result<Transcript> {
    let Some(max) = max_samples else {
        return model.transcribe(samples, language, cancel);
    };
    let pieces = if needs_splitting(max_samples, samples.len()) {
        let detector = detector.context("audio over the model's limit needs a detector")?;
        split(samples, detector, DEFAULT_VAD, max, cancel)?
    } else {
        std::iter::once(0..samples.len()).collect()
    };
    transcribe_pieces(model, samples, &pieces, language, cancel)
}

/// Transcribe `pieces` of `samples` with `model`, one after another, and join them: the text is
/// the pieces' texts in order with single spaces between, and each piece that holds any text is
/// a segment timed by where the piece lies in `samples`. A model that times its own output keeps
/// its segments, moved to where its piece starts.
pub fn transcribe_pieces(
    model: &dyn SpeechToText,
    samples: &[f32],
    pieces: &[Range<usize>],
    language: Option<&str>,
    cancel: &AtomicBool,
) -> anyhow::Result<Transcript> {
    let seconds = |at: usize| at as f64 / f64::from(INPUT_SAMPLE_RATE);
    let mut joined = Transcript {
        text: String::new(),
        language: language.map(str::to_owned),
        segments: Vec::new(),
    };
    for piece in pieces {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let transcript = model.transcribe(&samples[piece.clone()], language, cancel)?;
        joined.language = joined.language.or(transcript.language);
        if transcript.text.is_empty() {
            continue;
        }
        if transcript.segments.is_empty() {
            joined.segments.push(Segment {
                start: seconds(piece.start),
                end: seconds(piece.end),
                text: transcript.text.clone(),
            });
        } else {
            let offset = seconds(piece.start);
            joined
                .segments
                .extend(transcript.segments.into_iter().map(|s| Segment {
                    start: s.start + offset,
                    end: s.end + offset,
                    text: s.text,
                }));
        }
        if !joined.text.is_empty() {
            joined.text.push(' ');
        }
        joined.text.push_str(&transcript.text);
    }
    Ok(joined)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    /// Speech wherever the frame is loud.
    struct Loudness;

    impl Detector for Loudness {
        fn speech_probability(&mut self, frame: &[f32; FRAME]) -> anyhow::Result<f32> {
            let loud = frame.iter().map(|x| x.abs()).fold(0.0, f32::max) > 0.1;
            Ok(if loud { 0.9 } else { 0.0 })
        }
    }

    const S: usize = INPUT_SAMPLE_RATE as usize;

    /// `(seconds, loud)` stretches, one after another: a loud stretch is a tone at 0.5.
    fn audio(stretches: &[(f64, bool)]) -> Vec<f32> {
        let mut samples = Vec::new();
        for &(seconds, loud) in stretches {
            let n = (seconds * S as f64) as usize;
            samples.extend((0..n).map(|i| {
                if loud {
                    0.5 * (i as f32 * 0.3).sin()
                } else {
                    0.0
                }
            }));
        }
        samples
    }

    fn split_all(samples: &[f32], max_seconds: usize) -> Vec<Range<usize>> {
        split(
            samples,
            &mut Loudness,
            DEFAULT_VAD,
            max_seconds * S,
            &AtomicBool::new(false),
        )
        .unwrap()
    }

    /// Within one frame of `expected` seconds.
    fn near(at: usize, expected: f64) -> bool {
        (at as f64 - expected * S as f64).abs() <= FRAME as f64
    }

    #[test]
    fn pieces_are_the_speech_padded_with_the_silence_between_left_out() {
        let samples = audio(&[
            (2.0, false),
            (3.0, true),
            (4.0, false),
            (5.0, true),
            (2.0, false),
        ]);
        let pieces = split_all(&samples, 30);
        assert_eq!(pieces.len(), 2, "{pieces:?}");
        // 300 ms of padding on either side of each stretch of speech.
        assert!(
            near(pieces[0].start, 1.7) && near(pieces[0].end, 5.3),
            "{pieces:?}"
        );
        assert!(
            near(pieces[1].start, 8.7) && near(pieces[1].end, 14.3),
            "{pieces:?}"
        );
    }

    #[test]
    fn a_pause_shorter_than_the_silence_duration_does_not_cut() {
        let samples = audio(&[(3.0, true), (0.3, false), (3.0, true), (1.0, false)]);
        let pieces = split_all(&samples, 30);
        assert_eq!(pieces.len(), 1, "{pieces:?}");
        assert!(
            near(pieces[0].start, 0.0) && near(pieces[0].end, 6.6),
            "{pieces:?}"
        );
    }

    #[test]
    fn speech_with_no_pause_is_cut_at_the_quietest_moment_before_the_limit() {
        // 25 s of speech with one 100 ms dip at 18 s, too short to end it, then 20 s more.
        let mut samples = audio(&[(18.0, true), (0.1, false), (27.0, true)]);
        // The dip is the quietest moment in the five seconds before the limit.
        let pieces = split_all(&samples, 20);
        assert_eq!(pieces.len(), 3, "{pieces:?}");
        assert!(
            (18 * S..18 * S + S / 10).contains(&pieces[0].end),
            "{pieces:?}"
        );
        assert_cut_within(&pieces, samples.len(), 20);

        // Speech that never dips is still cut within the limit.
        samples = audio(&[(50.0, true)]);
        assert_cut_within(&split_all(&samples, 20), samples.len(), 20);
    }

    /// `pieces` cover all of `len` samples of unbroken speech one after another, each within
    /// `max_seconds` and, but for the last, no more than five seconds short of it.
    fn assert_cut_within(pieces: &[Range<usize>], len: usize, max_seconds: usize) {
        assert_eq!(pieces.first().map(|p| p.start), Some(0), "{pieces:?}");
        assert_eq!(pieces.last().map(|p| p.end), Some(len), "{pieces:?}");
        for pair in pieces.windows(2) {
            assert_eq!(pair[0].end, pair[1].start, "{pieces:?}");
            assert!(pair[0].len() >= (max_seconds - 5) * S, "{pieces:?}");
        }
        assert!(
            pieces.iter().all(|p| p.len() <= max_seconds * S),
            "{pieces:?}"
        );
    }

    /// Like Silero after a loud speaker: once it has heard a loud frame, it is deaf to quiet
    /// speech until it is reset.
    #[derive(Default)]
    struct Deafened {
        heard_loud: bool,
    }

    impl Detector for Deafened {
        fn speech_probability(&mut self, frame: &[f32; FRAME]) -> anyhow::Result<f32> {
            let peak = frame.iter().map(|x| x.abs()).fold(0.0, f32::max);
            self.heard_loud |= peak > 0.3;
            let floor = if self.heard_loud { 0.3 } else { 0.01 };
            Ok(if peak > floor { 0.9 } else { 0.0 })
        }

        fn reset(&mut self) {
            self.heard_loud = false;
        }
    }

    #[test]
    fn the_detector_starts_afresh_after_each_utterance() {
        // Loud speech, a second of silence, then quiet speech at a tenth of the level.
        let mut samples = audio(&[(3.0, true), (1.0, false)]);
        samples.extend(audio(&[(3.0, true), (1.0, false)]).iter().map(|x| x / 10.0));
        let pieces = split(
            &samples,
            &mut Deafened::default(),
            DEFAULT_VAD,
            30 * S,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(pieces.len(), 2, "{pieces:?}");
        assert!(
            near(pieces[1].start, 3.7) && near(pieces[1].end, 7.3),
            "{pieces:?}"
        );
    }

    #[test]
    fn silence_alone_has_no_pieces() {
        assert!(split_all(&audio(&[(40.0, false)]), 30).is_empty());
        assert!(split_all(&[], 30).is_empty());
    }

    #[test]
    fn splitting_stops_once_cancelled() {
        let cancel = AtomicBool::new(true);
        let samples = audio(&[(5.0, true)]);
        assert!(split(&samples, &mut Loudness, DEFAULT_VAD, 30 * S, &cancel).is_err());
    }

    /// Writes down what it is given; its transcript names the piece by its first sample.
    #[derive(Default)]
    struct Recorder {
        heard: Mutex<Vec<usize>>,
        /// Sets this flag once it has transcribed this many pieces.
        cancel_after: Option<(usize, std::sync::Arc<AtomicBool>)>,
    }

    impl SpeechToText for Recorder {
        fn transcribe(
            &self,
            samples: &[f32],
            language: Option<&str>,
            cancel: &AtomicBool,
        ) -> anyhow::Result<Transcript> {
            if cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            let mut heard = self.heard.lock().unwrap();
            heard.push(samples.len());
            if let Some((n, flag)) = &self.cancel_after
                && heard.len() == *n
            {
                flag.store(true, Ordering::Relaxed);
            }
            // Silence transcribes to nothing.
            let text = if samples.iter().any(|x| x.abs() > 0.1) {
                format!("piece{}", heard.len())
            } else {
                String::new()
            };
            Ok(Transcript {
                text,
                language: language.map(str::to_owned),
                segments: Vec::new(),
            })
        }
    }

    #[test]
    fn pieces_are_transcribed_in_order_and_joined_with_their_times() {
        let samples = audio(&[(1.0, true), (1.0, false), (2.0, true), (1.0, false)]);
        let pieces = [0..S, S..2 * S, 2 * S..4 * S];
        let model = Recorder::default();
        let transcript = transcribe_pieces(
            &model,
            &samples,
            &pieces,
            Some("hi"),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(*model.heard.lock().unwrap(), [S, S, 2 * S]);
        // The silent piece adds no text and no segment.
        assert_eq!(transcript.text, "piece1 piece3");
        assert_eq!(transcript.language.as_deref(), Some("hi"));
        let times: Vec<_> = transcript
            .segments
            .iter()
            .map(|s| (s.start, s.end, s.text.as_str()))
            .collect();
        assert_eq!(times, [(0.0, 1.0, "piece1"), (2.0, 4.0, "piece3")]);
    }

    /// A detector that must not be used.
    struct Unused;

    impl Detector for Unused {
        fn speech_probability(&mut self, _: &[f32; FRAME]) -> anyhow::Result<f32> {
            panic!("the detector was used");
        }
    }

    #[test]
    fn a_model_without_a_limit_gets_the_audio_whole() {
        // Two minutes with pauses, which a model with a limit would get in pieces.
        let samples = audio(&[(50.0, true), (10.0, false), (60.0, true)]);
        let model = Recorder::default();
        let not_cancelled = AtomicBool::new(false);
        assert!(!needs_splitting(None, samples.len()));
        let transcript = transcribe(
            &model,
            &samples,
            None,
            None,
            Some(&mut Unused),
            &not_cancelled,
        )
        .unwrap();
        assert_eq!(*model.heard.lock().unwrap(), [samples.len()]);
        // Its own transcript, untouched: this one times nothing, so it has no segments.
        assert_eq!(transcript.text, "piece1");
        assert!(transcript.segments.is_empty());

        // With a limit the audio fits, it is one piece and one segment, and no detector is used.
        let model = Recorder::default();
        let max = Some(samples.len());
        assert!(!needs_splitting(max, samples.len()));
        let transcript = transcribe(
            &model,
            &samples,
            None,
            max,
            Some(&mut Unused),
            &not_cancelled,
        )
        .unwrap();
        assert_eq!(*model.heard.lock().unwrap(), [samples.len()]);
        assert_eq!(transcript.segments.len(), 1);
        assert_eq!(transcript.segments[0].end, 120.0);

        // Over it, the pause cuts it: two pieces of speech, each with its padding within 61 s.
        let model = Recorder::default();
        let max = Some(61 * S);
        assert!(needs_splitting(max, samples.len()));
        let transcript = transcribe(
            &model,
            &samples,
            None,
            max,
            Some(&mut Loudness),
            &not_cancelled,
        )
        .unwrap();
        assert_eq!(model.heard.lock().unwrap().len(), 2);
        assert_eq!(transcript.text, "piece1 piece2");
    }

    #[test]
    fn transcription_stops_between_pieces_once_cancelled() {
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        let model = Recorder {
            cancel_after: Some((2, cancel.clone())),
            ..Default::default()
        };
        let samples = audio(&[(5.0, true)]);
        let pieces = [0..S, S..2 * S, 2 * S..3 * S, 3 * S..4 * S];
        assert!(transcribe_pieces(&model, &samples, &pieces, None, &cancel).is_err());
        assert_eq!(model.heard.lock().unwrap().len(), 2);
    }

    #[test]
    fn the_live_rule_ends_speech_after_its_silence_duration() {
        let vad = DEFAULT_VAD;
        let mut silence = 0;
        // 500 ms is 15.6 frames: the 16th quiet frame ends it; a frame near the threshold, within
        // the hysteresis, counts as speech and starts the count again.
        for _ in 0..15 {
            assert!(!vad.ends(&mut silence, 0.0));
        }
        assert!(!vad.ends(&mut silence, 0.4));
        assert_eq!(silence, 0);
        for _ in 0..15 {
            assert!(!vad.ends(&mut silence, 0.3));
        }
        assert!(vad.ends(&mut silence, 0.3));
        assert!(vad.starts(0.5) && !vad.starts(0.49));
        assert_eq!(vad.prefix(30 * S), 300 * SAMPLES_PER_MS);
        assert_eq!(vad.prefix(S / 2), S / 4);
    }
}
