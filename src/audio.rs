//! Turn an uploaded audio file into the 16 kHz mono samples the models take, and frame
//! generated speech as WAV.

use std::fmt;
use std::io::{self, Cursor, ErrorKind, Read, Write};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::INPUT_SAMPLE_RATE;

/// Longest audio accepted, in seconds: 30 minutes, about 115 MB of decoded samples at 16 kHz.
pub const MAX_AUDIO_SECONDS: u32 = 30 * 60;

/// Shortest audio accepted, in seconds: a tenth of a second at whatever rate it is decoded to.
/// Less is a client mistake, not a transcription.
pub const MIN_AUDIO_SECONDS: f64 = 0.1;
const _: () = assert!(
    INPUT_SAMPLE_RATE as usize / 10 == (MIN_AUDIO_SECONDS * INPUT_SAMPLE_RATE as f64) as usize
);

/// A decode that runs longer than this is ended. Decoding the largest upload takes a few
/// seconds; a stalled or adversarial file must not hold a process open.
const DECODE_TIMEOUT: Duration = Duration::from_secs(60);

/// How much of ffmpeg's stderr is kept for the log; the rest is read and dropped.
const STDERR_KEPT: u64 = 4096;

#[derive(Debug)]
pub enum AudioError {
    /// The file needs ffmpeg and ffmpeg is not installed.
    FfmpegMissing,
    /// ffmpeg failed or timed out. Its message goes to the server log, not the client.
    Undecodable,
    TooShort,
    /// Longer than this many seconds; decoding stopped there.
    TooLong(usize),
    /// A sample is NaN or infinite: no audio has those.
    NotFinite,
    /// The caller cancelled the decode; ffmpeg was ended.
    Cancelled,
    Io(io::Error),
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::FfmpegMissing => write!(
                f,
                "decoding this file needs ffmpeg, which is not installed on the server; \
                 install it or send 16 kHz mono WAV"
            ),
            Self::Undecodable => write!(f, "could not decode the audio file"),
            Self::TooShort => write!(f, "audio is shorter than 0.1 seconds"),
            Self::TooLong(seconds) => write!(f, "audio is longer than {seconds} seconds"),
            Self::NotFinite => write!(f, "audio has samples that are not finite numbers"),
            Self::Cancelled => write!(f, "decoding was cancelled"),
            Self::Io(e) => write!(f, "decoding audio: {e}"),
        }
    }
}

impl std::error::Error for AudioError {}

/// Decode any audio file to 16 kHz mono `f32` samples. Blocks: it may run a subprocess,
/// which is ended as soon as `cancel` is set.
pub fn decode(file: &[u8], cancel: &AtomicBool) -> Result<Vec<f32>, AudioError> {
    decode_at(file, INPUT_SAMPLE_RATE, MAX_AUDIO_SECONDS as usize, cancel)
}

/// As [`decode`], to mono at `sample_rate`. Shorter than 0.1 s is an error, and so is longer than
/// `max_seconds`: decoding stops there rather than holding the rest. So is any sample that is
/// not a finite number.
pub fn decode_at(
    file: &[u8],
    sample_rate: u32,
    max_seconds: usize,
    cancel: &AtomicBool,
) -> Result<Vec<f32>, AudioError> {
    let max_samples = max_seconds * sample_rate as usize;
    let samples = match read_wav_mono(file, sample_rate) {
        Some(samples) => samples,
        None => run_decoder(
            ffmpeg_command(sample_rate),
            file,
            cancel,
            DECODE_TIMEOUT,
            max_samples,
        )
        .map_err(|e| match e {
            AudioError::TooLong(_) => AudioError::TooLong(max_seconds),
            e => e,
        })?,
    };
    if samples.len() < sample_rate as usize / 10 {
        return Err(AudioError::TooShort);
    }
    if samples.len() > max_samples {
        return Err(AudioError::TooLong(max_seconds));
    }
    if !samples.iter().all(|s| s.is_finite()) {
        return Err(AudioError::NotFinite);
    }
    Ok(samples)
}

/// `None` unless `file` is a WAV that is already mono at `sample_rate`.
fn read_wav_mono(file: &[u8], sample_rate: u32) -> Option<Vec<f32>> {
    let reader = hound::WavReader::new(Cursor::new(file)).ok()?;
    let spec = reader.spec();
    if (spec.sample_rate, spec.channels) != (sample_rate, 1) {
        return None;
    }
    match spec.sample_format {
        hound::SampleFormat::Float => reader.into_samples().collect::<Result<_, _>>().ok(),
        hound::SampleFormat::Int => {
            let scale = (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| s.map(|s| s as f32 / scale))
                .collect::<Result<_, _>>()
                .ok()
        }
    }
}

// Simplification: one ffmpeg process per request, fed through a pipe. Pipes also mean an
// MP4/M4A whose index sits at the end of the file cannot be read. Replace with an
// in-process decoder when per-request process start-up shows up in latency measurements.
fn ffmpeg_command(sample_rate: u32) -> Command {
    let mut command = Command::new("ffmpeg");
    command
        .args(["-nostdin", "-hide_banner", "-loglevel", "error"])
        // The upload is untrusted. A playlist, concat script or SDP inside it could name
        // URLs or local files for ffmpeg to open; this leaves it nothing but its own pipes.
        .args(["-protocol_whitelist", "pipe"])
        .args(["-i", "pipe:0"])
        .args(["-f", "f32le", "-ac", "1", "-ar"])
        .arg(sample_rate.to_string())
        .arg("pipe:1");
    command
}

/// An ffmpeg command that encodes 16-bit little-endian mono PCM at `sample_rate`, read from its
/// standard input, to `format` (`mp3`, `opus`, `aac` or `flac`) on its standard output, writing
/// each packet as soon as it is encoded; or, for `pcm` at a rate other than OpenAI's 24 kHz,
/// resamples it to 24 kHz. `None` for any other format, and for `pcm` that is 24 kHz already.
/// Like decoding, it may open nothing but its own pipes; the caller bounds its run time and kills
/// and reaps it.
pub fn encoder_command(format: &str, sample_rate: u32) -> Option<Command> {
    let pcm_rate = crate::SPEECH_SAMPLE_RATE.to_string();
    let resample = ["-ar", pcm_rate.as_str()];
    let (codec, container): (&[&str], &str) = match format {
        // OpenAI's `pcm` has no header and is 24 kHz; clients play it at that rate.
        "pcm" if sample_rate != crate::SPEECH_SAMPLE_RATE => (&resample, "s16le"),
        "mp3" => (&["-c:a", "libmp3lame", "-b:a", "64k"], "mp3"),
        // Ogg Opus, as OpenAI sends it. Pages are cut every 20 ms rather than every second, so
        // the audio streams.
        "opus" => (&["-c:a", "libopus", "-page_duration", "20000"], "ogg"),
        "aac" => (&["-c:a", "aac", "-b:a", "64k"], "adts"),
        "flac" => (&["-c:a", "flac"], "flac"),
        _ => return None,
    };
    let mut command = Command::new("ffmpeg");
    command
        .args(["-nostdin", "-hide_banner", "-loglevel", "error"])
        .args(["-protocol_whitelist", "pipe"])
        // The input is fully described, so nothing needs probing. Without these, ffmpeg 7.1
        // (Debian 13's) reads about 4 s of audio before it encodes any; ffmpeg 9 does not.
        .args(["-probesize", "32", "-analyzeduration", "0"])
        .args(["-f", "s16le", "-ac", "1", "-ar"])
        .arg(sample_rate.to_string())
        .args(["-i", "pipe:0"])
        .args(codec)
        .args(["-flush_packets", "1", "-f", container, "pipe:1"]);
    Some(command)
}

/// Whether `program` is an executable file in a directory on `PATH`. Spawns nothing.
pub fn on_path(program: &str) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::env::var_os("PATH").is_some_and(|path| {
        std::env::split_paths(&path).any(|dir| {
            std::fs::metadata(dir.join(program))
                .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        })
    })
}

/// A WAV header for 16-bit mono PCM of unknown length, sent before audio that is still being
/// generated. Both sizes are the maximum, as streaming WAV writers do; readers take the data
/// up to the end of the stream.
pub fn streaming_wav_header(sample_rate: u32) -> [u8; 44] {
    let mut header = [0_u8; 44];
    let fields: [&[u8]; 13] = [
        b"RIFF",
        &u32::MAX.to_le_bytes(),
        b"WAVE",
        b"fmt ",
        &16_u32.to_le_bytes(),
        &1_u16.to_le_bytes(), // PCM
        &1_u16.to_le_bytes(), // channels
        &sample_rate.to_le_bytes(),
        &(sample_rate * 2).to_le_bytes(), // bytes per second
        &2_u16.to_le_bytes(),             // bytes per frame
        &16_u16.to_le_bytes(),            // bits per sample
        b"data",
        &u32::MAX.to_le_bytes(),
    ];
    let mut at = 0;
    for field in fields {
        header[at..at + field.len()].copy_from_slice(field);
        at += field.len();
    }
    header
}

/// How a decoder process ended.
enum Ended {
    Exited(ExitStatus),
    TimedOut,
    Cancelled,
}

/// Run `command` with `file` on its stdin, reading little-endian `f32` samples from its
/// stdout. The process is killed and reaped on timeout or cancellation.
fn run_decoder(
    mut command: Command,
    file: &[u8],
    cancel: &AtomicBool,
    timeout: Duration,
    max_samples: usize,
) -> Result<Vec<f32>, AudioError> {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| match e.kind() {
            ErrorKind::NotFound => AudioError::FfmpegMissing,
            _ => AudioError::Io(e),
        })?;

    let mut stdin = child.stdin.take().expect("stdin is piped");
    let stdout = child.stdout.take().expect("stdout is piped");
    let mut stderr = child.stderr.take().expect("stderr is piped");
    let (ended, samples, messages) = std::thread::scope(|scope| {
        // Each pipe gets its own thread so none fills while another is waited on. A write
        // error means the decoder stopped reading; how it ended says why.
        scope.spawn(move || {
            let _ = stdin.write_all(file);
        });
        let samples = scope.spawn(move || read_samples(stdout, max_samples));
        let messages = scope.spawn(move || {
            let mut kept = Vec::new();
            let _ = (&mut stderr).take(STDERR_KEPT).read_to_end(&mut kept);
            let _ = io::copy(&mut stderr, &mut io::sink());
            String::from_utf8_lossy(&kept).trim().to_owned()
        });
        let ended = wait_or_kill(&mut child, timeout, cancel);
        if ended.is_err() {
            // Waiting itself failed; end the process anyway so the readers above finish.
            let _ = child.kill();
            let _ = child.wait();
        }
        let samples = samples.join().expect("reader does not panic");
        let messages = messages.join().expect("reader does not panic");
        (ended, samples, messages)
    });

    // Debug formatting keeps the decoder's (client-influenced) text on one log line.
    match ended.map_err(AudioError::Io)? {
        Ended::Cancelled => Err(AudioError::Cancelled),
        Ended::TimedOut => {
            eprintln!("decoder killed after {timeout:?}: {messages:?}");
            Err(AudioError::Undecodable)
        }
        Ended::Exited(status) => match samples.map_err(AudioError::Io)? {
            // Stopped reading at the limit; the decoder then failed on its closed pipe.
            None => Err(AudioError::TooLong(0)),
            Some(samples) if status.success() => Ok(samples),
            Some(_) => {
                eprintln!("decoder failed ({status}): {messages:?}");
                Err(AudioError::Undecodable)
            }
        },
    }
}

/// Read little-endian `f32` samples as they arrive. `None` once there are more than
/// `max` of them; returning drops `pipe`, which ends the writer.
fn read_samples(mut pipe: impl Read, max: usize) -> io::Result<Option<Vec<f32>>> {
    let mut samples = Vec::new();
    let mut buffer = [0_u8; 64 * 1024];
    let mut carried = 0;
    loop {
        let read = match pipe.read(&mut buffer[carried..]) {
            Ok(0) => return Ok(Some(samples)),
            Ok(read) => read,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        let filled = carried + read;
        let (whole, rest) = buffer[..filled].as_chunks::<4>();
        samples.extend(whole.iter().map(|b| f32::from_le_bytes(*b)));
        if samples.len() > max {
            return Ok(None);
        }
        carried = rest.len();
        buffer.copy_within(filled - carried..filled, 0);
    }
}

/// Wait for `child` to exit. On timeout or cancellation, kill and reap it.
fn wait_or_kill(child: &mut Child, timeout: Duration, cancel: &AtomicBool) -> io::Result<Ended> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Ended::Exited(status));
        }
        let ended = if cancel.load(Ordering::Relaxed) {
            Ended::Cancelled
        } else if Instant::now() >= deadline {
            Ended::TimedOut
        } else {
            std::thread::sleep(Duration::from_millis(5));
            continue;
        };
        child.kill()?;
        child.wait()?;
        return Ok(ended);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(sample_rate: u32, samples: impl Iterator<Item = i16>) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut file = Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut file, spec).unwrap();
        for s in samples {
            writer.write_sample(s).unwrap();
        }
        writer.finalize().unwrap();
        file.into_inner()
    }

    /// One second of a 440 Hz tone at half of full scale.
    fn tone(sample_rate: u32) -> Vec<u8> {
        wav(
            sample_rate,
            (0..sample_rate).map(|i| {
                let t = i as f32 / sample_rate as f32;
                ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.5 * 32767.0) as i16
            }),
        )
    }

    fn rms(samples: &[f32]) -> f32 {
        (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
    }

    fn not_cancelled() -> AtomicBool {
        AtomicBool::new(false)
    }

    #[test]
    fn reads_16k_mono_wav_directly() {
        let file = tone(16_000);
        assert!(read_wav_mono(&file, 16_000).is_some());
        let samples = decode(&file, &not_cancelled()).unwrap();
        assert_eq!(samples.len(), 16_000);
        assert!((rms(&samples) - 0.354).abs() < 0.01);
    }

    #[test]
    fn resamples_44k_wav_through_ffmpeg() {
        let file = tone(44_100);
        assert!(
            read_wav_mono(&file, 16_000).is_none(),
            "must take the ffmpeg path"
        );
        let samples = decode(&file, &not_cancelled()).unwrap();
        // One second of audio, give or take the resampler's edge.
        assert!(
            (15_900..=16_100).contains(&samples.len()),
            "{}",
            samples.len()
        );
        assert!((rms(&samples) - 0.354).abs() < 0.02, "{}", rms(&samples));
    }

    /// What the speech endpoint sends must decode, here through ffmpeg as any upload would.
    #[test]
    fn a_streamed_wav_decodes_to_its_full_length() {
        let mut file = streaming_wav_header(24_000).to_vec();
        for i in 0..24_000 {
            let t = i as f32 / 24_000.0;
            let s = ((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.5 * 32767.0) as i16;
            file.extend(s.to_le_bytes());
        }
        let samples = decode(&file, &not_cancelled()).unwrap();
        assert!(
            (15_900..=16_100).contains(&samples.len()),
            "{}",
            samples.len()
        );
        assert!((rms(&samples) - 0.354).abs() < 0.02, "{}", rms(&samples));
    }

    /// Each encoded speech format decodes back to the second of audio it was given.
    #[test]
    fn every_encoded_format_decodes_to_its_full_length() {
        let _encoders = crate::standin::ENCODERS.blocking_lock();
        let pcm: Vec<u8> = (0..24_000)
            .flat_map(|i| {
                let t = i as f32 / 24_000.0;
                (((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.5 * 32767.0) as i16)
                    .to_le_bytes()
            })
            .collect();
        for format in ["mp3", "opus", "aac", "flac"] {
            let mut child = encoder_command(format, 24_000)
                .unwrap()
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            let mut stdin = child.stdin.take().unwrap();
            let pcm = pcm.clone();
            let feeder = std::thread::spawn(move || stdin.write_all(&pcm));
            let encoded = child.wait_with_output().unwrap();
            feeder.join().unwrap().unwrap();
            assert!(encoded.status.success(), "{format}");
            let samples = decode(&encoded.stdout, &not_cancelled()).unwrap();
            // Codecs pad the start and end by up to a few frames: mp3 and ADTS AAC, whose streams
            // carry no header saying how much to trim, by about 0.06 s.
            assert!(
                (15_800..=17_200).contains(&samples.len()),
                "{format}: {}",
                samples.len()
            );
            assert!(
                (rms(&samples) - 0.354).abs() < 0.03,
                "{format}: {}",
                rms(&samples)
            );
        }
        assert!(encoder_command("wav", 24_000).is_none());
    }

    /// `pcm` from a model at another rate comes out at OpenAI's 24 kHz, the same second long.
    #[test]
    fn pcm_at_another_rate_is_resampled_to_24k() {
        let _encoders = crate::standin::ENCODERS.blocking_lock();
        assert!(encoder_command("pcm", 24_000).is_none());
        let pcm: Vec<u8> = (0..44_100)
            .flat_map(|i| {
                let t = i as f32 / 44_100.0;
                (((2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.5 * 32767.0) as i16)
                    .to_le_bytes()
            })
            .collect();
        let mut child = encoder_command("pcm", 44_100)
            .unwrap()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let feeder = std::thread::spawn(move || stdin.write_all(&pcm));
        let out = child.wait_with_output().unwrap();
        feeder.join().unwrap().unwrap();
        assert!(out.status.success());
        let samples: Vec<f32> = out
            .stdout
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0)
            .collect();
        assert!(
            (23_900..=24_100).contains(&samples.len()),
            "{}",
            samples.len()
        );
        assert!((rms(&samples) - 0.354).abs() < 0.02, "{}", rms(&samples));
    }

    #[test]
    fn finds_programs_on_the_path() {
        assert!(on_path("ffmpeg"));
        assert!(on_path("sh"));
        assert!(!on_path("voxbridge-no-such-program"));
    }

    #[test]
    fn rejects_bytes_that_are_not_audio() {
        let err = decode(b"definitely not audio", &not_cancelled()).unwrap_err();
        assert!(matches!(err, AudioError::Undecodable), "{err}");
    }

    #[test]
    fn rejects_audio_shorter_than_a_tenth_of_a_second() {
        for file in [
            wav(16_000, std::iter::empty()),
            wav(16_000, std::iter::once(1000)),
            wav(44_100, std::iter::once(1000)),
            wav(16_000, std::iter::repeat_n(0, 1599)),
        ] {
            let err = decode(&file, &not_cancelled()).unwrap_err();
            assert!(matches!(err, AudioError::TooShort), "{err}");
        }
        assert!(decode(&wav(16_000, std::iter::repeat_n(0, 1600)), &not_cancelled()).is_ok());
    }

    /// A float WAV of `samples` at `sample_rate`.
    fn float_wav(sample_rate: u32, samples: &[f32]) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut file = Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut file, spec).unwrap();
        for &s in samples {
            writer.write_sample(s).unwrap();
        }
        writer.finalize().unwrap();
        file.into_inner()
    }

    /// Fails if NaN or infinite samples pass, read directly or through ffmpeg: a NaN has no
    /// loudness, so it would pass a silence check and be stored as digital silence.
    #[test]
    fn samples_that_are_not_numbers_are_refused() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut samples = vec![0.1_f32; 16_000];
            samples[8000] = bad;
            for rate in [16_000, 44_100] {
                let err = decode(&float_wav(rate, &samples), &not_cancelled()).unwrap_err();
                assert!(
                    matches!(err, AudioError::NotFinite),
                    "{bad} at {rate}: {err}"
                );
            }
        }
        assert!(decode(&float_wav(16_000, &[0.1; 16_000]), &not_cancelled()).is_ok());
    }

    /// Fails if a decode runs past its limit: the samples are read from an endless stream, so
    /// only stopping at the limit returns at all.
    #[test]
    fn decoding_stops_at_its_limit() {
        assert_eq!(read_samples(io::repeat(0), 1000).unwrap(), None);
        // And the limit is the caller's: 2 s of audio, asked for at most 1 s.
        for rate in [16_000, 44_100] {
            let file = wav(rate, std::iter::repeat_n(1000, 2 * rate as usize));
            let err = decode_at(&file, 16_000, 1, &not_cancelled()).unwrap_err();
            assert!(matches!(err, AudioError::TooLong(1)), "{err}");
        }
    }

    #[test]
    fn reads_samples_split_across_reads() {
        // A reader that hands out 3 bytes at a time, so samples straddle reads.
        struct Trickle(Cursor<Vec<u8>>);
        impl Read for Trickle {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let n = buf.len().min(3);
                self.0.read(&mut buf[..n])
            }
        }
        let bytes: Vec<u8> = [0.5_f32, -0.25, 1.0]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let read = read_samples(Trickle(Cursor::new(bytes.clone())), 10).unwrap();
        assert_eq!(read, Some(vec![0.5, -0.25, 1.0]));
        assert_eq!(read_samples(Cursor::new(bytes), 2).unwrap(), None);
    }

    #[test]
    fn playlists_cannot_reach_files_on_the_server() {
        let dir = std::env::temp_dir().join(format!("voxbridge-audio-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("secret.wav");
        std::fs::write(&target, tone(44_100)).unwrap();
        let target = target.display();
        let playlists = [
            format!("#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{target}\n#EXT-X-ENDLIST\n"),
            format!("#EXTM3U\n#EXTINF:1,\nfile:{target}\n"),
            format!("ffconcat version 1.0\nfile '{target}'\n"),
            "ffconcat version 1.0\nfile 'secret.wav'\n".to_owned(),
        ];
        let results: Vec<_> = playlists
            .iter()
            .map(|p| decode(p.as_bytes(), &not_cancelled()))
            .collect();
        std::fs::remove_dir_all(&dir).unwrap();
        for (playlist, result) in playlists.iter().zip(results) {
            assert!(
                matches!(result, Err(AudioError::Undecodable)),
                "decoded {playlist:?}"
            );
        }
    }

    /// An SDP description makes ffmpeg open RTP. ffmpeg's own default whitelist for it is
    /// `crypto,data`; with the shipped command it must be `pipe`.
    #[test]
    fn the_shipped_command_allows_only_pipes() {
        let sdp = "v=0\no=- 0 0 IN IP4 127.0.0.1\ns=x\nc=IN IP4 127.0.0.1\nt=0 0\n\
                   m=audio 47999 RTP/AVP 0\n";
        let mut child = ffmpeg_command(INPUT_SAMPLE_RATE)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(sdp.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success());
        assert!(stderr.contains("not on whitelist 'pipe'"), "{stderr}");
    }

    /// A stand-in decoder that records its process id, then hangs.
    #[cfg(unix)]
    fn hanging_decoder(pid_file: &std::path::Path) -> Command {
        let mut command = Command::new("sh");
        command
            .arg("-c")
            .arg(r#"echo $$ > "$0"; exec sleep 30"#)
            .arg(pid_file);
        command
    }

    /// `kill -0` succeeds for a live or unreaped (zombie) process, fails once it is reaped.
    #[cfg(unix)]
    fn process_exists(pid: &str) -> bool {
        Command::new("kill")
            .args(["-0", pid])
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success()
    }

    #[cfg(unix)]
    fn run_hanging_decoder(name: &str, timeout: Duration, cancel: &AtomicBool) -> AudioError {
        let pid_file =
            std::env::temp_dir().join(format!("voxbridge-{name}-{}", std::process::id()));
        let started = Instant::now();
        let err =
            run_decoder(hanging_decoder(&pid_file), b"", cancel, timeout, 16_000).unwrap_err();
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
        let pid = std::fs::read_to_string(&pid_file).unwrap();
        std::fs::remove_file(&pid_file).unwrap();
        let pid = pid.trim();
        assert!(
            !process_exists(pid),
            "decoder {pid} was not killed and reaped"
        );
        err
    }

    #[cfg(unix)]
    #[test]
    fn a_decode_past_its_time_is_killed_and_reaped() {
        let err = run_hanging_decoder("timeout", Duration::from_millis(300), &not_cancelled());
        assert!(matches!(err, AudioError::Undecodable), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn a_cancelled_decode_is_killed_and_reaped() {
        let cancel = AtomicBool::new(false);
        let err = std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(300));
                cancel.store(true, Ordering::Relaxed);
            });
            run_hanging_decoder("cancel", Duration::from_secs(60), &cancel)
        });
        assert!(matches!(err, AudioError::Cancelled), "{err}");
    }
}
