//! Turn an uploaded audio file into the 16 kHz mono samples the models take.

use std::fmt;
use std::io::{Cursor, ErrorKind, Read, Write};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use crate::INPUT_SAMPLE_RATE;

/// Longest audio accepted, in seconds: about 460 MB of decoded samples.
const MAX_AUDIO_S: u64 = 2 * 60 * 60;

/// A decode that runs longer than this is ended. Decoding the largest upload takes a few
/// seconds; a stalled or adversarial file must not hold a process open.
const DECODE_TIMEOUT: Duration = Duration::from_secs(60);

/// The upload is untrusted. A playlist or concat script inside it could name URLs or local
/// files for ffmpeg to open; the whitelist leaves ffmpeg nothing but its own pipes.
const RESTRICT: [&str; 3] = ["-nostdin", "-protocol_whitelist", "pipe"];

#[derive(Debug)]
pub enum AudioError {
    /// The file needs ffmpeg and ffmpeg is not installed.
    FfmpegMissing,
    /// ffmpeg failed or timed out. Its message goes to the server log, not the client.
    Undecodable,
    TooLong,
    Io(std::io::Error),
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
            Self::TooLong => write!(f, "audio is longer than {} hours", MAX_AUDIO_S / 3600),
            Self::Io(e) => write!(f, "decoding audio: {e}"),
        }
    }
}

impl std::error::Error for AudioError {}

/// Decode any audio file to 16 kHz mono `f32` samples. Blocks: it may run a subprocess.
pub fn decode(file: &[u8]) -> Result<Vec<f32>, AudioError> {
    match read_wav_16k_mono(file) {
        Some(samples) => Ok(samples),
        None => ffmpeg(file),
    }
}

/// `None` unless `file` is a WAV that is already 16 kHz mono.
fn read_wav_16k_mono(file: &[u8]) -> Option<Vec<f32>> {
    let reader = hound::WavReader::new(Cursor::new(file)).ok()?;
    let spec = reader.spec();
    if (spec.sample_rate, spec.channels) != (INPUT_SAMPLE_RATE, 1) {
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
fn ffmpeg(file: &[u8]) -> Result<Vec<f32>, AudioError> {
    let rate = INPUT_SAMPLE_RATE.to_string();
    let mut child = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error"])
        .args(RESTRICT)
        .args(["-i", "pipe:0"])
        .args(["-f", "f32le", "-ac", "1", "-ar", &rate, "pipe:1"])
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
    let max_bytes = MAX_AUDIO_S * u64::from(INPUT_SAMPLE_RATE) * 4;
    let (status, output, messages) = std::thread::scope(|scope| {
        // Each pipe gets its own thread so none fills while another is waited on. A write
        // error means ffmpeg stopped reading; its exit status says why. The output reader
        // stops one byte past the limit, which closes the pipe and ends ffmpeg.
        scope.spawn(move || {
            let _ = stdin.write_all(file);
        });
        let output = scope.spawn(move || {
            let mut bytes = Vec::new();
            stdout
                .take(max_bytes + 1)
                .read_to_end(&mut bytes)
                .map(|_| bytes)
        });
        let messages = scope.spawn(move || {
            let mut bytes = Vec::new();
            let _ = stderr.read_to_end(&mut bytes);
            String::from_utf8_lossy(&bytes).trim().to_owned()
        });
        let status = wait_or_kill(&mut child, DECODE_TIMEOUT);
        if status.is_err() {
            // Waiting itself failed; end ffmpeg anyway so the readers above finish.
            let _ = child.kill();
            let _ = child.wait();
        }
        let output = output.join().expect("reader does not panic");
        let messages = messages.join().expect("reader does not panic");
        (status, output, messages)
    });
    let output = output.map_err(AudioError::Io)?;

    if output.len() as u64 > max_bytes {
        return Err(AudioError::TooLong);
    }
    match status.map_err(AudioError::Io)? {
        Some(status) if status.success() && !output.is_empty() => {}
        Some(status) => {
            eprintln!("ffmpeg could not decode an upload ({status}): {messages}");
            return Err(AudioError::Undecodable);
        }
        None => {
            eprintln!("ffmpeg killed after {DECODE_TIMEOUT:?} decoding an upload: {messages}");
            return Err(AudioError::Undecodable);
        }
    }
    Ok(output
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// Wait for `child` to exit; past `timeout`, kill and reap it and return `None`.
fn wait_or_kill(child: &mut Child, timeout: Duration) -> std::io::Result<Option<ExitStatus>> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        if Instant::now() >= deadline {
            child.kill()?;
            child.wait()?;
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(5));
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

    #[test]
    fn reads_16k_mono_wav_directly() {
        let file = tone(16_000);
        assert!(read_wav_16k_mono(&file).is_some());
        let samples = decode(&file).unwrap();
        assert_eq!(samples.len(), 16_000);
        assert!((rms(&samples) - 0.354).abs() < 0.01);
    }

    #[test]
    fn resamples_44k_wav_through_ffmpeg() {
        let file = tone(44_100);
        assert!(
            read_wav_16k_mono(&file).is_none(),
            "must take the ffmpeg path"
        );
        let samples = decode(&file).unwrap();
        // One second of audio, give or take the resampler's edge.
        assert!(
            (15_900..=16_100).contains(&samples.len()),
            "{}",
            samples.len()
        );
        assert!((rms(&samples) - 0.354).abs() < 0.02, "{}", rms(&samples));
    }

    #[test]
    fn rejects_bytes_that_are_not_audio() {
        let err = decode(b"definitely not audio").unwrap_err();
        assert!(matches!(err, AudioError::Undecodable), "{err}");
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
        let results: Vec<_> = playlists.iter().map(|p| decode(p.as_bytes())).collect();
        std::fs::remove_dir_all(&dir).unwrap();
        for (playlist, result) in playlists.iter().zip(results) {
            assert!(
                matches!(result, Err(AudioError::Undecodable)),
                "decoded {playlist:?}"
            );
        }
    }

    /// The playlists above already fail on ffmpeg 9 for other reasons (no file name to
    /// detect HLS by; concat's safe mode). This checks the whitelist itself holds.
    #[test]
    fn the_restriction_blocks_files() {
        let path =
            std::env::temp_dir().join(format!("voxbridge-restrict-{}.wav", std::process::id()));
        std::fs::write(&path, tone(44_100)).unwrap();
        let output = Command::new("ffmpeg")
            .args(RESTRICT)
            .arg("-i")
            .arg(&path)
            .args(["-f", "f32le", "pipe:1"])
            .output()
            .unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("not on whitelist"), "{stderr}");
    }

    #[test]
    fn a_decode_past_its_time_is_killed() {
        let mut child = Command::new("sleep").arg("30").spawn().unwrap();
        let started = Instant::now();
        assert!(
            wait_or_kill(&mut child, Duration::from_millis(100))
                .unwrap()
                .is_none()
        );
        assert!(started.elapsed() < Duration::from_secs(5));
        // Reaped: the exit status is already collected.
        assert!(child.try_wait().unwrap().is_some());
    }
}
