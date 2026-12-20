//! Custom voices and the consent behind them, kept on local disk.
//!
//! The shapes follow OpenAI's: a **consent** is a recording of the speaker reading a consent
//! statement, with a label and the statement's language; a **voice** is a sample of the same
//! speaker, made under one consent. A speech request names a voice by its id. Voice recordings
//! are biometric data, so:
//!
//! - every identifier is random and chosen here (`cons_` or `voice_` and 32 hex digits); no
//!   client-supplied string becomes part of a path, and an id that is not exactly that shape is
//!   never looked up;
//! - directories are private to the user (0700) and files too (0600); recordings are stored as
//!   the WAV this module writes from decoded samples, never as the bytes a client sent;
//! - an entry is written under a staging name and renamed into place, and removed by renaming it
//!   out of place first, so a crash leaves no half-written entry in use; leftovers are swept when
//!   the store opens;
//! - deleting a consent deletes every voice made under it: what remains of the speaker is then
//!   nothing at all. Deleting a voice keeps its consent, as OpenAI's does;
//! - a voice is usable only while its consent is complete: its record parses with every field
//!   filled and its recording is on disk;
//! - creating and deleting either, and every synthesis in a stored voice, appends one line to
//!   `audit.log`: time, event, ids, model. Never audio, names or text.
//!
//! ```text
//! <data dir>/                         0700
//!   audit.log                         0600, JSON lines
//!   consents/cons_<32 hex>/           0700
//!     consent.json  recording.wav     0600
//!   voices/voice_<32 hex>/            0700
//!     voice.json    sample.wav        0600
//! ```
//!
//! ponytail: one directory per entry, listed by reading the directory. At the caps below (100
//! consents, 100 voices) that is a few hundred small reads; a store for thousands of speakers
//! needs an index.

use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Rate of the stored recordings: the rate of the speech the core serves, which is the cloning
/// model's own.
pub const SAMPLE_RATE: u32 = crate::SPEECH_SAMPLE_RATE;

/// The most of each kind the store holds. OpenAI allows an organization 20 voices from samples.
pub const MAX_ENTRIES: usize = 100;

/// Longest label, in characters, as OpenAI's voice names.
pub const MAX_NAME_CHARS: usize = 256;

/// Longest transcript of a sample, in characters: far more than 30 s of speech holds.
pub const MAX_TRANSCRIPT_CHARS: usize = 1000;

const CONSENTS: &str = "consents";
const VOICES: &str = "voices";
const AUDIT: &str = "audit.log";
/// Entries being written or removed start with this; nothing that does is ever read.
const STAGING: char = '.';

/// A consent recording's record, as listed. The recording itself is never served.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Consent {
    pub id: String,
    pub created_at: u64,
    /// BCP 47 tag of the statement's language.
    pub language: String,
    pub name: String,
}

/// A voice made from a sample, as listed. The sample itself is never served.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Voice {
    pub id: String,
    pub created_at: u64,
    pub name: String,
    /// The consent it was made under.
    pub consent: String,
    /// What the sample says, if the client gave it; a model can then follow the sample more
    /// closely.
    pub transcript: Option<String>,
    /// ISO 639-1 language of `transcript`.
    pub language: Option<String>,
}

/// What a cloning model needs from a voice.
pub struct Reference {
    pub voice: Voice,
    /// The sample: 16-bit little-endian mono PCM at [`SAMPLE_RATE`].
    pub pcm: Vec<u8>,
}

#[derive(Debug)]
pub enum Refusal {
    NotFound,
    /// The voice exists, but its consent does not, or is incomplete.
    NoConsent,
    /// The store holds [`MAX_ENTRIES`] of the kind already.
    Full,
    Io(io::Error),
}

impl From<io::Error> for Refusal {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

pub struct Voices {
    root: PathBuf,
    /// Held for every operation: they are small, and a consent deleted while a voice is made
    /// under it must not leave that voice behind.
    lock: Mutex<()>,
}

impl Voices {
    /// Open the store under `root`, creating it private to this user, and sweep what an
    /// interrupted write or removal left behind.
    pub fn open(root: &Path) -> io::Result<Self> {
        for dir in [root.to_owned(), root.join(CONSENTS), root.join(VOICES)] {
            DirBuilder::new().recursive(true).mode(0o700).create(&dir)?;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
        }
        for kind in [CONSENTS, VOICES] {
            for entry in std::fs::read_dir(root.join(kind))? {
                let entry = entry?;
                if entry.file_name().to_string_lossy().starts_with(STAGING) {
                    std::fs::remove_dir_all(entry.path())?;
                }
            }
        }
        Ok(Self {
            root: root.to_owned(),
            lock: Mutex::new(()),
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn create_consent(
        &self,
        name: &str,
        language: &str,
        recording: &[f32],
    ) -> Result<Consent, Refusal> {
        let _held = self.lock.lock().unwrap();
        if self.ids(CONSENTS)?.len() >= MAX_ENTRIES {
            return Err(Refusal::Full);
        }
        let consent = Consent {
            id: new_id("cons_")?,
            created_at: now(),
            language: language.to_owned(),
            name: name.to_owned(),
        };
        let event = Event::new("consent.created").consent(&consent.id);
        self.commit(CONSENTS, &consent.id, &consent, recording, &event)?;
        Ok(consent)
    }

    /// The consent `id`, if it is complete.
    pub fn consent(&self, id: &str) -> Option<Consent> {
        let _held = self.lock.lock().unwrap();
        self.complete_consent(id)
    }

    /// Every complete consent, oldest first.
    pub fn consents(&self) -> io::Result<Vec<Consent>> {
        let _held = self.lock.lock().unwrap();
        let mut all: Vec<_> = self
            .ids(CONSENTS)?
            .iter()
            .filter_map(|id| self.complete_consent(id))
            .collect();
        all.sort_by(|a, b| (a.created_at, &a.id).cmp(&(b.created_at, &b.id)));
        Ok(all)
    }

    pub fn rename_consent(&self, id: &str, name: &str) -> Result<Consent, Refusal> {
        let _held = self.lock.lock().unwrap();
        let mut consent = self.complete_consent(id).ok_or(Refusal::NotFound)?;
        consent.name = name.to_owned();
        let dir = self.dir(CONSENTS, id).ok_or(Refusal::NotFound)?;
        // A new file renamed over the old, so the record is never half written.
        let staged = dir.join(".consent.json");
        let _ = std::fs::remove_file(&staged);
        write_private(
            &staged,
            &serde_json::to_vec(&consent).map_err(io::Error::other)?,
        )?;
        std::fs::rename(&staged, dir.join("consent.json"))?;
        Ok(consent)
    }

    /// Delete the consent `id` and every voice made under it. False if there was none.
    pub fn delete_consent(&self, id: &str) -> io::Result<bool> {
        let _held = self.lock.lock().unwrap();
        if !self.dir(CONSENTS, id).is_some_and(|d| d.exists()) {
            return Ok(false);
        }
        for voice in self.ids(VOICES)? {
            if self.read_voice(&voice).is_some_and(|v| v.consent == id) {
                self.remove(VOICES, &voice)?;
                self.audit(&Event::new("voice.deleted").voice(&voice).consent(id));
            }
        }
        self.remove(CONSENTS, id)?;
        self.audit(&Event::new("consent.deleted").consent(id));
        Ok(true)
    }

    pub fn create_voice(
        &self,
        name: &str,
        consent: &str,
        sample: &[f32],
        transcript: Option<(&str, &str)>,
    ) -> Result<Voice, Refusal> {
        let _held = self.lock.lock().unwrap();
        if self.complete_consent(consent).is_none() {
            return Err(Refusal::NoConsent);
        }
        if self.ids(VOICES)?.len() >= MAX_ENTRIES {
            return Err(Refusal::Full);
        }
        let voice = Voice {
            id: new_id("voice_")?,
            created_at: now(),
            name: name.to_owned(),
            consent: consent.to_owned(),
            transcript: transcript.map(|(text, _)| text.to_owned()),
            language: transcript.map(|(_, language)| language.to_owned()),
        };
        let event = Event::new("voice.created")
            .voice(&voice.id)
            .consent(consent);
        self.commit(VOICES, &voice.id, &voice, sample, &event)?;
        Ok(voice)
    }

    /// Every voice whose consent is complete, oldest first.
    pub fn voices(&self) -> io::Result<Vec<Voice>> {
        let _held = self.lock.lock().unwrap();
        let mut all: Vec<_> = self
            .ids(VOICES)?
            .iter()
            .filter_map(|id| self.read_voice(id))
            .filter(|v| self.complete_consent(&v.consent).is_some())
            .collect();
        all.sort_by(|a, b| (a.created_at, &a.id).cmp(&(b.created_at, &b.id)));
        Ok(all)
    }

    /// Delete the voice `id`, keeping its consent. False if there was none.
    pub fn delete_voice(&self, id: &str) -> io::Result<bool> {
        let _held = self.lock.lock().unwrap();
        let Some(voice) = self.read_voice(id) else {
            return Ok(false);
        };
        self.remove(VOICES, id)?;
        self.audit(
            &Event::new("voice.deleted")
                .voice(id)
                .consent(&voice.consent),
        );
        Ok(true)
    }

    /// The voice `id` and its sample, if its consent is complete.
    pub fn reference(&self, id: &str) -> Result<Reference, Refusal> {
        let _held = self.lock.lock().unwrap();
        self.load(id)
    }

    /// Start a synthesis by `model` in the voice `id`: the voice and its sample as
    /// [`Self::reference`] gives them now, and the audit line, under one lock, so a consent deleted
    /// at any moment before this wins. A synthesis that cannot be recorded must not run.
    pub fn begin_synthesis(&self, id: &str, model: &str) -> Result<Reference, Refusal> {
        let _held = self.lock.lock().unwrap();
        let reference = self.load(id)?;
        let event = Event::new("speech.cloned")
            .voice(id)
            .consent(&reference.voice.consent)
            .model(model);
        self.try_audit(&event)?;
        Ok(reference)
    }

    fn load(&self, id: &str) -> Result<Reference, Refusal> {
        let voice = self.read_voice(id).ok_or(Refusal::NotFound)?;
        if self.complete_consent(&voice.consent).is_none() {
            return Err(Refusal::NoConsent);
        }
        let dir = self.dir(VOICES, id).ok_or(Refusal::NotFound)?;
        let pcm = read_pcm(&dir.join("sample.wav"))?;
        Ok(Reference { voice, pcm })
    }

    /// `<root>/<kind>/<id>`, for an id of exactly the shape this store makes and nothing else.
    fn dir(&self, kind: &str, id: &str) -> Option<PathBuf> {
        let prefix = if kind == CONSENTS { "cons_" } else { "voice_" };
        let digits = id.strip_prefix(prefix)?;
        let ours = digits.len() == 32
            && digits
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        ours.then(|| self.root.join(kind).join(id))
    }

    /// Ids of the entries of `kind` in place, in no order.
    fn ids(&self, kind: &str) -> io::Result<Vec<String>> {
        let mut ids = Vec::new();
        for entry in std::fs::read_dir(self.root.join(kind))? {
            let name = entry?.file_name().to_string_lossy().into_owned();
            if self.dir(kind, &name).is_some() {
                ids.push(name);
            }
        }
        Ok(ids)
    }

    fn complete_consent(&self, id: &str) -> Option<Consent> {
        let dir = self.dir(CONSENTS, id)?;
        let consent: Consent = read_record(&dir.join("consent.json"))?;
        let recorded = std::fs::metadata(dir.join("recording.wav")).is_ok_and(|m| m.len() > 44);
        let filled = consent.id == id && !consent.language.is_empty() && !consent.name.is_empty();
        (recorded && filled && consent.created_at > 0).then_some(consent)
    }

    fn read_voice(&self, id: &str) -> Option<Voice> {
        let dir = self.dir(VOICES, id)?;
        read_record::<Voice>(&dir.join("voice.json")).filter(|v| v.id == id)
    }

    /// Write `record` and `audio` under a staging name, audit `event`, then put the entry in
    /// place. Nothing is left behind if any step fails.
    fn commit(
        &self,
        kind: &str,
        id: &str,
        record: &impl Serialize,
        audio: &[f32],
        event: &Event,
    ) -> io::Result<()> {
        let (record_name, audio_name) = if kind == CONSENTS {
            ("consent.json", "recording.wav")
        } else {
            ("voice.json", "sample.wav")
        };
        let staged = self.root.join(kind).join(format!("{STAGING}new-{id}"));
        let written = (|| {
            DirBuilder::new().mode(0o700).create(&staged)?;
            write_wav(&staged.join(audio_name), audio)?;
            write_private(
                &staged.join(record_name),
                &serde_json::to_vec(record).map_err(io::Error::other)?,
            )?;
            self.try_audit(event)?;
            std::fs::rename(&staged, self.root.join(kind).join(id))
        })();
        if written.is_err() {
            let _ = std::fs::remove_dir_all(&staged);
        }
        written
    }

    /// Take the entry out of place, then remove it and everything in it.
    fn remove(&self, kind: &str, id: &str) -> io::Result<()> {
        let dir = self.dir(kind, id).expect("callers pass checked ids");
        let gone = self.root.join(kind).join(format!("{STAGING}gone-{id}"));
        std::fs::rename(&dir, &gone)?;
        std::fs::remove_dir_all(&gone)
    }

    /// Append `event` to the audit log; a failure is only logged, for events that have
    /// happened already.
    fn audit(&self, event: &Event) {
        if let Err(e) = self.try_audit(event) {
            eprintln!("could not write the voice audit log: {e}");
        }
    }

    fn try_audit(&self, event: &Event) -> io::Result<()> {
        let mut line = serde_json::to_vec(event).map_err(io::Error::other)?;
        line.push(b'\n');
        // One write of one line, appended: lines from concurrent writers never interleave.
        OpenOptions::new()
            .append(true)
            .create(true)
            .mode(0o600)
            .open(self.root.join(AUDIT))?
            .write_all(&line)
    }
}

/// One line of the audit log.
#[derive(Serialize)]
struct Event {
    time: String,
    event: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    voice: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    consent: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
}

impl Event {
    fn new(event: &'static str) -> Self {
        Self {
            time: utc(now()),
            event,
            voice: None,
            consent: None,
            model: None,
        }
    }

    fn voice(mut self, id: &str) -> Self {
        self.voice = Some(id.to_owned());
        self
    }

    fn consent(mut self, id: &str) -> Self {
        self.consent = Some(id.to_owned());
        self
    }

    fn model(mut self, id: &str) -> Self {
        self.model = Some(id.to_owned());
        self
    }
}

/// `prefix` and 32 random hex digits.
fn new_id(prefix: &str) -> io::Result<String> {
    Ok(format!("{prefix}{}", crate::worker::random_hex(16)?))
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Unix seconds as an RFC 3339 UTC time, `2026-12-20T19:37:00Z`.
fn utc(seconds: u64) -> String {
    // Howard Hinnant's days-to-civil algorithm.
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let (h, m, s) = (rest / 3600, rest / 60 % 60, rest % 60);
    format!("{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{s:02}Z")
}

fn write_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

/// `samples` as 16-bit mono WAV at [`SAMPLE_RATE`].
fn write_wav(path: &Path, samples: &[f32]) -> io::Result<()> {
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(BufWriter::new(file), spec).map_err(io::Error::other)?;
    for &s in samples {
        let s = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer.write_sample(s).map_err(io::Error::other)?;
    }
    writer.finalize().map_err(io::Error::other)
}

/// The samples of a WAV this module wrote, as 16-bit little-endian PCM.
fn read_pcm(path: &Path) -> io::Result<Vec<u8>> {
    let reader =
        hound::WavReader::new(io::BufReader::new(File::open(path)?)).map_err(io::Error::other)?;
    let mut pcm = Vec::with_capacity(reader.len() as usize * 2);
    for sample in reader.into_samples::<i16>() {
        pcm.extend(sample.map_err(io::Error::other)?.to_le_bytes());
    }
    Ok(pcm)
}

fn read_record<T: for<'de> Deserialize<'de>>(path: &Path) -> Option<T> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// The default data directory: macOS's per-user application data, or XDG's elsewhere.
pub fn default_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    if cfg!(target_os = "macos") {
        return home.map(|h| h.join("Library/Application Support/VoxBridge"));
    }
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| home.map(|h| h.join(".local/share")))
        .map(|d| d.join("voxbridge"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh store in a directory of its own, removed on drop.
    struct Store {
        voices: Voices,
    }

    impl Store {
        fn new(name: &str) -> Self {
            let root =
                std::env::temp_dir().join(format!("voxbridge-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            Self {
                voices: Voices::open(&root).unwrap(),
            }
        }
    }

    impl Drop for Store {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(self.voices.root());
        }
    }

    impl std::ops::Deref for Store {
        type Target = Voices;
        fn deref(&self) -> &Voices {
            &self.voices
        }
    }

    /// A second of a quiet tone.
    fn audio() -> Vec<f32> {
        (0..SAMPLE_RATE)
            .map(|i| (i as f32 * 0.05).sin() * 0.25)
            .collect()
    }

    /// Every path under `dir`, relative to it, with its permission bits, sorted.
    fn tree(dir: &Path) -> Vec<(String, u32)> {
        let mut found = Vec::new();
        let mut pending = vec![dir.to_owned()];
        while let Some(at) = pending.pop() {
            for entry in std::fs::read_dir(&at).unwrap() {
                let path = entry.unwrap().path();
                let meta = std::fs::symlink_metadata(&path).unwrap();
                let relative = path.strip_prefix(dir).unwrap().display().to_string();
                found.push((relative, meta.permissions().mode() & 0o777));
                if meta.is_dir() {
                    pending.push(path);
                }
            }
        }
        found.sort();
        found
    }

    fn audit_lines(store: &Voices) -> Vec<serde_json::Value> {
        std::fs::read_to_string(store.root().join(AUDIT))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn a_consent_and_its_voices_live_privately_and_leave_nothing_when_deleted() {
        let store = Store::new("voices-lifecycle");
        let consent = store.create_consent("Asha", "hi-IN", &audio()).unwrap();
        let first = store
            .create_voice("Asha", &consent.id, &audio(), Some(("नमस्ते", "hi")))
            .unwrap();
        let second = store
            .create_voice("Asha, calm", &consent.id, &audio(), None)
            .unwrap();
        let reference = store.reference(&first.id).unwrap();
        assert_eq!(reference.pcm.len(), 2 * SAMPLE_RATE as usize);
        assert_eq!(reference.voice.transcript.as_deref(), Some("नमस्ते"));

        // Directories 0700, files 0600, the store's root included.
        let root_mode = std::fs::metadata(store.root())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(root_mode, 0o700);
        let c = format!("consents/{}", consent.id);
        let (v1, v2) = (
            format!("voices/{}", first.id),
            format!("voices/{}", second.id),
        );
        let expected = |path: String, mode| (path, mode);
        let mut layout = vec![
            expected(AUDIT.to_owned(), 0o600),
            expected(CONSENTS.to_owned(), 0o700),
            expected(c.clone(), 0o700),
            expected(format!("{c}/consent.json"), 0o600),
            expected(format!("{c}/recording.wav"), 0o600),
            expected(VOICES.to_owned(), 0o700),
            expected(v1.clone(), 0o700),
            expected(format!("{v1}/sample.wav"), 0o600),
            expected(format!("{v1}/voice.json"), 0o600),
            expected(v2.clone(), 0o700),
            expected(format!("{v2}/sample.wav"), 0o600),
            expected(format!("{v2}/voice.json"), 0o600),
        ];
        layout.sort();
        assert_eq!(tree(store.root()), layout);

        // A voice goes alone; its consent stays.
        assert!(store.delete_voice(&first.id).unwrap());
        assert!(!store.delete_voice(&first.id).unwrap());
        assert!(matches!(store.reference(&first.id), Err(Refusal::NotFound)));
        assert!(store.consent(&consent.id).is_some());
        assert!(store.reference(&second.id).is_ok());

        // The consent takes every voice made under it, and nothing of the speaker is left.
        assert!(store.delete_consent(&consent.id).unwrap());
        assert!(!store.delete_consent(&consent.id).unwrap());
        assert!(matches!(
            store.reference(&second.id),
            Err(Refusal::NotFound)
        ));
        assert!(store.voices().unwrap().is_empty());
        assert!(store.consents().unwrap().is_empty());
        assert_eq!(
            tree(store.root()),
            [
                (AUDIT.to_owned(), 0o600),
                (CONSENTS.to_owned(), 0o700),
                (VOICES.to_owned(), 0o700),
            ]
        );
    }

    #[test]
    fn the_audit_log_has_a_line_per_event_with_ids_only() {
        let store = Store::new("voices-audit");
        let consent = store.create_consent("Asha", "en", &audio()).unwrap();
        let voice = store
            .create_voice("Asha", &consent.id, &audio(), Some(("Secret words.", "en")))
            .unwrap();
        store.begin_synthesis(&voice.id, "maya2-native").unwrap();
        store.delete_consent(&consent.id).unwrap();
        let lines = audit_lines(&store);
        let events: Vec<_> = lines.iter().map(|l| l["event"].as_str().unwrap()).collect();
        assert_eq!(
            events,
            [
                "consent.created",
                "voice.created",
                "speech.cloned",
                "voice.deleted",
                "consent.deleted"
            ]
        );
        for line in &lines {
            assert_eq!(line["consent"], consent.id.as_str(), "{line}");
            let time = line["time"].as_str().unwrap();
            assert!(time.len() == 20 && time.ends_with('Z'), "{time}");
            let keys: Vec<_> = line.as_object().unwrap().keys().cloned().collect();
            assert!(
                keys.iter()
                    .all(|k| ["time", "event", "voice", "consent", "model"].contains(&k.as_str())),
                "{line}"
            );
        }
        assert_eq!(lines[2]["voice"], voice.id.as_str());
        assert_eq!(lines[2]["model"], "maya2-native");
        let log = std::fs::read_to_string(store.root().join(AUDIT)).unwrap();
        assert!(!log.contains("Asha") && !log.contains("Secret"), "{log}");
    }

    /// Fails if a voice stays usable once its consent is gone or incomplete.
    #[test]
    fn a_voice_whose_consent_is_incomplete_cannot_be_used() {
        let store = Store::new("voices-incomplete");
        let consent = store.create_consent("Asha", "en", &audio()).unwrap();
        let voice = store
            .create_voice("Asha", &consent.id, &audio(), None)
            .unwrap();
        let dir = store.root().join(CONSENTS).join(&consent.id);
        let record = std::fs::read(dir.join("consent.json")).unwrap();
        let recording = std::fs::read(dir.join("recording.wav")).unwrap();
        let restore = || {
            for (file, bytes) in [("consent.json", &record), ("recording.wav", &recording)] {
                let _ = std::fs::remove_file(dir.join(file));
                write_private(&dir.join(file), bytes).unwrap();
            }
        };
        let mut blank = serde_json::from_slice::<serde_json::Value>(&record).unwrap();
        blank["name"] = "".into();
        let mut other = serde_json::from_slice::<serde_json::Value>(&record).unwrap();
        other["id"] = format!("cons_{}", "0".repeat(32)).into();
        let breakages: [(&str, &[u8]); 5] = [
            ("recording.wav", b""),
            ("consent.json", b"{}"),
            ("consent.json", b"not json"),
            ("consent.json", &serde_json::to_vec(&blank).unwrap()),
            ("consent.json", &serde_json::to_vec(&other).unwrap()),
        ];
        for (file, bytes) in breakages {
            std::fs::write(dir.join(file), bytes).unwrap();
            assert!(
                matches!(store.reference(&voice.id), Err(Refusal::NoConsent)),
                "{file} {:?}",
                String::from_utf8_lossy(bytes)
            );
            assert!(store.voices().unwrap().is_empty(), "listed: {file}");
            // Nor can a new voice be made under it.
            assert!(matches!(
                store.create_voice("x", &consent.id, &audio(), None),
                Err(Refusal::NoConsent)
            ));
            restore();
            assert!(store.reference(&voice.id).is_ok());
        }
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(matches!(
            store.reference(&voice.id),
            Err(Refusal::NoConsent)
        ));
    }

    #[test]
    fn ids_that_the_store_did_not_make_are_never_looked_up() {
        let store = Store::new("voices-ids");
        let consent = store.create_consent("Asha", "en", &audio()).unwrap();
        let voice = store
            .create_voice("Asha", &consent.id, &audio(), None)
            .unwrap();
        let digits = voice.id.trim_start_matches("voice_");
        for id in [
            String::new(),
            "voice_".to_owned(),
            format!("../voices/{}", voice.id),
            format!("voices/../voices/{}", voice.id),
            format!("{}/", voice.id),
            format!("{}/../{}", voice.id, voice.id),
            format!("voice_{}", digits.to_uppercase()),
            format!("voice_{}", &digits[1..]),
            format!("voice_{digits}0"),
            format!("voice_{digits}\0"),
            format!("cons_{digits}"),
            format!("{}/../{}", consent.id, consent.id),
            "/etc/passwd".to_owned(),
        ] {
            assert!(
                matches!(store.reference(&id), Err(Refusal::NotFound)),
                "{id:?}"
            );
            assert!(!store.delete_voice(&id).unwrap(), "{id:?}");
            assert!(store.consent(&id).is_none(), "{id:?}");
            assert!(!store.delete_consent(&id).unwrap(), "{id:?}");
            assert!(store.rename_consent(&id, "x").is_err(), "{id:?}");
        }
        assert!(store.reference(&voice.id).is_ok());
        assert!(store.consent(&consent.id).is_some());
        // Ids are the store's own, random each time.
        assert!(voice.id.starts_with("voice_") && digits.len() == 32);
        let again = store.create_consent("Asha", "en", &audio()).unwrap();
        assert_ne!(again.id, consent.id);
    }

    #[test]
    fn an_interrupted_write_or_removal_is_swept_when_the_store_opens() {
        let store = Store::new("voices-sweep");
        for kind in [CONSENTS, VOICES] {
            for left in [".new-voice_x", ".gone-cons_y"] {
                let dir = store.root().join(kind).join(left);
                std::fs::create_dir(&dir).unwrap();
                std::fs::write(dir.join("sample.wav"), b"RIFF").unwrap();
            }
        }
        // A directory the operator made wider is narrowed again.
        std::fs::set_permissions(store.root(), std::fs::Permissions::from_mode(0o755)).unwrap();
        let reopened = Voices::open(store.root()).unwrap();
        assert_eq!(
            tree(reopened.root()),
            [(CONSENTS.to_owned(), 0o700), (VOICES.to_owned(), 0o700)]
        );
        let mode = std::fs::metadata(store.root())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o700);
    }

    #[test]
    fn the_store_holds_a_bounded_number_of_consents() {
        let store = Store::new("voices-full");
        let short = &audio()[..SAMPLE_RATE as usize / 10];
        for _ in 0..MAX_ENTRIES {
            store.create_consent("x", "en", short).unwrap();
        }
        assert!(matches!(
            store.create_consent("x", "en", short),
            Err(Refusal::Full)
        ));
        assert_eq!(store.consents().unwrap().len(), MAX_ENTRIES);
    }

    #[test]
    fn utc_times() {
        assert_eq!(utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc(1_766_259_420), "2025-12-20T19:37:00Z");
    }
}
