//! The model registry: one TOML manifest per model in a directory, read once at startup.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// The name clients pass as `model`.
    pub id: String,
    /// Hugging Face repository, `owner/name`.
    pub repository: String,
    /// Pinned commit hash in `repository`.
    pub revision: String,
    pub license: License,
    pub class: Class,
    pub tasks: Vec<Task>,
    #[serde(default)]
    pub languages: Vec<String>,
    /// A capability the model lacks is absent, never marked.
    #[serde(default)]
    pub capabilities: BTreeMap<String, Mark>,
    pub backends: Vec<Backend>,
    #[serde(default)]
    pub limits: Vec<String>,
    /// Named voices a text-to-speech model ships with.
    #[serde(default)]
    pub voices: Vec<String>,
    /// Longest audio a speech-to-text model takes at once, in seconds. Longer uploads are cut
    /// at pauses into pieces no longer than this and transcribed piece by piece
    /// (`segment::transcribe`).
    pub max_audio_seconds: Option<f64>,
    /// Samples a second of the `pcm` a text-to-speech model's worker sends: its codec's own rate.
    #[serde(default = "openai_speech_rate")]
    pub sample_rate: u32,
    /// Set by [`Registry::opt_in`]: an experimental model is served only once opted in.
    #[serde(skip)]
    opted_in: bool,
    /// Weights from other repositories the model cannot run without, such as an audio codec.
    #[serde(default)]
    pub requires: Vec<Requirement>,
}

fn openai_speech_rate() -> u32 {
    crate::SPEECH_SAMPLE_RATE
}

/// Weights a model needs from a repository of their own, under a license of their own.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Requirement {
    /// What worker commands call it: `{<name>.repository}` and `{<name>.revision}`.
    pub name: String,
    pub repository: String,
    pub revision: String,
    pub license: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct License {
    pub code: String,
    pub weights: String,
    pub gated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Class {
    Default,
    Experimental,
    Excluded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    Stt,
    Tts,
    Vad,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mark {
    Native,
    Runtime,
    Experimental,
}

/// One platform the model has actually run on.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Backend {
    pub platform: Platform,
    pub runtime: Runtime,
    /// Weights file inside the repository, for a model whisper.cpp runs.
    pub file: Option<String>,
    /// Every file an ONNX Runtime model needs from the repository: graphs, their external
    /// weight files, and data such as vocabularies.
    #[serde(default)]
    pub files: Vec<String>,
    /// How to start a worker process for this model: program and arguments, run from the
    /// directory above the models directory (see [`crate::worker`] for the protocol).
    /// `{repository}` and `{revision}` become the manifest's own fields, `{<name>.repository}`
    /// and `{<name>.revision}` those of the requirement called `<name>`.
    pub command: Option<Vec<String>>,
    pub quantization: Option<String>,
    pub measured: Option<Measured>,
}

/// Where a backend has run. The CPU-only Linux platforms are named by architecture, because a
/// measurement on one says nothing about the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub enum Platform {
    #[serde(rename = "macos-arm64")]
    MacosArm64,
    /// Linux built with the `cuda` feature, on an NVIDIA GPU.
    #[serde(rename = "linux-cuda")]
    LinuxCuda,
    /// Linux on 64-bit ARM, CPU only.
    #[serde(rename = "linux-arm64")]
    LinuxArm64,
    /// Linux on x86-64, CPU only.
    #[serde(rename = "linux-x86_64")]
    LinuxX86_64,
}

impl Platform {
    /// The platform this binary serves on, or `None` for one no manifest can name.
    pub fn current() -> Option<Self> {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            Some(Self::MacosArm64)
        } else if cfg!(all(target_os = "linux", feature = "cuda")) {
            Some(Self::LinuxCuda)
        } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
            Some(Self::LinuxArm64)
        } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            Some(Self::LinuxX86_64)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub enum Runtime {
    #[serde(rename = "whisper.cpp")]
    WhisperCpp,
    /// A process of its own that serves the OpenAI audio API on loopback.
    #[serde(rename = "worker")]
    Worker,
    // ponytail: two ONNX Runtime families, told apart by task: speech-to-text is IndicConformer,
    // voice activity detection is Silero. A second family for one task needs a field naming its
    // adapter.
    #[serde(rename = "onnxruntime")]
    OnnxRuntime,
}

/// Numbers from a run on the backend's platform; each is absent until measured.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Measured {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub footprint_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub real_time_factor: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_to_first_audio_ms: Option<f64>,
}

impl Manifest {
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let manifest: Self = toml::from_str(text)?;
        manifest.validate()?;
        Ok(manifest)
    }

    fn validate(&self) -> anyhow::Result<()> {
        check_pin("", &self.repository, &self.revision)?;
        for (i, requirement) in self.requires.iter().enumerate() {
            check_pin("requires.", &requirement.repository, &requirement.revision)?;
            ensure!(
                !requirement.name.is_empty()
                    && requirement
                        .name
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
                "field `requires.name`: expected lowercase letters, digits and `_`, got `{}`",
                requirement.name
            );
            ensure!(
                self.requires[..i]
                    .iter()
                    .all(|r| r.name != requirement.name),
                "field `requires.name`: `{}` is listed twice",
                requirement.name
            );
            ensure!(
                !requirement.license.is_empty(),
                "field `requires.license`: empty"
            );
        }
        ensure!(!self.tasks.is_empty(), "field `tasks`: empty");
        // A speech request's `voice` starting so names a stored voice; a model's own could never
        // be reached.
        for voice in &self.voices {
            ensure!(
                !voice.to_ascii_lowercase().starts_with("voice_"),
                "field `voices`: `{voice}` starts with `voice_`, which names a stored voice"
            );
        }
        ensure!(
            (8_000..=192_000).contains(&self.sample_rate),
            "field `sample_rate`: expected 8000 to 192000 samples a second, got {}",
            self.sample_rate
        );
        ensure!(!self.backends.is_empty(), "field `backends`: empty");
        // The gateway cuts an upload longer than a speech-to-text model's limit into pieces
        // (`segment::transcribe`); the listing says so through `long_audio`, which clients such as
        // the Lab go by to send audio past the limit.
        ensure!(
            self.max_audio_seconds.is_none()
                || !self.has_task(Task::Stt)
                || self.capabilities.get("long_audio") == Some(&Mark::Runtime),
            "field `capabilities.long_audio`: a speech-to-text model with `max_audio_seconds` has \
             longer uploads cut into pieces by VoxBridge, so must declare `long_audio = \"runtime\"`"
        );
        ensure!(
            self.class != Class::Excluded,
            "field `class`: excluded models are kept out of the registry"
        );
        ensure!(
            !(self.license.gated && self.class == Class::Default),
            "field `class`: a gated model must be `experimental`, not `default`"
        );
        // Joined onto the cache path: a weights file must stay inside the repository's snapshot.
        let inside_repository = |file: &str| {
            !file.is_empty()
                && !file.starts_with(['/', '\\'])
                && file.split(['/', '\\']).all(|c| c != "..")
        };
        for backend in &self.backends {
            ensure!(
                backend.files.is_empty() || backend.runtime == Runtime::OnnxRuntime,
                "field `backends.files`: only an onnxruntime backend lists files"
            );
            match backend.runtime {
                Runtime::WhisperCpp => {
                    ensure!(
                        backend.command.is_none(),
                        "field `backends.command`: a whisper.cpp backend runs in the core"
                    );
                    let file = backend.file.as_deref().unwrap_or_default();
                    ensure!(
                        inside_repository(file),
                        "field `backends.file`: expected a relative path inside the repository, got `{file}`"
                    );
                }
                Runtime::OnnxRuntime => {
                    ensure!(
                        backend.command.is_none() && backend.file.is_none(),
                        "field `backends`: an onnxruntime backend runs in the core and lists `files`"
                    );
                    ensure!(!backend.files.is_empty(), "field `backends.files`: empty");
                    if let Some(file) = backend.files.iter().find(|f| !inside_repository(f)) {
                        bail!(
                            "field `backends.files`: expected relative paths inside the repository, got `{file}`"
                        );
                    }
                }
                Runtime::Worker => {
                    ensure!(
                        backend.file.is_none(),
                        "field `backends.file`: a worker loads its own weights"
                    );
                    let command = backend.command.as_deref().unwrap_or_default();
                    ensure!(
                        !command.is_empty(),
                        "field `backends.command`: a worker needs a command"
                    );
                    // Every placeholder must name something, so none reaches the worker as is.
                    for arg in self.worker_command(command) {
                        ensure!(
                            !arg.contains(['{', '}']),
                            "field `backends.command`: `{arg}` has a placeholder that names nothing \
                             (workers choose their own port, so `{{port}}` is not one)"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// `command` with its placeholders filled in from this manifest.
    pub fn worker_command(&self, command: &[String]) -> Vec<String> {
        command
            .iter()
            .map(|arg| {
                let mut arg = arg
                    .replace("{repository}", &self.repository)
                    .replace("{revision}", &self.revision);
                for r in &self.requires {
                    arg = arg
                        .replace(&format!("{{{}.repository}}", r.name), &r.repository)
                        .replace(&format!("{{{}.revision}}", r.name), &r.revision);
                }
                arg
            })
            .collect()
    }

    pub fn has_task(&self, task: Task) -> bool {
        self.tasks.contains(&task)
    }

    /// Whether a transcription must name its `language`: a speech-to-text model that does not
    /// detect one.
    pub fn requires_language(&self) -> bool {
        self.has_task(Task::Stt) && !self.capabilities.contains_key("language_detection")
    }

    /// The longest audio a speech-to-text model takes here, in seconds: its own limit or the
    /// server's, whichever is lower. `None` for a model that takes no audio.
    pub fn effective_max_audio_seconds(&self) -> Option<f64> {
        let server = f64::from(crate::audio::MAX_AUDIO_SECONDS);
        self.has_task(Task::Stt)
            .then(|| self.max_audio_seconds.map_or(server, |own| own.min(server)))
    }

    /// The backend for the platform this server runs on, if the model has run here and, when
    /// experimental, was opted in.
    pub fn backend_here(&self) -> Option<&Backend> {
        if self.class == Class::Experimental && !self.opted_in {
            return None;
        }
        let here = Platform::current()?;
        self.backends.iter().find(|b| b.platform == here)
    }

    /// Why this server will not serve the model, or `None` when it will.
    pub fn unavailable_here(&self) -> Option<String> {
        if self.backend_here().is_some() {
            None
        } else if self.class == Class::Experimental && !self.opted_in {
            Some(format!(
                "`{}` is experimental; start the server with `--experimental {}` to use it",
                self.id, self.id
            ))
        } else {
            Some("the model has not been run on this server's platform".to_owned())
        }
    }

    /// The voice named `name`, in the manifest's spelling. Names match without regard to case.
    pub fn voice(&self, name: &str) -> Option<&str> {
        self.voices
            .iter()
            .find(|v| v.eq_ignore_ascii_case(name))
            .map(String::as_str)
    }
}

/// A Hugging Face repository and revision, as `field` prefixes name them in errors.
fn check_pin(field: &str, repository: &str, revision: &str) -> anyhow::Result<()> {
    // Both parts become cache directory names, so neither may climb out of the cache.
    let part_ok = |part: &str| {
        !part.is_empty()
            && part != "."
            && part != ".."
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    ensure!(
        matches!(repository.split_once('/'), Some((owner, name)) if part_ok(owner) && part_ok(name)),
        "field `{field}repository`: expected `owner/name` of letters, digits, `.`, `_` and `-`, got `{repository}`"
    );
    ensure!(
        revision.len() == 40
            && revision
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "field `{field}revision`: expected a 40-character commit hash, got `{revision}`"
    );
    Ok(())
}

impl Backend {
    /// Memory the model takes once loaded, as measured; 0 when not measured yet.
    pub fn footprint_mb(&self) -> u64 {
        self.measured
            .as_ref()
            .and_then(|m| m.footprint_mb)
            .map_or(0, |mb| mb.ceil() as u64)
    }
}

pub struct Registry {
    models: BTreeMap<String, Manifest>,
}

impl Registry {
    /// Read every `*.toml` in `dir`. A malformed manifest fails the whole load, naming its file.
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        let mut paths = std::fs::read_dir(dir)
            .with_context(|| format!("reading models directory {}", dir.display()))?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<Result<Vec<_>, _>>()?;
        paths.retain(|p| p.extension().is_some_and(|e| e == "toml"));
        paths.sort();

        let mut models = BTreeMap::new();
        for path in paths {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            let manifest = Manifest::parse(&text)
                .with_context(|| format!("invalid manifest {}", path.display()))?;
            if models.contains_key(&manifest.id) {
                bail!(
                    "invalid manifest {}: field `id`: `{}` is already defined",
                    path.display(),
                    manifest.id
                );
            }
            models.insert(manifest.id.clone(), manifest);
        }
        Ok(Self { models })
    }

    pub fn get(&self, id: &str) -> Option<&Manifest> {
        self.models.get(id)
    }

    /// Serve the experimental models `ids`, which the user asked for by name.
    pub fn opt_in(&mut self, ids: &[String]) -> anyhow::Result<()> {
        for id in ids {
            let manifest = self
                .models
                .get_mut(id)
                .with_context(|| format!("--experimental {id}: no such model"))?;
            ensure!(
                manifest.class == Class::Experimental,
                "--experimental {id}: the model is not experimental and needs no opt-in"
            );
            manifest.opted_in = true;
        }
        Ok(())
    }

    /// Manifests in id order.
    pub fn iter(&self) -> impl Iterator<Item = &Manifest> {
        self.models.values()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID: &str = r#"
        id = "whisper-tiny"
        repository = "ggerganov/whisper.cpp"
        revision = "5359861c739e955e79d9a303bcbc70fb988958b1"
        class = "default"
        tasks = ["stt"]
        languages = ["en", "hi"]
        license = { code = "MIT", weights = "MIT", gated = false }

        [capabilities]
        segment_timestamps = "native"

        [[backends]]
        platform = "macos-arm64"
        runtime = "whisper.cpp"
        file = "ggml-tiny.bin"
    "#;

    #[test]
    fn parses_a_manifest() {
        let m = Manifest::parse(VALID).unwrap();
        assert_eq!(m.id, "whisper-tiny");
        assert!(m.has_task(Task::Stt));
        assert_eq!(m.capabilities["segment_timestamps"], Mark::Native);
        assert_eq!(m.backends[0].runtime, Runtime::WhisperCpp);
        assert_eq!(m.backends[0].file.as_deref(), Some("ggml-tiny.bin"));
        assert!(m.backends[0].measured.is_none());
    }

    #[test]
    fn rejects_a_branch_name_as_revision() {
        let text = VALID.replace("5359861c739e955e79d9a303bcbc70fb988958b1", "main");
        let err = Manifest::parse(&text).unwrap_err().to_string();
        assert!(err.contains("`revision`"), "{err}");
    }

    #[test]
    fn rejects_a_file_outside_the_repository() {
        for file in [
            "../../../../../.zshrc",
            "/etc/passwd",
            "\\\\server\\x",
            "a/../../b",
            "",
        ] {
            let text = VALID.replace("\"ggml-tiny.bin\"", &format!("{file:?}"));
            let err = Manifest::parse(&text).unwrap_err().to_string();
            assert!(err.contains("`backends.file`"), "{file}: {err}");
        }
    }

    #[test]
    fn rejects_a_repository_that_is_not_owner_and_name() {
        for repository in ["../..", "a/..", "./b", "a/b/c", "a", "a/b c", "a/"] {
            let text = VALID.replace("ggerganov/whisper.cpp", repository);
            let err = Manifest::parse(&text).unwrap_err().to_string();
            assert!(err.contains("`repository`"), "{repository}: {err}");
        }
    }

    #[test]
    fn rejects_a_gated_default_model() {
        let text = VALID.replace("gated = false", "gated = true");
        let err = Manifest::parse(&text).unwrap_err().to_string();
        assert!(err.contains("`class`"), "{err}");
        let text = text.replace("class = \"default\"", "class = \"experimental\"");
        assert!(Manifest::parse(&text).is_ok());
    }

    #[test]
    fn serves_only_the_backend_for_this_platform() {
        for platform in ["macos-arm64", "linux-cuda", "linux-arm64", "linux-x86_64"] {
            let m = Manifest::parse(&VALID.replace("macos-arm64", platform)).unwrap();
            let runs_here = Some(m.backends[0].platform) == Platform::current();
            assert_eq!(m.backend_here().is_some(), runs_here, "{platform}");
        }
    }

    #[test]
    fn rejects_an_unknown_mark() {
        let text = VALID.replace(r#"= "native""#, r#"= "probably""#);
        let err = Manifest::parse(&text).unwrap_err().to_string();
        assert!(err.contains("probably"), "{err}");
    }

    #[test]
    fn rejects_a_malformed_manifest_naming_file_and_field() {
        let dir = std::env::temp_dir().join(format!("voxbridge-registry-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let text = VALID.replace("tasks = [\"stt\"]", "");
        std::fs::write(dir.join("broken.toml"), text).unwrap();

        let err = format!("{:#}", Registry::load(&dir).err().unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(err.contains("broken.toml"), "{err}");
        assert!(err.contains("`tasks`"), "{err}");
    }

    #[test]
    fn the_repository_manifests_load() {
        let registry = Registry::load(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("models")
                .as_path(),
        )
        .unwrap();
        assert!(registry.get("whisper-tiny").is_some());
        assert!(registry.get("whisper-large-v3-turbo").is_some());
        let conformer = registry.get("indic-conformer-600m").unwrap();
        assert_eq!(conformer.backends[0].runtime, Runtime::OnnxRuntime);
        assert!(!conformer.capabilities.contains_key("language_detection"));
        assert_eq!(conformer.capabilities["turn_detection"], Mark::Runtime);
        // Long uploads are cut into pieces for a model with a limit, and only for one.
        assert_eq!(conformer.capabilities["long_audio"], Mark::Runtime);
        for whisper in ["whisper-tiny", "whisper-large-v3-turbo"] {
            assert_eq!(registry.get(whisper).unwrap().max_audio_seconds, None);
        }
        let vad = registry.get("silero-vad").unwrap();
        assert!(vad.has_task(Task::Vad));
        assert_eq!(vad.backends[0].files, ["onnx/model.onnx"]);
        let maya = registry.get("maya2-native").unwrap();
        assert!(maya.has_task(Task::Tts));
        assert_eq!(maya.voice("ahana"), Some("Ahana"));
        assert_eq!(maya.backends[0].runtime, Runtime::Worker);
        assert_eq!(maya.requires[0].name, "codec");
        assert_eq!(maya.requires[0].license, "CC-BY-4.0");
        assert_eq!(maya.capabilities["voice_cloning"], Mark::Native);
        assert_eq!(maya.requires[1].name, "speaker_encoder");
        let parler = registry.get("indic-parler-tts").unwrap();
        assert_eq!(parler.class, Class::Experimental);
        assert_eq!(parler.sample_rate, 44_100);
        assert_eq!(parler.capabilities["instructions"], Mark::Native);
        assert_eq!(parler.requires[0].name, "description_tokenizer");
        assert!(!parler.capabilities.contains_key("voice_cloning"));
    }

    #[test]
    fn rejects_a_voice_named_like_a_stored_one() {
        for name in ["voice_1", "Voice_Asha", "VOICE_x"] {
            let text = WORKER.replace("[\"Ahana\"]", &format!("[\"Ahana\", \"{name}\"]"));
            let err = Manifest::parse(&text).unwrap_err().to_string();
            assert!(err.contains("`voices`"), "{name}: {err}");
        }
        let text = WORKER.replace("[\"Ahana\"]", "[\"Ahana\", \"voicey\"]");
        assert!(Manifest::parse(&text).is_ok());
    }

    #[test]
    fn rejects_a_sample_rate_out_of_range() {
        for rate in ["0", "7999", "192001"] {
            let text = WORKER.replace(
                "tasks = [\"tts\"]",
                &format!("tasks = [\"tts\"]\nsample_rate = {rate}"),
            );
            let err = Manifest::parse(&text).unwrap_err().to_string();
            assert!(err.contains("`sample_rate`"), "{rate}: {err}");
        }
        let text = WORKER.replace(
            "tasks = [\"tts\"]",
            "tasks = [\"tts\"]\nsample_rate = 44100",
        );
        assert_eq!(Manifest::parse(&text).unwrap().sample_rate, 44_100);
    }

    const WORKER: &str = r#"
        id = "speaker"
        repository = "owner/speaker"
        revision = "5359861c739e955e79d9a303bcbc70fb988958b1"
        class = "default"
        tasks = ["tts"]
        voices = ["Ahana"]
        license = { code = "MIT", weights = "MIT", gated = false }

        [[requires]]
        name = "codec"
        repository = "owner/codec"
        revision = "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289"
        license = "CC-BY-4.0"

        [[backends]]
        platform = "macos-arm64"
        runtime = "worker"
        command = ["python3", "worker.py", "--model={repository}@{revision}", "--codec", "{codec.repository}", "{codec.revision}"]
        measured = { footprint_mb = 5949.5 }
    "#;

    #[test]
    fn parses_a_worker_backend() {
        let m = Manifest::parse(WORKER).unwrap();
        assert_eq!(m.backends[0].runtime, Runtime::Worker);
        assert_eq!(m.backends[0].footprint_mb(), 5950);
        assert_eq!(m.sample_rate, crate::SPEECH_SAMPLE_RATE);
        assert_eq!(m.voice("AHANA"), Some("Ahana"));
        assert_eq!(m.voice("alloy"), None);
        assert_eq!(m.requires[0].license, "CC-BY-4.0");
        assert_eq!(
            m.worker_command(m.backends[0].command.as_ref().unwrap()),
            [
                "python3",
                "worker.py",
                "--model=owner/speaker@5359861c739e955e79d9a303bcbc70fb988958b1",
                "--codec",
                "owner/codec",
                "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289",
            ]
        );
    }

    #[test]
    fn a_worker_needs_a_command_with_known_placeholders_and_no_file() {
        let command = r#"command = ["python3", "worker.py", "--model={repository}@{revision}", "--codec", "{codec.repository}", "{codec.revision}"]"#;
        for (from, to) in [
            (command, ""),
            (command, "command = []"),
            // The worker chooses its port; a manifest that still names one is out of date.
            (r#""worker.py""#, r#""worker.py", "--port", "{port}""#),
            (r#""{codec.revision}""#, r#""{vocoder.revision}""#),
            (
                "runtime = \"worker\"",
                "runtime = \"worker\"\nfile = \"x.bin\"",
            ),
        ] {
            let text = WORKER.replace(from, to);
            assert_ne!(text, WORKER);
            let err = Manifest::parse(&text).unwrap_err().to_string();
            assert!(err.contains("`backends."), "{to}: {err}");
        }
        let native = VALID.replace(
            "file = \"ggml-tiny.bin\"",
            "file = \"ggml-tiny.bin\"\ncommand = [\"x\"]",
        );
        let err = Manifest::parse(&native).unwrap_err().to_string();
        assert!(err.contains("`backends.command`"), "{err}");
    }

    const ONNX: &str = r#"
        id = "conformer"
        repository = "owner/conformer"
        revision = "5359861c739e955e79d9a303bcbc70fb988958b1"
        class = "experimental"
        tasks = ["stt"]
        languages = ["hi"]
        max_audio_seconds = 60
        license = { code = "MIT", weights = "MIT", gated = true }
        capabilities = { long_audio = "runtime" }

        [[backends]]
        platform = "macos-arm64"
        runtime = "onnxruntime"
        files = ["assets/encoder.onnx", "assets/layers.0.weight"]
    "#;

    #[test]
    fn parses_an_onnxruntime_backend() {
        let m = Manifest::parse(ONNX).unwrap();
        assert_eq!(m.backends[0].runtime, Runtime::OnnxRuntime);
        assert_eq!(m.backends[0].files.len(), 2);
        assert_eq!(m.max_audio_seconds, Some(60.0));
        assert_eq!(m.effective_max_audio_seconds(), Some(60.0));
        assert!(m.requires_language());
        // A limit means longer uploads are cut, which the listing must say.
        let unmarked = ONNX.replace("capabilities = { long_audio = \"runtime\" }", "");
        let err = Manifest::parse(&unmarked).unwrap_err().to_string();
        assert!(err.contains("`capabilities.long_audio`"), "{err}");
    }

    #[test]
    fn states_what_a_transcription_needs() {
        let detects = VALID.replace(
            "segment_timestamps = \"native\"",
            "segment_timestamps = \"native\"\nlanguage_detection = \"native\"",
        );
        let whisper = Manifest::parse(&detects).unwrap();
        assert!(!whisper.requires_language());
        // No limit of its own: the server's 30 minutes.
        assert_eq!(whisper.effective_max_audio_seconds(), Some(1800.0));
        let over =
            Manifest::parse(&ONNX.replace("max_audio_seconds = 60", "max_audio_seconds = 7200"))
                .unwrap();
        assert_eq!(over.effective_max_audio_seconds(), Some(1800.0));
        // Speech models take no audio and no language.
        let speaker = Manifest::parse(WORKER).unwrap();
        assert!(!speaker.requires_language());
        assert_eq!(speaker.effective_max_audio_seconds(), None);
    }

    #[test]
    fn rejects_onnxruntime_files_outside_the_repository() {
        for file in [
            "../../../../../.zshrc",
            "/etc/passwd",
            "\\\\server\\x",
            "a/../../b",
            "",
        ] {
            let text = ONNX.replace("\"assets/layers.0.weight\"", &format!("{file:?}"));
            let err = Manifest::parse(&text).unwrap_err().to_string();
            assert!(err.contains("`backends.files`"), "{file}: {err}");
        }
        let none = ONNX.replace(
            r#"files = ["assets/encoder.onnx", "assets/layers.0.weight"]"#,
            "",
        );
        assert!(Manifest::parse(&none).is_err());
        let both = ONNX.replace(
            "runtime = \"onnxruntime\"",
            "runtime = \"onnxruntime\"\nfile = \"x\"",
        );
        assert!(Manifest::parse(&both).is_err());
        let whisper = VALID.replace(
            "file = \"ggml-tiny.bin\"",
            "file = \"ggml-tiny.bin\"\nfiles = [\"x\"]",
        );
        let err = Manifest::parse(&whisper).unwrap_err().to_string();
        assert!(err.contains("`backends.files`"), "{err}");
    }

    #[test]
    fn an_experimental_model_is_served_only_once_opted_in() {
        let dir = std::env::temp_dir().join(format!("voxbridge-optin-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("conformer.toml"), ONNX).unwrap();
        std::fs::write(dir.join("whisper.toml"), VALID).unwrap();
        let mut registry = Registry::load(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        let here = Platform::current() == Some(Platform::MacosArm64);
        let conformer = registry.get("conformer").unwrap();
        assert!(conformer.backend_here().is_none());
        let reason = conformer.unavailable_here().unwrap();
        assert!(reason.contains("--experimental conformer"), "{reason}");

        for wrong in ["nope", "whisper-tiny"] {
            assert!(registry.opt_in(&[wrong.to_owned()]).is_err(), "{wrong}");
        }
        registry.opt_in(&["conformer".to_owned()]).unwrap();
        let conformer = registry.get("conformer").unwrap();
        assert_eq!(conformer.backend_here().is_some(), here);
        assert_eq!(conformer.unavailable_here().is_none(), here);
    }

    #[test]
    fn rejects_a_requirement_that_is_not_pinned_or_named() {
        for (from, to) in [
            ("2bfc9ae6e89079a5cc7ed2a68436010d91a3d289", "main"),
            ("owner/codec", "../codec"),
            ("name = \"codec\"", "name = \"Codec!\""),
            ("license = \"CC-BY-4.0\"", "license = \"\""),
        ] {
            let text = WORKER.replace(from, to);
            assert_ne!(text, WORKER);
            let err = Manifest::parse(&text).unwrap_err().to_string();
            assert!(err.contains("`requires."), "{to}: {err}");
        }
    }
}
