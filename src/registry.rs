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
    /// Weights file inside the repository, for a model the core runs itself.
    pub file: Option<String>,
    /// How to start a worker process for this model: program and arguments, run from the
    /// directory above the models directory. `{port}` becomes the loopback port the worker
    /// must listen on, `{repository}` and `{revision}` the manifest's own fields.
    pub command: Option<Vec<String>>,
    pub quantization: Option<String>,
    pub measured: Option<Measured>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Platform {
    MacosArm64,
    LinuxCuda,
    LinuxCpu,
}

impl Platform {
    /// The platform this binary serves on, or `None` for one no manifest can name.
    pub fn current() -> Option<Self> {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            Some(Self::MacosArm64)
        } else if cfg!(all(target_os = "linux", feature = "cuda")) {
            Some(Self::LinuxCuda)
        } else if cfg!(target_os = "linux") {
            Some(Self::LinuxCpu)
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
}

/// Numbers from a run on the backend's platform; each is absent until measured.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Measured {
    pub footprint_mb: Option<f64>,
    pub real_time_factor: Option<f64>,
    pub time_to_first_audio_ms: Option<f64>,
}

impl Manifest {
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        let manifest: Self = toml::from_str(text)?;
        manifest.validate()?;
        Ok(manifest)
    }

    fn validate(&self) -> anyhow::Result<()> {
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
            matches!(self.repository.split_once('/'), Some((owner, name)) if part_ok(owner) && part_ok(name)),
            "field `repository`: expected `owner/name` of letters, digits, `.`, `_` and `-`, got `{}`",
            self.repository
        );
        ensure!(
            self.revision.len() == 40
                && self
                    .revision
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "field `revision`: expected a 40-character commit hash, got `{}`",
            self.revision
        );
        ensure!(!self.tasks.is_empty(), "field `tasks`: empty");
        ensure!(!self.backends.is_empty(), "field `backends`: empty");
        ensure!(
            self.class != Class::Excluded,
            "field `class`: excluded models are kept out of the registry"
        );
        ensure!(
            !(self.license.gated && self.class == Class::Default),
            "field `class`: a gated model must be `experimental`, not `default`"
        );
        for backend in &self.backends {
            match backend.runtime {
                Runtime::WhisperCpp => {
                    ensure!(
                        backend.command.is_none(),
                        "field `backends.command`: a whisper.cpp backend runs in the core"
                    );
                    // Joined onto the cache path: it must stay inside the repository's snapshot.
                    let file = backend.file.as_deref().unwrap_or_default();
                    ensure!(
                        !file.is_empty()
                            && !file.starts_with(['/', '\\'])
                            && file.split(['/', '\\']).all(|c| c != ".."),
                        "field `backends.file`: expected a relative path inside the repository, got `{file}`"
                    );
                }
                Runtime::Worker => {
                    ensure!(
                        backend.file.is_none(),
                        "field `backends.file`: a worker loads its own weights"
                    );
                    ensure!(
                        backend
                            .command
                            .as_ref()
                            .is_some_and(|c| c.iter().any(|a| a.contains("{port}"))),
                        "field `backends.command`: a worker needs a command that takes `{{port}}`"
                    );
                }
            }
        }
        Ok(())
    }

    pub fn has_task(&self, task: Task) -> bool {
        self.tasks.contains(&task)
    }

    /// The backend for the platform this server runs on, if the model has run here.
    pub fn backend_here(&self) -> Option<&Backend> {
        let here = Platform::current()?;
        self.backends.iter().find(|b| b.platform == here)
    }

    /// The voice named `name`, in the manifest's spelling. Names match without regard to case.
    pub fn voice(&self, name: &str) -> Option<&str> {
        self.voices
            .iter()
            .find(|v| v.eq_ignore_ascii_case(name))
            .map(String::as_str)
    }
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
        for platform in ["macos-arm64", "linux-cuda", "linux-cpu"] {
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
        let maya = registry.get("maya2-native").unwrap();
        assert!(maya.has_task(Task::Tts));
        assert_eq!(maya.voice("ahana"), Some("Ahana"));
        assert_eq!(maya.backends[0].runtime, Runtime::Worker);
    }

    const WORKER: &str = r#"
        id = "speaker"
        repository = "owner/speaker"
        revision = "5359861c739e955e79d9a303bcbc70fb988958b1"
        class = "default"
        tasks = ["tts"]
        voices = ["Ahana"]
        license = { code = "MIT", weights = "MIT", gated = false }

        [[backends]]
        platform = "macos-arm64"
        runtime = "worker"
        command = ["python3", "worker.py", "--port", "{port}"]
        measured = { footprint_mb = 5949.5 }
    "#;

    #[test]
    fn parses_a_worker_backend() {
        let m = Manifest::parse(WORKER).unwrap();
        assert_eq!(m.backends[0].runtime, Runtime::Worker);
        assert_eq!(m.backends[0].footprint_mb(), 5950);
        assert_eq!(m.voice("AHANA"), Some("Ahana"));
        assert_eq!(m.voice("alloy"), None);
    }

    #[test]
    fn a_worker_needs_a_command_with_a_port_and_no_file() {
        for (from, to) in [
            (
                r#"command = ["python3", "worker.py", "--port", "{port}"]"#,
                "",
            ),
            (r#""--port", "{port}""#, r#""--port", "8000""#),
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
            "file = \"ggml-tiny.bin\"\ncommand = [\"{port}\"]",
        );
        let err = Manifest::parse(&native).unwrap_err().to_string();
        assert!(err.contains("`backends.command`"), "{err}");
    }
}
