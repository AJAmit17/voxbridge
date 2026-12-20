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
    /// Weights file inside the repository.
    pub file: String,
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
            // Joined onto the cache path: it must stay inside the repository's snapshot.
            let file = &backend.file;
            ensure!(
                !file.is_empty()
                    && !file.starts_with(['/', '\\'])
                    && file.split(['/', '\\']).all(|c| c != ".."),
                "field `backends.file`: expected a relative path inside the repository, got `{file}`"
            );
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
        assert_eq!(m.backends[0].file, "ggml-tiny.bin");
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
    }
}
