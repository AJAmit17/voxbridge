//! Test support: registries of stand-in workers (`python/workers/standin.py`, standard library
//! Python only) that follow the worker protocol with no model behind them.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::registry::{Platform, Registry};

/// Held by tests that run speech encoders, so a test can count the ones it caused.
pub static ENCODERS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

pub const SCRIPT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/python/workers/standin.py");

/// A directory holding one manifest per stand-in model; removed on drop.
pub struct Standins {
    pub dir: PathBuf,
}

impl Standins {
    /// Text-to-speech models `(id, footprint_mb, extra stand-in arguments)`, each with the
    /// voices `Tone`, `fail` and `reject` (the stand-in answers the last two with errors).
    pub fn new(name: &str, models: &[(&str, u64, &[&str])]) -> (Self, Registry) {
        Self::with_fields(name, models, "")
    }

    /// As [`Standins::new`], with `fields`, top-level TOML, added to every manifest.
    pub fn with_fields(
        name: &str,
        models: &[(&str, u64, &[&str])],
        fields: &str,
    ) -> (Self, Registry) {
        let dir = std::env::temp_dir().join(format!("voxbridge-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("models")).unwrap();
        let platform = serde_json::to_value(Platform::current().expect("a supported platform"))
            .unwrap()
            .as_str()
            .unwrap()
            .to_owned();
        for (id, footprint_mb, extra) in models {
            let pids = dir.join(format!("{id}.pids"));
            let mut command = vec![
                "python3".to_owned(),
                SCRIPT.to_owned(),
                "--pid-file".to_owned(),
                pids.display().to_string(),
            ];
            command.extend(extra.iter().map(|a| a.to_string()));
            let manifest = format!(
                r#"
                id = "{id}"
                repository = "test/standin"
                revision = "0000000000000000000000000000000000000000"
                class = "default"
                tasks = ["tts"]
                languages = ["en"]
                voices = ["Tone", "fail", "reject"]
                license = {{ code = "MIT", weights = "MIT", gated = false }}
                {fields}

                [[backends]]
                platform = "{platform}"
                runtime = "worker"
                command = {command:?}
                measured = {{ footprint_mb = {footprint_mb} }}
                "#
            );
            std::fs::write(dir.join("models").join(format!("{id}.toml")), manifest).unwrap();
        }
        let registry = Registry::load(&dir.join("models")).unwrap();
        (Self { dir }, registry)
    }

    /// `[worker, its child]` process ids of every start of `id`, in order.
    pub fn pids(&self, id: &str) -> Vec<[u32; 2]> {
        pids(&self.dir.join(format!("{id}.pids")))
    }

    /// How each start and synthesis of `id` went, one line each (see the stand-in).
    pub fn events(&self, id: &str) -> String {
        events(&self.dir.join(format!("{id}.pids")))
    }
}

impl Drop for Standins {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub fn pids(file: &Path) -> Vec<[u32; 2]> {
    std::fs::read_to_string(file)
        .unwrap_or_default()
        .lines()
        .map(|line| {
            let mut ids = line.split(' ').map(|p| p.parse().unwrap());
            [ids.next().unwrap(), ids.next().unwrap()]
        })
        .collect()
}

/// The events file the stand-in keeps beside `pid_file`.
pub fn events_file(pid_file: &Path) -> PathBuf {
    PathBuf::from(format!("{}.events", pid_file.display()))
}

pub fn events(pid_file: &Path) -> String {
    std::fs::read_to_string(events_file(pid_file)).unwrap_or_default()
}

/// True if `pid` exists, as a live process or an unreaped one.
pub fn process_exists(pid: u32) -> bool {
    // SAFETY: signal 0 only checks that the process exists.
    unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
}

/// Whether every process in `pids` is gone within two seconds. A process whose parent was
/// killed is reaped by init, which takes a moment.
pub fn gone(pids: &[u32]) -> bool {
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        if !pids.iter().any(|&p| process_exists(p)) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}
