//! Models in use: each starts on its first request, in the core or as a worker process, and
//! stays until the memory budget needs its room or the server stops.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::adapter::WorkerAdapter;
use crate::indic_conformer::IndicConformer;
use crate::registry::{Registry, Runtime, Task};
use crate::stt::SpeechToText;
use crate::supervisor::{Lease, Resident, StartError, Supervisor};
use crate::vad::{Detector, Silero};
use crate::weights;
use crate::whisper::Whisper;
use crate::worker::Worker;

/// Requests a speech-to-text model works on at once; more wait their turn. Two, so one long
/// file does not stall every other request, while memory stays at two decoded files and two
/// inference states per model.
const CONCURRENT_TRANSCRIPTIONS: usize = 2;

/// Utterances a worker generates at once. One: a second generation on the same GPU only slows
/// the first.
const CONCURRENT_SYNTHESES: usize = 1;

/// The longest a request waits for its model to start and then for its turn, together, before
/// it is told to try again. A start carries on without it.
const WAIT: Duration = Duration::from_secs(if cfg!(test) { 3 } else { 120 });

/// How long a worker has to load its model and answer its health check. Generous, because a
/// worker downloads its weights on first use.
const WORKER_STARTUP: Duration = Duration::from_secs(15 * 60);

pub struct ModelManager {
    registry: Registry,
    residents: Supervisor<Loaded>,
    /// Per model with a backend here: how many requests may use it at once.
    turns: HashMap<String, Arc<Semaphore>>,
    /// Where worker commands run from: the directory above the models directory.
    worker_dir: PathBuf,
}

/// A model that is up: inside the core, or as a worker process.
#[derive(Clone)]
pub enum Loaded {
    SpeechToText(Arc<dyn SpeechToText>),
    Worker(Arc<Worker>),
}

impl Resident for Loaded {
    fn alive(&self) -> bool {
        match self {
            Self::SpeechToText(_) => true,
            Self::Worker(worker) => worker.alive(),
        }
    }

    async fn end(self) {
        match self {
            // Ended only when no request holds it, so this is the last reference: dropping it
            // frees the weights.
            Self::SpeechToText(model) => drop(model),
            Self::Worker(worker) => worker.end().await,
        }
    }
}

/// Why a model could not be used.
#[derive(Debug)]
pub enum UseError {
    /// Every turn stayed taken until [`WAIT`] ran out.
    Busy,
    /// The model was still starting when [`WAIT`] ran out. The start goes on.
    Starting,
    Start(StartError),
}

/// A turn at a model and a hold on it: while this lives the model is not ended.
pub struct InUse {
    _turn: OwnedSemaphorePermit,
    _lease: Lease<Loaded>,
    loading: Duration,
}

impl InUse {
    /// How long the request waited for its model to be loaded: none when it was in memory
    /// already, all of it when this request started it, the rest when another request had.
    /// Waiting for a turn at a loaded model is not counted.
    pub fn loading(&self) -> Duration {
        self.loading
    }
}

impl ModelManager {
    /// `budget_mb` bounds the summed measured footprint of the models that are up at once.
    pub fn new(registry: Registry, budget_mb: u64, worker_dir: PathBuf) -> Self {
        let here: Vec<_> = registry
            .iter()
            .filter_map(|m| Some((m, m.backend_here()?)))
            .collect();
        for (manifest, backend) in &here {
            if backend.footprint_mb() == 0 {
                eprintln!(
                    "warning: `{}` has no measured footprint here; the memory budget counts it as 0 MB",
                    manifest.id
                );
            }
        }
        let residents = Supervisor::new(
            budget_mb,
            here.iter()
                .map(|(m, backend)| (m.id.clone(), backend.footprint_mb())),
        );
        let turns = here
            .iter()
            .map(|(m, backend)| {
                let turns = match backend.runtime {
                    Runtime::WhisperCpp | Runtime::OnnxRuntime => CONCURRENT_TRANSCRIPTIONS,
                    Runtime::Worker => CONCURRENT_SYNTHESES,
                };
                (m.id.clone(), Arc::new(Semaphore::new(turns)))
            })
            .collect();
        Self {
            registry,
            residents,
            turns,
            worker_dir,
        }
    }

    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    pub fn is_loaded(&self, id: &str) -> bool {
        self.turns.contains_key(id) && self.residents.is_loaded(id)
    }

    /// A fresh voice activity detector, for one live session or one upload: the first model
    /// with the `vad` task and a backend here.
    pub async fn detector(&self) -> anyhow::Result<Box<dyn Detector>> {
        let (manifest, backend) = self
            .registry
            .iter()
            .filter(|m| m.has_task(Task::Vad))
            .find_map(|m| Some((m, m.backend_here()?)))
            .context("no voice activity detector has a backend on this platform")?;
        let dir =
            weights::fetch_all(&manifest.repository, &manifest.revision, &backend.files).await?;
        let path = dir.join(&backend.files[0]);
        // ponytail: each user loads its own copy (about 2 MB of weights); a shared session
        // pool would save memory past a few dozen at once.
        tokio::task::spawn_blocking(move || {
            let silero = Silero::new(&crate::onnx_environment()?, &path)
                .with_context(|| format!("loading {}", path.display()))?;
            Ok(Box::new(silero) as Box<dyn Detector>)
        })
        .await?
    }

    /// The speech-to-text model `id`, loaded if needed. Hold the [`InUse`] for as long as the
    /// work for this request runs.
    pub async fn speech_to_text(
        &self,
        id: &str,
    ) -> Result<(Arc<dyn SpeechToText>, InUse), UseError> {
        let in_use = self.use_model(id, Task::Stt).await?;
        match &*in_use._lease {
            Loaded::SpeechToText(model) => Ok((model.clone(), in_use)),
            Loaded::Worker(_) => Err(not_supported(id, "a speech-to-text worker")),
        }
    }

    /// The worker for text-to-speech model `id`, started if needed. Hold the [`InUse`] until
    /// the audio has been sent.
    pub async fn text_to_speech(&self, id: &str) -> Result<(WorkerAdapter, InUse), UseError> {
        let in_use = self.use_model(id, Task::Tts).await?;
        match &*in_use._lease {
            Loaded::Worker(worker) => Ok((worker.adapter().clone(), in_use)),
            Loaded::SpeechToText(_) => Err(not_supported(id, "a native text-to-speech model")),
        }
    }

    async fn use_model(&self, id: &str, task: Task) -> Result<InUse, UseError> {
        let manifest = self.registry.get(id).filter(|m| m.has_task(task));
        let (Some(manifest), Some(turns)) = (manifest, self.turns.get(id)) else {
            return Err(not_supported(id, "a model without a backend here"));
        };
        let backend = manifest
            .backend_here()
            .expect("turns exist only with a backend");
        let deadline = tokio::time::Instant::now() + WAIT;

        let (repository, revision, id) = (
            manifest.repository.clone(),
            manifest.revision.clone(),
            id.to_owned(),
        );
        let lease = async {
            match backend.runtime {
                Runtime::WhisperCpp => {
                    let file = backend
                        .file
                        .clone()
                        .expect("validated: whisper.cpp has a file");
                    self.residents
                        .acquire(&id, move || async move {
                            let path = weights::fetch(&repository, &revision, &file).await?;
                            let model = tokio::task::spawn_blocking(move || {
                                Whisper::new(&path.to_string_lossy())
                                    .with_context(|| format!("loading {}", path.display()))
                            })
                            .await??;
                            Ok(Loaded::SpeechToText(Arc::new(model)))
                        })
                        .await
                }
                Runtime::OnnxRuntime => {
                    let files = backend.files.clone();
                    self.residents
                        .acquire(&id, move || async move {
                            let dir = weights::fetch_all(&repository, &revision, &files).await?;
                            let model =
                                tokio::task::spawn_blocking(move || IndicConformer::new(&dir))
                                    .await??;
                            Ok(Loaded::SpeechToText(Arc::new(model)))
                        })
                        .await
                }
                Runtime::Worker => {
                    let command =
                        manifest.worker_command(backend.command.as_deref().unwrap_or_default());
                    let dir = self.worker_dir.clone();
                    let model = id.clone();
                    self.residents
                        .acquire(&id, move || async move {
                            let worker =
                                Worker::start(&model, &command, &dir, WORKER_STARTUP).await?;
                            Ok(Loaded::Worker(Arc::new(worker)))
                        })
                        .await
                }
            }
        };
        let asked = tokio::time::Instant::now();
        let lease = tokio::time::timeout_at(deadline, lease)
            .await
            .map_err(|_| UseError::Starting)?
            .map_err(UseError::Start)?;
        let loading = asked.elapsed();
        let turn = tokio::time::timeout_at(deadline, turns.clone().acquire_owned())
            .await
            .map_err(|_| UseError::Busy)?
            .expect("semaphores are never closed");
        Ok(InUse {
            _turn: turn,
            _lease: lease,
            loading,
        })
    }

    /// End every model, workers included. Called once, as the server stops.
    pub async fn shutdown(&self) {
        self.residents.shutdown().await;
    }
}

/// The gateway validates before asking, so this is an internal inconsistency.
fn not_supported(id: &str, what: &str) -> UseError {
    UseError::Start(StartError::Failed(Arc::new(anyhow::anyhow!(
        "`{id}` was asked for but is {what}"
    ))))
}

/// The supervisor's guarantees with real worker processes: stand-ins that need no model.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::standin::{Standins, gone, process_exists};

    fn manager(standins: &Standins, registry: Registry, budget_mb: u64) -> ModelManager {
        ModelManager::new(registry, budget_mb, standins.dir.clone())
    }

    fn all(pids: &[[u32; 2]]) -> Vec<u32> {
        pids.iter().flatten().copied().collect()
    }

    #[tokio::test]
    async fn requests_that_give_up_start_one_worker() {
        let (standins, registry) = Standins::new("abandon", &[("a", 10, &["--slow-start", "0.5"])]);
        let models = Arc::new(manager(&standins, registry, 100));
        for _ in 0..3 {
            let m = models.clone();
            let request = tokio::spawn(async move { m.text_to_speech("a").await.map(|_| ()) });
            tokio::time::sleep(Duration::from_millis(100)).await;
            request.abort();
        }
        // Two more at once, each letting go when served: one turn at a time.
        let both = futures_util::future::join(
            async { models.text_to_speech("a").await.map(drop) },
            async {
                tokio::time::sleep(Duration::from_millis(50)).await;
                models.text_to_speech("a").await.map(drop)
            },
        )
        .await;
        assert!(both.0.is_ok() && both.1.is_ok());
        assert_eq!(standins.pids("a").len(), 1, "{:?}", standins.pids("a"));
        models.shutdown().await;
    }

    #[tokio::test]
    async fn the_least_recently_used_idle_worker_is_ended_to_make_room() {
        let (standins, registry) =
            Standins::new("lru", &[("a", 40, &[]), ("b", 40, &[]), ("c", 40, &[])]);
        let models = manager(&standins, registry, 100);
        for id in ["a", "b", "a", "c"] {
            drop(models.text_to_speech(id).await.unwrap());
        }
        assert!(gone(&all(&standins.pids("b"))), "b was not ended");
        assert!(all(&standins.pids("a")).into_iter().all(process_exists));
        assert!(models.is_loaded("a") && models.is_loaded("c") && !models.is_loaded("b"));
        models.shutdown().await;
    }

    #[tokio::test]
    async fn a_worker_in_use_is_never_ended() {
        let (standins, registry) = Standins::new("busy", &[("a", 60, &[]), ("b", 60, &[])]);
        let models = manager(&standins, registry, 100);
        let in_use = models.text_to_speech("a").await.unwrap();
        let err = models.text_to_speech("b").await.err().unwrap();
        assert!(
            matches!(err, UseError::Start(StartError::NoRoom { .. })),
            "{err:?}"
        );
        assert!(all(&standins.pids("a")).into_iter().all(process_exists));
        assert!(standins.pids("b").is_empty());

        drop(in_use);
        drop(models.text_to_speech("b").await.unwrap());
        assert!(gone(&all(&standins.pids("a"))), "a was not ended once idle");
        models.shutdown().await;
    }

    #[tokio::test]
    async fn a_crashed_worker_is_reaped_and_the_next_request_starts_a_fresh_one() {
        let (standins, registry) = Standins::new("crash", &[("a", 10, &[])]);
        let models = manager(&standins, registry, 100);
        drop(models.text_to_speech("a").await.unwrap());
        let [pid, child] = standins.pids("a")[0];
        // SAFETY: `kill` has no memory-safety preconditions.
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while models.is_loaded("a") {
            assert!(
                std::time::Instant::now() < deadline,
                "the crash was not noticed"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // Noticing it reaped nothing: the leader's id stays reserved for ending its group.
        assert!(
            process_exists(pid),
            "the crashed worker {pid} was reaped early"
        );

        let (worker, _in_use) = models.text_to_speech("a").await.unwrap();
        assert!(worker.healthy().await);
        assert_eq!(standins.pids("a").len(), 2);
        // The crashed worker's child is in its process group and is ended with it.
        assert!(gone(&[pid, child]), "{pid} or {child} outlived the crash");
        models.shutdown().await;
    }

    /// A request waits a bounded time for a cold start, and so does one for another model
    /// queued behind it; both starts carry on without them.
    #[tokio::test]
    async fn a_slow_start_answers_still_starting_and_carries_on() {
        let (standins, registry) =
            Standins::new("cold", &[("a", 10, &["--slow-start", "5"]), ("b", 10, &[])]);
        let models = manager(&standins, registry, 100);
        let asked = std::time::Instant::now();
        let (a, b) = futures_util::future::join(models.text_to_speech("a"), async {
            tokio::time::sleep(Duration::from_millis(200)).await;
            models.text_to_speech("b").await
        })
        .await;
        assert!(matches!(a, Err(UseError::Starting)), "{:?}", a.err());
        assert!(matches!(b, Err(UseError::Starting)), "{:?}", b.err());
        assert!(
            asked.elapsed() < WAIT + Duration::from_secs(1),
            "{:?}",
            asked.elapsed()
        );

        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while !(models.is_loaded("a") && models.is_loaded("b")) {
            assert!(
                std::time::Instant::now() < deadline,
                "the starts did not carry on"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        drop(models.text_to_speech("a").await.unwrap());
        assert_eq!(standins.pids("a").len(), 1);
        assert_eq!(standins.pids("b").len(), 1);
        models.shutdown().await;
    }

    #[tokio::test]
    async fn a_use_reports_how_long_it_waited_for_loading() {
        let (standins, registry) = Standins::new("loading", &[("a", 10, &["--slow-start", "1"])]);
        let models = manager(&standins, registry, 100);
        let (_, cold) = models.text_to_speech("a").await.unwrap();
        assert!(
            cold.loading() >= Duration::from_secs(1),
            "{:?}",
            cold.loading()
        );
        drop(cold);
        let (_, warm) = models.text_to_speech("a").await.unwrap();
        assert!(
            warm.loading() < Duration::from_millis(50),
            "{:?}",
            warm.loading()
        );
        drop(warm);
        models.shutdown().await;
    }

    #[tokio::test]
    async fn shutdown_ends_every_worker_even_one_in_use() {
        let (standins, registry) = Standins::new("shutdown", &[("a", 10, &[]), ("b", 10, &[])]);
        let models = manager(&standins, registry, 100);
        let _in_use = models.text_to_speech("a").await.unwrap();
        drop(models.text_to_speech("b").await.unwrap());
        models.shutdown().await;
        let pids = [all(&standins.pids("a")), all(&standins.pids("b"))].concat();
        assert_eq!(pids.len(), 4);
        assert!(gone(&pids), "a worker outlived shutdown");
    }
}
