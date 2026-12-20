//! Loaded models: each is loaded on its first request and kept for later ones.

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex};

use anyhow::{Context, anyhow};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};

use crate::registry::{Registry, Runtime, Task};
use crate::stt::SpeechToText;
use crate::weights;
use crate::whisper::Whisper;

/// Requests one model works on at once; more wait their turn. Two, so one long file does
/// not stall every other request, while memory stays at two decoded files and two
/// inference states per model.
const CONCURRENT_REQUESTS: usize = 2;

pub struct ModelManager {
    registry: Registry,
    /// Speech-to-text models that have a backend on this platform.
    speech_to_text: HashMap<String, Slot>,
}

struct Slot {
    model: LoadOnce<Arc<dyn SpeechToText>>,
    turns: Arc<Semaphore>,
}

impl ModelManager {
    pub fn new(registry: Registry) -> Self {
        let speech_to_text = registry
            .iter()
            .filter(|m| m.has_task(Task::Stt) && m.backend_here().is_some())
            .map(|m| {
                let slot = Slot {
                    model: LoadOnce::default(),
                    turns: Arc::new(Semaphore::new(CONCURRENT_REQUESTS)),
                };
                (m.id.clone(), slot)
            })
            .collect();
        Self {
            registry,
            speech_to_text,
        }
    }

    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    pub fn is_loaded(&self, id: &str) -> bool {
        self.speech_to_text
            .get(id)
            .is_some_and(|slot| slot.model.is_ready())
    }

    /// The speech-to-text model `id`, loaded if needed, and a turn to use it: hold the
    /// permit for as long as the work for this request runs.
    pub async fn speech_to_text(
        &self,
        id: &str,
    ) -> anyhow::Result<(Arc<dyn SpeechToText>, OwnedSemaphorePermit)> {
        let slot = self
            .speech_to_text
            .get(id)
            .with_context(|| format!("`{id}` is not a speech-to-text model on this platform"))?;
        let manifest = self.registry.get(id).expect("slots come from the registry");
        let backend = manifest.backend_here().expect("slots have a backend here");
        let (repository, revision, file, runtime) = (
            manifest.repository.clone(),
            manifest.revision.clone(),
            backend.file.clone(),
            backend.runtime,
        );
        let turn = slot.turns.clone().acquire_owned().await?;
        let model = slot
            .model
            .get_or_load(|| async move {
                let path = weights::fetch(&repository, &revision, &file).await?;
                match runtime {
                    Runtime::WhisperCpp => {
                        let model = tokio::task::spawn_blocking(move || {
                            Whisper::new(&path.to_string_lossy())
                                .with_context(|| format!("loading {}", path.display()))
                        })
                        .await??;
                        Ok(Arc::new(model) as Arc<dyn SpeechToText>)
                    }
                }
            })
            .await?;
        Ok((model, turn))
    }
}

type Shared<T> = Option<Result<T, Arc<anyhow::Error>>>;

enum LoadState<T> {
    Idle,
    Loading(watch::Receiver<Shared<T>>),
    Ready(T),
}

/// A value loaded once, by a task of its own: a caller that gives up waiting neither
/// cancels the load nor causes a second one. A failed load leaves it empty for a retry.
pub struct LoadOnce<T> {
    state: Arc<Mutex<LoadState<T>>>,
}

impl<T> Default for LoadOnce<T> {
    fn default() -> Self {
        Self {
            state: Arc::new(Mutex::new(LoadState::Idle)),
        }
    }
}

impl<T: Clone + Send + Sync + 'static> LoadOnce<T> {
    pub fn is_ready(&self) -> bool {
        matches!(*self.state.lock().unwrap(), LoadState::Ready(_))
    }

    /// The value, starting `load` on a task of its own if no load is running.
    pub async fn get_or_load<F, Fut>(&self, load: F) -> anyhow::Result<T>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = anyhow::Result<T>> + Send + 'static,
    {
        let mut receiver = {
            let mut state = self.state.lock().unwrap();
            match &*state {
                LoadState::Ready(value) => return Ok(value.clone()),
                LoadState::Loading(receiver) => receiver.clone(),
                LoadState::Idle => {
                    let (sender, receiver) = watch::channel(None);
                    *state = LoadState::Loading(receiver.clone());
                    let shared = self.state.clone();
                    // The load runs on its own task so a panic in it still reaches the
                    // waiters as an error and resets the state.
                    let load = tokio::spawn(load());
                    tokio::spawn(async move {
                        let result = match load.await {
                            Ok(result) => result.map_err(Arc::new),
                            Err(e) => Err(Arc::new(anyhow!("loading failed: {e}"))),
                        };
                        *shared.lock().unwrap() = match &result {
                            Ok(value) => LoadState::Ready(value.clone()),
                            Err(_) => LoadState::Idle,
                        };
                        let _ = sender.send(Some(result));
                    });
                    receiver
                }
            }
        };
        let done = receiver
            .wait_for(Option::is_some)
            .await
            .map_err(|_| anyhow!("loading ended without a result"))?;
        match done.as_ref().expect("waited for Some") {
            Ok(value) => Ok(value.clone()),
            Err(e) => Err(anyhow!("{e:#}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;

    /// A loader that counts its runs and takes 200 ms; it fails while `failures` lasts.
    fn counting(
        loads: Arc<AtomicUsize>,
        failures: usize,
    ) -> impl FnOnce() -> std::pin::Pin<Box<dyn Future<Output = anyhow::Result<u32>> + Send>> {
        move || {
            Box::pin(async move {
                let run = loads.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(200)).await;
                if run < failures {
                    anyhow::bail!("load {run} failed");
                }
                Ok(7)
            })
        }
    }

    #[tokio::test]
    async fn requests_that_give_up_do_not_cause_a_second_load() {
        let once = Arc::new(LoadOnce::default());
        let loads = Arc::new(AtomicUsize::new(0));
        for _ in 0..3 {
            let (once, load) = (once.clone(), counting(loads.clone(), 0));
            let request = tokio::spawn(async move { once.get_or_load(load).await });
            tokio::time::sleep(Duration::from_millis(20)).await;
            request.abort();
        }
        assert_eq!(
            once.get_or_load(counting(loads.clone(), 0)).await.unwrap(),
            7
        );
        assert_eq!(
            once.get_or_load(counting(loads.clone(), 0)).await.unwrap(),
            7
        );
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(once.is_ready());
    }

    #[tokio::test]
    async fn a_failed_load_can_be_retried() {
        let once = LoadOnce::default();
        let loads = Arc::new(AtomicUsize::new(0));
        assert!(once.get_or_load(counting(loads.clone(), 1)).await.is_err());
        assert!(!once.is_ready());
        assert_eq!(
            once.get_or_load(counting(loads.clone(), 1)).await.unwrap(),
            7
        );
        assert_eq!(loads.load(Ordering::SeqCst), 2);
    }
}
