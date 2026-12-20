//! Which models are resident. Each starts on its first request, once however many requests
//! ask at the same time or give up waiting, inside a memory budget: to make room, the least
//! recently used models nobody is using are ended first.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use futures_util::FutureExt;
use tokio::sync::watch;
use tokio::task::AbortHandle;

/// A started model the supervisor can end.
pub trait Resident: Clone + Send + Sync + 'static {
    /// False once the model can no longer serve, for example because its process exited.
    fn alive(&self) -> bool;
    /// End the model. Its memory is released by the time this returns.
    fn end(self) -> impl Future<Output = ()> + Send;
}

#[derive(Debug, Clone)]
pub enum StartError {
    /// Starting the model would exceed the budget even after ending every idle model.
    NoRoom {
        needed_mb: u64,
        busy_mb: u64,
        budget_mb: u64,
    },
    /// The start itself failed. The error is for the server log.
    Failed(Arc<anyhow::Error>),
    /// The server is shutting down.
    Closed,
}

impl fmt::Display for StartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoRoom {
                needed_mb,
                busy_mb,
                budget_mb,
            } => write!(
                f,
                "not enough memory: the model needs {needed_mb} MB, models in use hold \
                 {busy_mb} MB, and the budget is {budget_mb} MB"
            ),
            Self::Failed(e) => write!(f, "{e:#}"),
            Self::Closed => write!(f, "the server is shutting down"),
        }
    }
}

type Outcome = Option<Result<(), StartError>>;

enum Phase<T> {
    Idle,
    Starting {
        done: watch::Receiver<Outcome>,
        task: AbortHandle,
    },
    Ready(T),
}

struct Entry<T> {
    footprint_mb: u64,
    phase: Phase<T>,
    /// Requests using the model or waiting for it to start. A model with users is never ended.
    users: usize,
    last_used: Instant,
}

struct State<T> {
    models: HashMap<String, Entry<T>>,
    closed: bool,
}

impl<T: Resident> State<T> {
    /// Memory of the models other than `id` that cannot be ended to make room for it: those in
    /// use and those starting.
    fn busy_mb(&self, id: &str) -> u64 {
        self.models
            .iter()
            .filter(|(other, entry)| {
                *other != id
                    && match &entry.phase {
                        Phase::Idle => false,
                        Phase::Starting { .. } => true,
                        Phase::Ready(value) => entry.users > 0 && value.alive(),
                    }
            })
            .map(|(_, entry)| entry.footprint_mb)
            .sum()
    }
}

type Shared<T> = Arc<Mutex<State<T>>>;

pub struct Supervisor<T> {
    budget_mb: u64,
    state: Shared<T>,
    /// Held through each start, from choosing what to end until the new model is up, so two
    /// starts never count the same free memory.
    // ponytail: one model starts at a time; a slow start (a first download) delays other cold
    // starts, whose requests stop waiting (see the manager) while the starts carry on in turn.
    starting: Arc<tokio::sync::Mutex<()>>,
}

/// A model in use. It is not ended while this lives.
pub struct Lease<T> {
    value: T,
    _user: User<T>,
}

impl<T> std::ops::Deref for Lease<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.value
    }
}

struct User<T> {
    id: String,
    state: Shared<T>,
}

impl<T> Drop for User<T> {
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap();
        let entry = state
            .models
            .get_mut(&self.id)
            .expect("users are of known models");
        entry.users -= 1;
        entry.last_used = Instant::now();
    }
}

impl<T: Resident> Supervisor<T> {
    /// `models` gives each model's id and the memory it takes once started.
    pub fn new(budget_mb: u64, models: impl IntoIterator<Item = (String, u64)>) -> Self {
        let models = models
            .into_iter()
            .map(|(id, footprint_mb)| {
                let entry = Entry {
                    footprint_mb,
                    phase: Phase::Idle,
                    users: 0,
                    last_used: Instant::now(),
                };
                (id, entry)
            })
            .collect();
        Self {
            budget_mb,
            state: Arc::new(Mutex::new(State {
                models,
                closed: false,
            })),
            starting: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    pub fn is_loaded(&self, id: &str) -> bool {
        let state = self.state.lock().unwrap();
        state
            .models
            .get(id)
            .is_some_and(|e| matches!(&e.phase, Phase::Ready(v) if v.alive()))
    }

    /// The model `id`, started with `start` unless it is already running. The start runs on
    /// a task of its own: a caller that gives up waiting neither cancels it nor causes a
    /// second one.
    ///
    /// Panics if `id` was not given to [`Supervisor::new`].
    pub async fn acquire<F, Fut>(&self, id: &str, start: F) -> Result<Lease<T>, StartError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = anyhow::Result<T>> + Send + 'static,
    {
        let (user, mut done) = {
            let mut state = self.state.lock().unwrap();
            if state.closed {
                return Err(StartError::Closed);
            }
            let busy_mb = state.busy_mb(id);
            let entry = state.models.get_mut(id).expect("model is registered");
            // A model that cannot fit beside those in use is refused at once, not after waiting
            // behind other starts. Starting it rechecks, since more may be in use by then.
            let up = matches!(&entry.phase, Phase::Ready(v) if v.alive())
                || matches!(entry.phase, Phase::Starting { .. });
            if !up && entry.footprint_mb + busy_mb > self.budget_mb {
                return Err(StartError::NoRoom {
                    needed_mb: entry.footprint_mb,
                    busy_mb,
                    budget_mb: self.budget_mb,
                });
            }
            // Counted from here on, so the model cannot be ended between starting and use.
            entry.users += 1;
            let user = User {
                id: id.to_owned(),
                state: self.state.clone(),
            };
            if let Phase::Ready(value) = &entry.phase {
                if value.alive() {
                    entry.last_used = Instant::now();
                    let value = value.clone();
                    return Ok(Lease { value, _user: user });
                }
                // It crashed. Reap what is left of it and start afresh.
                let Phase::Ready(dead) = std::mem::replace(&mut entry.phase, Phase::Idle) else {
                    unreachable!()
                };
                eprintln!("`{id}` stopped unexpectedly; starting it again");
                tokio::spawn(dead.end());
            }
            let done = match &entry.phase {
                Phase::Starting { done, .. } => done.clone(),
                _ => self.begin_start(entry, id, start()),
            };
            (user, done)
        };

        let outcome = match done.wait_for(Option::is_some).await {
            Ok(outcome) => outcome.clone().expect("waited for Some"),
            // The start task was aborted, which only shutdown does.
            Err(_) => Err(StartError::Closed),
        };
        outcome?;

        let state = self.state.lock().unwrap();
        match &state.models[id].phase {
            Phase::Ready(value) if value.alive() => Ok(Lease {
                value: value.clone(),
                _user: user,
            }),
            _ => Err(StartError::Failed(Arc::new(anyhow::anyhow!(
                "`{id}` stopped right after it started"
            )))),
        }
    }

    /// Start `id` on a task of its own; the caller holds the state lock.
    fn begin_start(
        &self,
        entry: &mut Entry<T>,
        id: &str,
        start: impl Future<Output = anyhow::Result<T>> + Send + 'static,
    ) -> watch::Receiver<Outcome> {
        let (sender, done) = watch::channel(None);
        let state = self.state.clone();
        let starting = self.starting.clone();
        let budget_mb = self.budget_mb;
        let id = id.to_owned();
        let task = tokio::spawn(async move {
            let result = make_room_and_start(&state, &starting, budget_mb, &id, start).await;
            let mut guard = state.lock().unwrap();
            let closed = guard.closed;
            let entry = guard.models.get_mut(&id).expect("model is registered");
            let outcome = match result {
                Ok(value) if closed => {
                    entry.phase = Phase::Idle;
                    tokio::spawn(value.end());
                    Err(StartError::Closed)
                }
                Ok(value) => {
                    entry.phase = Phase::Ready(value);
                    entry.last_used = Instant::now();
                    Ok(())
                }
                Err(e) => {
                    entry.phase = Phase::Idle;
                    Err(e)
                }
            };
            let _ = sender.send(Some(outcome));
        });
        entry.phase = Phase::Starting {
            done: done.clone(),
            task: task.abort_handle(),
        };
        done
    }

    /// End every model, including those in use and those still starting.
    pub async fn shutdown(&self) {
        let running: Vec<T> = {
            let mut state = self.state.lock().unwrap();
            state.closed = true;
            state
                .models
                .values_mut()
                .filter_map(
                    |entry| match std::mem::replace(&mut entry.phase, Phase::Idle) {
                        Phase::Ready(value) => Some(value),
                        // Dropping a half-started worker kills it.
                        Phase::Starting { task, .. } => {
                            task.abort();
                            None
                        }
                        Phase::Idle => None,
                    },
                )
                .collect()
        };
        futures_util::future::join_all(running.into_iter().map(Resident::end)).await;
    }
}

/// End idle models, least recently used first, until `id` fits the budget; then start it.
async fn make_room_and_start<T: Resident>(
    state: &Shared<T>,
    starting: &tokio::sync::Mutex<()>,
    budget_mb: u64,
    id: &str,
    start: impl Future<Output = anyhow::Result<T>>,
) -> Result<T, StartError> {
    let _one_at_a_time = starting.lock().await;
    let leaving = {
        let mut state = state.lock().unwrap();
        if state.closed {
            return Err(StartError::Closed);
        }
        let needed_mb = state.models[id].footprint_mb;
        let mut leaving = Vec::new();
        let mut used_mb = 0;
        // ponytail: footprints are summed as measured; the core's own memory and a model's
        // growth past its measurement are not counted.
        let mut idle = Vec::new();
        for (other, entry) in &mut state.models {
            let Phase::Ready(value) = &entry.phase else {
                continue;
            };
            if !value.alive() {
                // Crashed: it holds no memory, but what is left of it is reaped.
                let Phase::Ready(dead) = std::mem::replace(&mut entry.phase, Phase::Idle) else {
                    unreachable!()
                };
                eprintln!("`{other}` stopped unexpectedly");
                tokio::spawn(dead.end());
                continue;
            }
            used_mb += entry.footprint_mb;
            if entry.users == 0 {
                idle.push((entry.last_used, other.clone()));
            }
        }
        idle.sort();
        let mut evict = Vec::new();
        for (_, other) in idle {
            if used_mb + needed_mb <= budget_mb {
                break;
            }
            used_mb -= state.models[&other].footprint_mb;
            evict.push(other);
        }
        if used_mb + needed_mb > budget_mb {
            return Err(StartError::NoRoom {
                needed_mb,
                busy_mb: used_mb,
                budget_mb,
            });
        }
        for other in evict {
            let entry = state.models.get_mut(&other).expect("listed above");
            let Phase::Ready(value) = std::mem::replace(&mut entry.phase, Phase::Idle) else {
                unreachable!("only ready models are evicted")
            };
            eprintln!(
                "unloading `{other}` ({} MB) to make room for `{id}` ({needed_mb} MB)",
                entry.footprint_mb
            );
            leaving.push((other, value));
        }
        leaving
    };
    // Their memory must be back before the new model takes its own.
    futures_util::future::join_all(leaving.into_iter().map(|(_, value)| value.end())).await;

    match AssertUnwindSafe(start).catch_unwind().await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(e)) => Err(StartError::Failed(Arc::new(e))),
        Err(_) => Err(StartError::Failed(Arc::new(anyhow::anyhow!(
            "starting `{id}` panicked"
        )))),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    use super::*;

    /// A model that records its starts and ends, with no process behind it.
    #[derive(Clone)]
    struct Fake {
        alive: Arc<AtomicBool>,
        ended: Arc<AtomicBool>,
    }

    impl Resident for Fake {
        fn alive(&self) -> bool {
            self.alive.load(Ordering::SeqCst)
        }
        async fn end(self) {
            self.ended.store(true, Ordering::SeqCst);
        }
    }

    /// Starts fakes, counting starts and keeping every fake it made.
    #[derive(Clone, Default)]
    struct Factory {
        starts: Arc<AtomicUsize>,
        made: Arc<Mutex<Vec<(String, Fake)>>>,
    }

    impl Factory {
        /// A start of `id` that takes `delay`.
        fn start(
            &self,
            id: &str,
            delay: Duration,
        ) -> impl FnOnce() -> std::pin::Pin<Box<dyn Future<Output = anyhow::Result<Fake>> + Send>> + use<>
        {
            let (factory, id) = (self.clone(), id.to_owned());
            move || {
                Box::pin(async move {
                    factory.starts.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(delay).await;
                    let fake = Fake {
                        alive: Arc::new(AtomicBool::new(true)),
                        ended: Arc::new(AtomicBool::new(false)),
                    };
                    factory.made.lock().unwrap().push((id, fake.clone()));
                    Ok(fake)
                })
            }
        }

        fn ended(&self, id: &str) -> Vec<bool> {
            let made = self.made.lock().unwrap();
            made.iter()
                .filter(|(m, _)| m == id)
                .map(|(_, f)| f.ended.load(Ordering::SeqCst))
                .collect()
        }

        fn starts(&self) -> usize {
            self.starts.load(Ordering::SeqCst)
        }
    }

    const QUICK: Duration = Duration::from_millis(1);

    fn supervisor(budget_mb: u64, models: &[(&str, u64)]) -> Supervisor<Fake> {
        Supervisor::new(
            budget_mb,
            models.iter().map(|(id, mb)| (id.to_string(), *mb)),
        )
    }

    #[tokio::test]
    async fn requests_that_give_up_do_not_cause_a_second_start() {
        let supervisor = Arc::new(supervisor(100, &[("a", 10)]));
        let factory = Factory::default();
        for _ in 0..3 {
            let (s, start) = (
                supervisor.clone(),
                factory.start("a", Duration::from_millis(200)),
            );
            let request = tokio::spawn(async move { s.acquire("a", start).await.map(|_| ()) });
            tokio::time::sleep(Duration::from_millis(20)).await;
            request.abort();
        }
        let concurrent = futures_util::future::join_all(
            (0..3).map(|_| supervisor.acquire("a", factory.start("a", QUICK))),
        )
        .await;
        assert!(concurrent.iter().all(Result::is_ok));
        assert!(supervisor.is_loaded("a"));
        assert_eq!(factory.starts(), 1);
    }

    #[tokio::test]
    async fn a_failed_start_can_be_retried() {
        let supervisor = supervisor(100, &[("a", 10)]);
        let failing = || async { anyhow::bail!("no weights") };
        let err = supervisor.acquire("a", failing).await.err().unwrap();
        assert!(matches!(err, StartError::Failed(_)), "{err}");
        assert!(!supervisor.is_loaded("a"));
        let factory = Factory::default();
        assert!(
            supervisor
                .acquire("a", factory.start("a", QUICK))
                .await
                .is_ok()
        );
        assert!(supervisor.is_loaded("a"));
    }

    #[tokio::test]
    async fn the_least_recently_used_idle_model_is_ended_first() {
        let supervisor = supervisor(100, &[("a", 40), ("b", 40), ("c", 40)]);
        let factory = Factory::default();
        drop(
            supervisor
                .acquire("a", factory.start("a", QUICK))
                .await
                .unwrap(),
        );
        drop(
            supervisor
                .acquire("b", factory.start("b", QUICK))
                .await
                .unwrap(),
        );
        // `a` is used again, so `b` is now the least recently used.
        drop(
            supervisor
                .acquire("a", factory.start("a", QUICK))
                .await
                .unwrap(),
        );
        drop(
            supervisor
                .acquire("c", factory.start("c", QUICK))
                .await
                .unwrap(),
        );
        assert_eq!(factory.ended("b"), [true]);
        assert_eq!(factory.ended("a"), [false]);
        assert!(supervisor.is_loaded("a") && supervisor.is_loaded("c"));
        assert!(!supervisor.is_loaded("b"));
    }

    #[tokio::test]
    async fn a_model_in_use_is_never_ended() {
        let supervisor = supervisor(100, &[("a", 60), ("b", 60), ("c", 30)]);
        let factory = Factory::default();
        let in_use = supervisor
            .acquire("a", factory.start("a", QUICK))
            .await
            .unwrap();
        let err = supervisor
            .acquire("b", factory.start("b", QUICK))
            .await
            .err()
            .unwrap();
        assert!(
            matches!(
                err,
                StartError::NoRoom {
                    needed_mb: 60,
                    busy_mb: 60,
                    budget_mb: 100
                }
            ),
            "{err}"
        );
        assert_eq!(factory.ended("a"), [false]);

        // `c` fits beside the busy `a`; once both are idle, `b` evicts the older one (`a`).
        drop(
            supervisor
                .acquire("c", factory.start("c", QUICK))
                .await
                .unwrap(),
        );
        drop(in_use);
        drop(
            supervisor
                .acquire("c", factory.start("c", QUICK))
                .await
                .unwrap(),
        );
        drop(
            supervisor
                .acquire("b", factory.start("b", QUICK))
                .await
                .unwrap(),
        );
        assert_eq!(factory.ended("a"), [true]);
        assert_eq!(factory.ended("c"), [false]);
    }

    #[tokio::test]
    async fn a_model_does_not_start_when_ending_idle_ones_would_not_make_room() {
        let supervisor = supervisor(100, &[("a", 30), ("b", 50), ("c", 60)]);
        let factory = Factory::default();
        let _busy = supervisor
            .acquire("b", factory.start("b", QUICK))
            .await
            .unwrap();
        drop(
            supervisor
                .acquire("a", factory.start("a", QUICK))
                .await
                .unwrap(),
        );
        let err = supervisor.acquire("c", factory.start("c", QUICK)).await;
        assert!(matches!(err, Err(StartError::NoRoom { .. })));
        // Ending `a` alone would not have made room, so it was left running.
        assert_eq!(factory.ended("a"), [false]);
        assert_eq!(factory.starts(), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn a_model_that_cannot_fit_is_refused_without_waiting_behind_another_start() {
        let supervisor = Arc::new(supervisor(100, &[("a", 60), ("b", 60)]));
        let factory = Factory::default();
        let (s, start) = (
            supervisor.clone(),
            factory.start("a", Duration::from_secs(600)),
        );
        let a = tokio::spawn(async move { s.acquire("a", start).await.map(drop) });
        tokio::time::sleep(QUICK).await;
        let asked = tokio::time::Instant::now();
        let err = supervisor
            .acquire("b", factory.start("b", QUICK))
            .await
            .err()
            .unwrap();
        assert!(
            matches!(err, StartError::NoRoom { busy_mb: 60, .. }),
            "{err}"
        );
        assert!(
            asked.elapsed() < Duration::from_secs(1),
            "{:?}",
            asked.elapsed()
        );
        assert_eq!(factory.starts(), 1);
        a.abort();
    }

    #[tokio::test]
    async fn a_crashed_model_is_reaped_and_started_afresh() {
        let supervisor = supervisor(100, &[("a", 10)]);
        let factory = Factory::default();
        drop(
            supervisor
                .acquire("a", factory.start("a", QUICK))
                .await
                .unwrap(),
        );
        factory.made.lock().unwrap()[0]
            .1
            .alive
            .store(false, Ordering::SeqCst);
        assert!(!supervisor.is_loaded("a"));
        drop(
            supervisor
                .acquire("a", factory.start("a", QUICK))
                .await
                .unwrap(),
        );
        assert_eq!(factory.starts(), 2);
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(factory.ended("a"), [true, false]);
    }

    #[tokio::test]
    async fn shutdown_ends_every_model_and_refuses_new_starts() {
        let supervisor = supervisor(100, &[("a", 10), ("b", 10)]);
        let factory = Factory::default();
        let _in_use = supervisor
            .acquire("a", factory.start("a", QUICK))
            .await
            .unwrap();
        drop(
            supervisor
                .acquire("b", factory.start("b", QUICK))
                .await
                .unwrap(),
        );
        supervisor.shutdown().await;
        assert_eq!(factory.ended("a"), [true]);
        assert_eq!(factory.ended("b"), [true]);
        assert!(matches!(
            supervisor.acquire("a", factory.start("a", QUICK)).await,
            Err(StartError::Closed)
        ));
    }
}
