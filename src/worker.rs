//! One worker process: a model server the core starts on loopback, waits for, and ends.
//!
//! The launch protocol: the core runs the manifest's command in a process group of its own,
//! with `{port}` replaced by a free loopback port. The worker listens there once its model has
//! loaded, answers `GET /health` with 200, and serves `POST /v1/audio/speech` (see
//! [`crate::adapter`]). Its standard input is a pipe the core never writes to: when it reads end
//! of file, the core is gone and the worker exits. SIGTERM ends it.

use std::net::TcpListener;
use std::path::Path;
use std::process::{ExitStatus, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::process::{Child, ChildStdin, Command};

use crate::adapter::WorkerAdapter;

/// How long a worker has to exit after SIGTERM before it is killed.
const TERM_GRACE: Duration = Duration::from_secs(if cfg!(test) { 1 } else { 5 });

pub struct Worker {
    id: String,
    adapter: WorkerAdapter,
    /// `None` once ended.
    process: Mutex<Option<Child>>,
    /// The worker's process group: the worker and anything it started, such as `uv`'s child.
    group: libc::pid_t,
    /// Never written. When the core exits, however it exits, the worker reads end of file.
    _lifeline: ChildStdin,
}

impl Worker {
    /// Start `command` from `dir` and wait until it is healthy. A worker that exits or is not
    /// healthy within `timeout` is ended and its error returned.
    pub async fn start(
        id: &str,
        command: &[String],
        dir: &Path,
        timeout: Duration,
    ) -> anyhow::Result<Self> {
        // ponytail: the port is free when chosen but not held; if another process takes it first
        // the worker fails to bind and exits, and the next request starts a fresh one.
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        let args: Vec<String> = command
            .iter()
            .map(|a| a.replace("{port}", &port.to_string()))
            .collect();
        let (program, args) = args.split_first().context("empty worker command")?;
        let mut child = Command::new(program)
            .args(args)
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // Its own group: a terminal's Ctrl+C reaches only the core, which ends the worker
            // itself, and signalling the group reaches the worker's own children.
            .process_group(0)
            .spawn()
            .with_context(|| format!("starting worker `{program}` for `{id}`"))?;
        let group = child.id().context("worker exited at once")? as libc::pid_t;
        forward_log(id, child.stdout.take().expect("stdout is piped"));
        forward_log(id, child.stderr.take().expect("stderr is piped"));
        let lifeline = child.stdin.take().expect("stdin is piped");
        let worker = Self {
            id: id.to_owned(),
            adapter: WorkerAdapter::new(format!("http://127.0.0.1:{port}")),
            process: Mutex::new(Some(child)),
            group,
            _lifeline: lifeline,
        };
        eprintln!("[{id}] worker started: process {group}, port {port}");
        match worker.wait_until_healthy(timeout).await {
            Ok(()) => {
                eprintln!("[{id}] worker healthy");
                Ok(worker)
            }
            Err(e) => {
                worker.end().await;
                Err(e)
            }
        }
    }

    pub fn adapter(&self) -> &WorkerAdapter {
        &self.adapter
    }

    /// Process id of the worker, the leader of its process group.
    pub fn pid(&self) -> u32 {
        self.group as u32
    }

    fn exit_status(&self) -> Option<ExitStatus> {
        let mut process = self.process.lock().unwrap();
        match process.as_mut() {
            Some(child) => child.try_wait().ok().flatten(),
            None => None,
        }
    }

    /// False once the worker has exited or been ended.
    pub fn alive(&self) -> bool {
        let mut process = self.process.lock().unwrap();
        process
            .as_mut()
            .is_some_and(|child| matches!(child.try_wait(), Ok(None)))
    }

    async fn wait_until_healthy(&self, timeout: Duration) -> anyhow::Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = self.exit_status() {
                bail!("worker for `{}` exited while starting: {status}", self.id);
            }
            if self.adapter.healthy().await {
                return Ok(());
            }
            if Instant::now() >= deadline {
                bail!("worker for `{}` not healthy after {timeout:?}", self.id);
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Ask the worker's process group to exit, kill it after [`TERM_GRACE`], and reap it.
    /// Returns once every process in the group is gone.
    pub async fn end(&self) {
        let Some(mut child) = self.process.lock().unwrap().take() else {
            return;
        };
        let id = &self.id;
        signal_group(self.group, libc::SIGTERM);
        let deadline = Instant::now() + TERM_GRACE;
        let mut status = None;
        while Instant::now() < deadline {
            if status.is_none() {
                status = child.try_wait().ok().flatten();
            }
            if let Some(status) = status
                && !group_exists(self.group)
            {
                eprintln!("[{id}] worker ended ({status})");
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        eprintln!("[{id}] worker still running {TERM_GRACE:?} after SIGTERM; killing it");
        signal_group(self.group, libc::SIGKILL);
        let _ = child.wait().await;
        // The group's other members are now dying; their parent or init reaps them.
        while group_exists(self.group) && Instant::now() < deadline + TERM_GRACE {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        eprintln!("[{id}] worker killed");
    }
}

impl Drop for Worker {
    /// Last resort for a worker dropped without [`Worker::end`], such as one abandoned while
    /// starting at shutdown: kill the group at once. Tokio reaps the leader in the background.
    fn drop(&mut self) {
        if self.process.get_mut().unwrap().take().is_some() && group_exists(self.group) {
            signal_group(self.group, libc::SIGKILL);
        }
    }
}

fn signal_group(group: libc::pid_t, signal: libc::c_int) {
    // Never 0 or 1: those would signal the core's own group or every process.
    assert!(group > 1, "not a worker's process group: {group}");
    // SAFETY: `killpg` has no memory-safety preconditions.
    unsafe {
        libc::killpg(group, signal);
    }
}

/// Whether any process is left in `group`.
fn group_exists(group: libc::pid_t) -> bool {
    // SAFETY: signal 0 checks for existence and permission without sending anything.
    unsafe { libc::killpg(group, 0) == 0 }
}

/// Copy each line `pipe` gives to the server's log, prefixed with the model id.
fn forward_log(id: &str, pipe: impl AsyncRead + Unpin + Send + 'static) {
    let id = id.to_owned();
    tokio::spawn(async move {
        let mut reader = BufReader::new(pipe);
        let mut line = Vec::new();
        loop {
            line.clear();
            match reader.read_until(b'\n', &mut line).await {
                Ok(0) | Err(_) => break,
                Ok(_) => eprintln!("[{id}] {}", String::from_utf8_lossy(&line).trim_end()),
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::Speech;
    use crate::standin::{self, SCRIPT, gone};

    fn pid_file(name: &str) -> std::path::PathBuf {
        let file = std::env::temp_dir().join(format!("voxbridge-{name}-{}", std::process::id()));
        let _ = std::fs::remove_file(&file);
        file
    }

    fn command(pid_file: &Path, extra: &[&str]) -> Vec<String> {
        let mut command: Vec<String> = ["python3", SCRIPT, "--port", "{port}", "--pid-file"]
            .map(str::to_owned)
            .into();
        command.push(pid_file.display().to_string());
        command.extend(extra.iter().map(|a| a.to_string()));
        command
    }

    fn speech(voice: &str) -> Speech<'_> {
        Speech {
            model: "standin",
            input: "hello",
            voice,
            language: Some("en"),
        }
    }

    const STARTUP: Duration = Duration::from_secs(10);

    #[tokio::test]
    async fn a_worker_streams_speech_then_ends_with_its_children() {
        let file = pid_file("worker-serve");
        let worker = Worker::start("standin", &command(&file, &[]), Path::new("."), STARTUP)
            .await
            .unwrap();
        assert!(worker.alive());
        let audio = worker.adapter().speech(&speech("Tone")).await.unwrap();
        // One second of 24 kHz 16-bit audio.
        assert_eq!(audio.bytes().await.unwrap().len(), 48_000);
        let err = worker.adapter().speech(&speech("fail")).await.unwrap_err();
        assert!(format!("{err:#}").contains("500"), "{err:#}");

        let [pid, child] = standin::pids(&file)[0];
        assert_eq!(worker.pid(), pid);
        worker.end().await;
        std::fs::remove_file(&file).unwrap();
        assert!(!worker.alive());
        assert!(
            gone(&[pid, child]),
            "worker {pid} or its child {child} outlived end()"
        );
    }

    #[tokio::test]
    async fn a_worker_that_ignores_sigterm_is_killed_and_reaped() {
        let file = pid_file("worker-stubborn");
        let worker = Worker::start(
            "standin",
            &command(&file, &["--ignore-term"]),
            Path::new("."),
            STARTUP,
        )
        .await
        .unwrap();
        let started = Instant::now();
        let ended = tokio::time::timeout(TERM_GRACE * 5, worker.end()).await;
        assert!(ended.is_ok(), "end() did not return");
        assert!(started.elapsed() >= TERM_GRACE, "{:?}", started.elapsed());
        let [pid, child] = standin::pids(&file)[0];
        std::fs::remove_file(&file).unwrap();
        assert!(
            gone(&[pid, child]),
            "worker {pid} or its child {child} survived"
        );
    }

    #[tokio::test]
    async fn a_worker_that_never_becomes_healthy_is_ended() {
        let file = pid_file("worker-unhealthy");
        let err = Worker::start(
            "standin",
            &command(&file, &["--unhealthy"]),
            Path::new("."),
            Duration::from_secs(1),
        )
        .await
        .err()
        .unwrap();
        assert!(err.to_string().contains("not healthy"), "{err:#}");
        let [pid, child] = standin::pids(&file)[0];
        std::fs::remove_file(&file).unwrap();
        assert!(
            gone(&[pid, child]),
            "worker {pid} or its child {child} survived"
        );
    }

    #[tokio::test]
    async fn a_worker_that_exits_while_starting_is_an_error() {
        let command = ["sh", "-c", "exit 3", "{port}"].map(str::to_owned);
        let started = Instant::now();
        let err = Worker::start("quitter", &command, Path::new("."), STARTUP)
            .await
            .err()
            .unwrap();
        assert!(err.to_string().contains("exited while starting"), "{err:#}");
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[tokio::test]
    async fn a_worker_dropped_while_starting_is_killed() {
        let file = pid_file("worker-dropped");
        let command = command(&file, &["--slow-start", "30"]);
        let start = Worker::start("standin", &command, Path::new("."), STARTUP);
        assert!(
            tokio::time::timeout(Duration::from_secs(1), start)
                .await
                .is_err()
        );
        let [pid, child] = standin::pids(&file)[0];
        std::fs::remove_file(&file).unwrap();
        assert!(
            gone(&[pid, child]),
            "worker {pid} or its child {child} survived"
        );
    }
}
