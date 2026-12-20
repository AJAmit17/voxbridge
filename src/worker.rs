//! One worker process: a model server the core starts on loopback, waits for, and ends.
//!
//! The launch protocol, whose worker side is `python/workers/protocol.py`: the core runs the
//! manifest's command in a process group of its own and writes a fresh random secret as one
//! line to the worker's standard input. It never writes again: when the worker reads end of
//! file, the core is gone and the worker exits. Once its model has loaded, the worker listens on
//! a loopback port of the system's choosing and reports it on standard output as the line
//! `voxbridge-worker-port <port>`; everything else it prints goes to the server log. Every
//! request the core sends, the health check included, carries the secret as a bearer token, and
//! the worker refuses any request without it. So another local process can neither pose as the
//! worker (no port is named before the worker holds it) nor call it. The worker answers
//! `GET /health` with 200 and serves `POST /v1/audio/speech` (see [`crate::adapter`]). SIGTERM
//! ends it.

use std::io::Read;
use std::path::Path;
use std::process::Stdio;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, bail};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::oneshot;

use crate::adapter::WorkerAdapter;

/// How long a worker has to exit after SIGTERM before it is killed.
const TERM_GRACE: Duration = Duration::from_secs(if cfg!(test) { 1 } else { 5 });

/// What a worker prints, followed by the port number, once it listens.
const PORT_REPORT: &str = "voxbridge-worker-port ";

pub struct Worker {
    adapter: WorkerAdapter,
    process: Process,
}

/// A worker's process group, led by the process the core started.
struct Process {
    id: String,
    /// The leader, until it has been reaped. While it is unreaped, its process id, which is
    /// also the group's id, cannot be reused, so a signal to the group reaches only this
    /// worker's processes. Every signal is sent with this lock held and the leader in it, and
    /// [`Drop`] finds the leader here if [`Process::end`] did not finish.
    leader: Mutex<Option<Child>>,
    group: libc::pid_t,
    /// Never written after the secret. When the core exits, however it exits, the worker reads
    /// end of file.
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
        let secret = random_hex(32).context("reading random bytes for a worker's secret")?;
        let (program, args) = command.split_first().context("empty worker command")?;
        let mut command = Command::new(program);
        command
            .args(args)
            .current_dir(dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // Its own group: a terminal's Ctrl+C reaches only the core, which ends the worker
            // itself, and signalling the group reaches the worker's own children.
            .process_group(0);
        // Hugging Face's Xet downloads stall on some networks where plain HTTPS works. A value
        // the server was started with wins.
        if std::env::var_os("HF_HUB_DISABLE_XET").is_none() {
            command.env("HF_HUB_DISABLE_XET", "1");
        }
        let mut child = command
            .spawn()
            .with_context(|| format!("starting worker `{program}` for `{id}`"))?;
        let group = child.id().context("worker exited at once")? as libc::pid_t;
        let (report, port) = oneshot::channel();
        forward_output(
            id,
            child.stdout.take().expect("stdout is piped"),
            Some(report),
        );
        forward_output(id, child.stderr.take().expect("stderr is piped"), None);
        let mut lifeline = child.stdin.take().expect("stdin is piped");
        // A worker that already exited cannot read it; waiting below reports that.
        let _ = lifeline.write_all(format!("{secret}\n").as_bytes()).await;
        let process = Process {
            id: id.to_owned(),
            leader: Mutex::new(Some(child)),
            group,
            _lifeline: lifeline,
        };
        eprintln!("[{id}] worker started: process {group}");
        match process.wait_until_ready(port, &secret, timeout).await {
            Ok(adapter) => {
                eprintln!("[{id}] worker healthy");
                Ok(Self { adapter, process })
            }
            Err(e) => {
                process.end().await;
                Err(e)
            }
        }
    }

    pub fn adapter(&self) -> &WorkerAdapter {
        &self.adapter
    }

    /// Process id of the worker, the leader of its process group.
    pub fn pid(&self) -> u32 {
        self.process.group as u32
    }

    /// False once the worker has exited or been ended.
    pub fn alive(&self) -> bool {
        !self.process.exited()
    }

    /// Ask the worker's process group to exit, kill what is left of it after [`TERM_GRACE`],
    /// and reap it. Returns once every process in the group is gone. If this is dropped before
    /// it finishes, dropping the worker kills the group.
    pub async fn end(&self) {
        self.process.end().await;
    }
}

impl Process {
    /// Wait for the worker to report its port, then to answer its health check.
    async fn wait_until_ready(
        &self,
        mut port: oneshot::Receiver<u16>,
        secret: &str,
        timeout: Duration,
    ) -> anyhow::Result<WorkerAdapter> {
        let id = &self.id;
        let deadline = Instant::now() + timeout;
        let mut adapter = None;
        loop {
            if self.exited() {
                bail!("worker for `{id}` exited while starting");
            }
            match &adapter {
                None => {
                    if let Ok(port) = port.try_recv() {
                        eprintln!("[{id}] worker listening on port {port}");
                        adapter = Some(WorkerAdapter::new(
                            format!("http://127.0.0.1:{port}"),
                            secret,
                        ));
                    }
                }
                Some(adapter) => {
                    if adapter.healthy().await {
                        return Ok(adapter.clone());
                    }
                }
            }
            if Instant::now() >= deadline {
                match adapter {
                    None => bail!("worker for `{id}` reported no port within {timeout:?}"),
                    Some(_) => bail!("worker for `{id}` not healthy after {timeout:?}"),
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Whether the leader has exited or been reaped. An exited leader is left unreaped.
    fn exited(&self) -> bool {
        let leader = self.leader.lock().unwrap();
        leader.is_none() || leader_exited(self.group)
    }

    /// Signal the group, unless its leader has been reaped. Returns whether it was signalled.
    fn signal(&self, signal: libc::c_int) -> bool {
        let leader = self.leader.lock().unwrap();
        if leader.is_some() {
            signal_group(self.group, signal);
        }
        leader.is_some()
    }

    async fn end(&self) {
        let id = &self.id;
        if !self.signal(libc::SIGTERM) {
            return;
        }
        let deadline = Instant::now() + TERM_GRACE;
        while !self.exited() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        if !self.exited() {
            eprintln!("[{id}] worker still running {TERM_GRACE:?} after SIGTERM; killing it");
        }
        // Whatever is left of the group, the leader or processes it started, is killed while the
        // leader is unreaped and the group id cannot name anything else.
        self.signal(libc::SIGKILL);
        let deadline = Instant::now() + TERM_GRACE;
        while !self.exited() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let status = {
            let mut leader = self.leader.lock().unwrap();
            if leader.is_none() {
                return; // another `end` reaped it
            }
            if !leader_exited(self.group) {
                // Not even SIGKILL ended it (it may be stuck in the kernel); dropping the
                // worker kills it again.
                eprintln!("[{id}] worker survived SIGKILL; leaving it to be dropped");
                return;
            }
            leader
                .take()
                .and_then(|mut child| child.try_wait().ok().flatten())
        };
        // The group's other members are dying; their parent or init reaps them. Signal 0 only
        // checks for them; nothing is sent once the leader is reaped.
        let deadline = Instant::now() + TERM_GRACE;
        while group_exists(self.group) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        match status {
            Some(status) => eprintln!("[{id}] worker ended ({status})"),
            None => eprintln!("[{id}] worker ended"),
        }
    }
}

impl Drop for Process {
    /// Last resort for a worker dropped before [`Process::end`] finished, such as one abandoned
    /// while starting at shutdown: kill the group at once. Tokio reaps the leader in the
    /// background.
    fn drop(&mut self) {
        if self.leader.get_mut().unwrap().is_some() {
            signal_group(self.group, libc::SIGKILL);
        }
    }
}

/// Whether `pid`, a child of this process, has exited. It is not reaped.
fn leader_exited(pid: libc::pid_t) -> bool {
    // SAFETY: an all-zero `siginfo_t` is a valid value, and `waitid` only writes to it.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a valid, writable `siginfo_t`.
    let result = unsafe {
        libc::waitid(
            libc::P_PID,
            pid as libc::id_t,
            &mut info,
            libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
        )
    };
    // An error means `pid` is not an unreaped child: nothing in the core reaps workers but
    // `Process::end`, so it has gone.
    // SAFETY: `waitid` filled `si_pid` (0 if the child has not exited).
    result != 0 || unsafe { info.si_pid() } != 0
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

/// `n` random bytes from the system, as hex.
pub(crate) fn random_hex(n: usize) -> std::io::Result<String> {
    let mut bytes = vec![0_u8; n];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// Copy each line `pipe` gives to the server's log, prefixed with the model id. With `report`,
/// the first port report goes there instead.
fn forward_output(
    id: &str,
    pipe: impl AsyncRead + Unpin + Send + 'static,
    mut report: Option<oneshot::Sender<u16>>,
) {
    let id = id.to_owned();
    tokio::spawn(async move {
        let mut reader = BufReader::new(pipe);
        let mut line = Vec::new();
        loop {
            line.clear();
            match reader.read_until(b'\n', &mut line).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let line = String::from_utf8_lossy(&line);
                    let line = line.trim_end();
                    if let Some(port) = line.strip_prefix(PORT_REPORT)
                        && let Ok(port) = port.parse::<u16>()
                        && let Some(report) = report.take()
                    {
                        let _ = report.send(port);
                    } else {
                        eprintln!("[{id}] {line}");
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, Write};

    use super::*;
    use crate::adapter::Speech;
    use crate::standin::{self, SCRIPT, gone, process_exists};

    fn pid_file(name: &str) -> std::path::PathBuf {
        let file = std::env::temp_dir().join(format!("voxbridge-{name}-{}", std::process::id()));
        let _ = std::fs::remove_file(&file);
        let _ = std::fs::remove_file(standin::events_file(&file));
        file
    }

    fn command(pid_file: &Path, extra: &[&str]) -> Vec<String> {
        let mut command: Vec<String> = ["python3", SCRIPT, "--pid-file"].map(str::to_owned).into();
        command.push(pid_file.display().to_string());
        command.extend(extra.iter().map(|a| a.to_string()));
        command
    }

    fn speech(voice: &str) -> Speech<'_> {
        Speech {
            model: "standin",
            input: "hello",
            voice: Some(voice),
            language: Some("en"),
            instructions: None,
            reference: None,
        }
    }

    const STARTUP: Duration = Duration::from_secs(10);

    async fn start(file: &Path, extra: &[&str]) -> Worker {
        Worker::start("standin", &command(file, extra), Path::new("."), STARTUP)
            .await
            .unwrap()
    }

    /// `[worker, its child]` once the stand-in has written them.
    async fn pids_of(file: &Path) -> [u32; 2] {
        let deadline = Instant::now() + STARTUP;
        loop {
            if let Some(pids) = standin::pids(file).first() {
                return *pids;
            }
            assert!(
                Instant::now() < deadline,
                "the stand-in never wrote its pids"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    #[tokio::test]
    async fn a_worker_streams_speech_then_ends_with_its_children() {
        let file = pid_file("worker-serve");
        let worker = start(&file, &[]).await;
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
    async fn a_worker_refuses_requests_without_its_secret() {
        let file = pid_file("worker-secret");
        let worker = start(&file, &[]).await;
        let base = worker.adapter().base_url().to_owned();
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        for token in [None, Some("wrong"), Some("")] {
            let mut health = client.get(format!("{base}/health"));
            let mut speak = client
                .post(format!("{base}/v1/audio/speech"))
                .json(&speech("Tone"));
            if let Some(token) = token {
                health = health.bearer_auth(token);
                speak = speak.bearer_auth(token);
            }
            assert_eq!(health.send().await.unwrap().status(), 401, "{token:?}");
            assert_eq!(speak.send().await.unwrap().status(), 401, "{token:?}");
        }
        assert!(worker.adapter().healthy().await);
        worker.end().await;
        let _ = std::fs::remove_file(&file);
    }

    /// The attack a reviewer confirmed: a local process reads the worker's command line, binds
    /// any port named there before the worker does, answers the health check, and receives the
    /// text. Now no port is named, and the core only talks to the port its own child reports.
    #[tokio::test]
    async fn another_process_cannot_pose_as_a_starting_worker() {
        let file = pid_file("worker-impostor");
        let starting = tokio::spawn({
            let command = command(&file, &["--slow-start", "1"]);
            async move { Worker::start("standin", &command, Path::new("."), STARTUP).await }
        });
        let [pid, _] = pids_of(&file).await;
        let args = std::process::Command::new("ps")
            .args(["-o", "args=", "-p", &pid.to_string()])
            .output()
            .unwrap();
        let args = String::from_utf8_lossy(&args.stdout).into_owned();
        assert!(args.contains("standin.py"), "{args}");
        let heard = std::sync::Arc::new(Mutex::new(Vec::<String>::new()));
        for port in args
            .split_whitespace()
            .filter_map(|a| a.parse::<u16>().ok())
        {
            let Ok(listener) = std::net::TcpListener::bind(("127.0.0.1", port)) else {
                continue;
            };
            let heard = heard.clone();
            // An impostor that answers anything with 200.
            std::thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let mut reader = std::io::BufReader::new(&stream);
                    let mut line = String::new();
                    let _ = reader.read_line(&mut line);
                    heard.lock().unwrap().push(line);
                    let _ = (&stream).write_all(
                        b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok",
                    );
                }
            });
        }
        let worker = starting.await.unwrap().unwrap();
        let audio = worker.adapter().speech(&speech("Tone")).await.unwrap();
        assert_eq!(audio.bytes().await.unwrap().len(), 48_000);
        assert!(
            heard.lock().unwrap().is_empty(),
            "an impostor was reached: {:?}",
            heard.lock().unwrap()
        );
        worker.end().await;
        let _ = std::fs::remove_file(&file);
    }

    #[tokio::test]
    async fn a_worker_is_started_with_xet_downloads_off() {
        let file = pid_file("worker-xet");
        let worker = start(&file, &[]).await;
        let events = standin::events(&file);
        assert!(events.contains("HF_HUB_DISABLE_XET=1"), "{events}");
        worker.end().await;
        let _ = std::fs::remove_file(&file);
    }

    #[tokio::test]
    async fn a_worker_that_ignores_sigterm_is_killed_and_reaped() {
        let file = pid_file("worker-stubborn");
        let worker = start(&file, &["--ignore-term"]).await;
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

    /// `end()` cut short after SIGTERM, against a worker that ignores both SIGTERM and its
    /// closed standard input: dropping the worker must still kill it.
    #[tokio::test]
    async fn a_worker_whose_end_is_interrupted_is_killed_when_dropped() {
        let file = pid_file("worker-interrupted");
        let worker = start(&file, &["--ignore-term", "--ignore-core-exit"]).await;
        let [pid, child] = standin::pids(&file)[0];
        let ended = tokio::time::timeout(TERM_GRACE / 4, worker.end()).await;
        assert!(ended.is_err(), "end() finished before it was interrupted");
        assert!(process_exists(pid), "SIGTERM should not have ended it");
        drop(worker);
        let survived = !gone(&[pid, child]);
        // SAFETY: `kill` has no memory-safety preconditions. Clean up if the test failed.
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
        std::fs::remove_file(&file).unwrap();
        assert!(!survived, "worker {pid} or its child {child} survived");
    }

    /// A crashed leader stays unreaped until `end()` has signalled its group, so its id cannot be
    /// reused by an unrelated process in the meantime.
    #[tokio::test]
    async fn a_crashed_worker_is_not_reaped_before_its_group_is_signalled() {
        let file = pid_file("worker-crashed");
        let worker = start(&file, &[]).await;
        let [pid, child] = standin::pids(&file)[0];
        // SAFETY: `kill` has no memory-safety preconditions.
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
        let deadline = Instant::now() + Duration::from_secs(2);
        while worker.alive() {
            assert!(Instant::now() < deadline, "the crash was not noticed");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // Checking again must not reap it either.
        assert!(!worker.alive());
        assert!(process_exists(pid), "the crashed leader {pid} was reaped");
        // Its child is still running in the group, and end() reaches it.
        assert!(process_exists(child));
        worker.end().await;
        std::fs::remove_file(&file).unwrap();
        assert!(gone(&[pid, child]), "{pid} or {child} outlived end()");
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
        let command = ["sh", "-c", "exit 3"].map(str::to_owned);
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
        // Drop the start once the worker is surely running, however long Python takes.
        let pids = tokio::select! {
            _ = start => panic!("the worker started"),
            pids = pids_of(&file) => pids,
        };
        let [pid, child] = pids;
        std::fs::remove_file(&file).unwrap();
        assert!(
            gone(&[pid, child]),
            "worker {pid} or its child {child} survived"
        );
    }
}
