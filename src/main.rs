use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use clap::{Parser, Subcommand};
use tokio::signal::unix::{SignalKind, signal};
use voxbridge::gateway;
use voxbridge::manager::ModelManager;
use voxbridge::registry::Registry;
use voxbridge::voices::{self, Voices};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve the API.
    Serve {
        #[arg(long, default_value = "127.0.0.1:8000")]
        bind: SocketAddr,
        /// Directory of model manifests. Worker commands run from the directory above it.
        #[arg(long, default_value = "models")]
        models: PathBuf,
        /// Memory the loaded models may take together, in megabytes, counted from each
        /// manifest's measured footprint. Idle models are unloaded to stay inside it.
        #[arg(long, default_value_t = 14_000)]
        memory_budget_mb: u64,
        /// Serve this experimental model (gated, non-commercial or custom-licensed). Repeat
        /// for each; without it they are listed as unavailable.
        #[arg(long = "experimental", value_name = "MODEL")]
        experimental: Vec<String>,
        /// Let web pages from this origin call the API, e.g. `http://localhost:3000`. Repeat for
        /// each. Without it every request that carries an `Origin` header is refused.
        #[arg(long = "allow-origin", value_name = "ORIGIN")]
        allow_origin: Vec<String>,
        /// Where stored voices, their consent recordings and the audit log of their use are
        /// kept, private to this user. Default: `~/Library/Application Support/VoxBridge` on
        /// macOS, `$XDG_DATA_HOME/voxbridge` or `~/.local/share/voxbridge` elsewhere.
        #[arg(long, value_name = "DIR")]
        data_dir: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let Command::Serve {
        bind,
        models,
        memory_budget_mb,
        experimental,
        allow_origin,
        data_dir,
    } = Cli::parse().command;
    if std::process::id() == 1 {
        // A worker's own children outlive it briefly as it ends, and are then the server's to
        // reap. It does not reap them: they stay as zombies, and each unload waits out its full
        // grace period for them.
        eprintln!(
            "warning: running as process 1; run under an init process (`docker run --init`, \
             or tini) so worker processes left behind are reaped"
        );
    }
    let models = std::fs::canonicalize(&models)
        .with_context(|| format!("models directory {}", models.display()))?;
    let mut registry = Registry::load(&models)?;
    registry.opt_in(&experimental)?;
    let worker_dir = models.parent().unwrap_or(&models).to_owned();
    let manager = Arc::new(ModelManager::new(registry, memory_budget_mb, worker_dir));
    let data_dir = data_dir
        .or_else(voices::default_dir)
        .context("no home directory to keep data in; pass `--data-dir`")?;
    let voices = Arc::new(
        Voices::open(&data_dir)
            .with_context(|| format!("opening the voice store in {}", data_dir.display()))?,
    );
    // Deleting a consent must delete the recording: keep the store out of Time Machine's backups.
    // Its local snapshots of the whole volume still hold what was there when each was taken.
    #[cfg(target_os = "macos")]
    if let Err(e) = exclude_from_backups(&data_dir) {
        eprintln!(
            "could not exclude {} from Time Machine: {e}",
            data_dir.display()
        );
    }

    let listener = tokio::net::TcpListener::bind(bind).await?;
    let access = gateway::Access {
        bound: listener.local_addr()?,
        // Browsers send an origin without a trailing slash.
        origins: allow_origin
            .iter()
            .map(|o| o.trim_end_matches('/').to_owned())
            .collect(),
    };
    eprintln!(
        "voxbridge listening on http://{} (memory budget {memory_budget_mb} MB, data in {})",
        access.bound,
        data_dir.display()
    );
    if access.exposed() {
        eprintln!(
            "warning: bound to {}, so the server is reachable from the network; it has no \
             authentication, and anyone who can reach it can use it",
            access.bound
        );
    }
    let mut terminate = signal(SignalKind::terminate())?;
    let server = axum::serve(listener, gateway::router(manager.clone(), voices, access));
    tokio::select! {
        result = async { server.await } => result?,
        _ = tokio::signal::ctrl_c() => eprintln!("interrupted; stopping"),
        _ = terminate.recv() => eprintln!("terminated; stopping"),
    }
    // Workers are separate processes: they must not outlive the server. In-flight requests are
    // cut off; their tasks are dropped with the runtime.
    manager.shutdown().await;
    Ok(())
}

/// Exclude `dir` from Time Machine as `tmutil addexclusion` does (which takes seconds): the
/// attribute it sets, whose value is the property list string `com.apple.backupd`.
#[cfg(target_os = "macos")]
fn exclude_from_backups(dir: &std::path::Path) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    const NAME: &[u8] = b"com.apple.metadata:com_apple_backup_excludeItem\0";
    let mut value = b"bplist00\x5f\x10\x11com.apple.backupd\x08".to_vec();
    value.extend([0, 0, 0, 0, 0, 0, 1, 1]);
    value.extend(1_u64.to_be_bytes()); // objects
    value.extend(0_u64.to_be_bytes()); // top object
    value.extend(28_u64.to_be_bytes()); // offset table
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes())?;
    // SAFETY: both strings are NUL-terminated and `value` outlives the call.
    let set = unsafe {
        libc::setxattr(
            path.as_ptr(),
            NAME.as_ptr().cast(),
            value.as_ptr().cast(),
            value.len(),
            0,
            0,
        )
    };
    if set == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}
