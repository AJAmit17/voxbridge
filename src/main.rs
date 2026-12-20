use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use voxbridge::gateway;
use voxbridge::manager::ModelManager;
use voxbridge::registry::Registry;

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
        /// Directory of model manifests.
        #[arg(long, default_value = "models")]
        models: PathBuf,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let Command::Serve { bind, models } = Cli::parse().command;
    let registry = Registry::load(&models)?;
    let listener = tokio::net::TcpListener::bind(bind).await?;
    eprintln!("voxbridge listening on http://{}", listener.local_addr()?);
    axum::serve(
        listener,
        gateway::router(Arc::new(ModelManager::new(registry))),
    )
    .await?;
    Ok(())
}
