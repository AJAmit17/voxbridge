//! Model weights, fetched from Hugging Face at a pinned revision into the shared cache.
//!
//! The token for a gated repository is the one `hf auth login` stored (`$HF_HOME/token`), or
//! `HF_TOKEN`. A file already in the cache at the pinned revision is used without asking the
//! network.

use std::path::PathBuf;

use anyhow::Context;
use futures_util::{StreamExt, TryStreamExt};
use hf_hub::HFClient;
use hf_hub::repository::{HFRepository, RepoTypeModel};

/// Files downloaded at once by [`fetch_all`].
const PARALLEL_DOWNLOADS: usize = 4;

/// Path to `file` of `repository` at `revision`, downloading it on first use. The cache is
/// the one the Python tools use (`HF_HUB_CACHE`, else `~/.cache/huggingface/hub`), so a file
/// either side downloaded is reused.
pub async fn fetch(repository: &str, revision: &str, file: &str) -> anyhow::Result<PathBuf> {
    download(&open(repository)?, repository, revision, file).await
}

/// The snapshot directory of `repository` at `revision`, holding every one of `files`, each
/// downloaded on first use as [`fetch`] does.
pub async fn fetch_all(
    repository: &str,
    revision: &str,
    files: &[String],
) -> anyhow::Result<PathBuf> {
    let repo = open(repository)?;
    // Collected first: a lazy iterator adaptor holding a closure trips rustc's `Send` inference
    // inside the supervisor's task.
    let downloads: Vec<_> = files
        .iter()
        .map(|file| download(&repo, repository, revision, file))
        .collect();
    let paths: Vec<PathBuf> = futures_util::stream::iter(downloads)
        .buffered(PARALLEL_DOWNLOADS)
        .try_collect()
        .await?;
    // A file's cached path, less the file's own path, is the snapshot directory.
    let (path, file) = paths
        .first()
        .zip(files.first())
        .context("no files to fetch")?;
    path.ancestors()
        .nth(file.split('/').count())
        .map(PathBuf::from)
        .with_context(|| format!("{} is not inside a snapshot", path.display()))
}

fn open(repository: &str) -> anyhow::Result<HFRepository<RepoTypeModel>> {
    let (owner, name) = repository
        .split_once('/')
        .with_context(|| format!("repository `{repository}` is not `owner/name`"))?;
    Ok(HFClient::new()?.model(owner, name))
}

async fn download(
    repo: &HFRepository<RepoTypeModel>,
    repository: &str,
    revision: &str,
    file: &str,
) -> anyhow::Result<PathBuf> {
    repo.download_file()
        .filename(file)
        .revision(revision)
        .send()
        .await
        .with_context(|| format!("downloading {file} from {repository}@{revision}"))
}
