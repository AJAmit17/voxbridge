//! Model weights, fetched from Hugging Face at a pinned revision into the shared cache.

use std::path::PathBuf;

use anyhow::Context;
use hf_hub::HFClient;

/// Path to `file` of `repository` at `revision`, downloading it on first use. The cache is
/// the one the Python tools use (`HF_HUB_CACHE`, else `~/.cache/huggingface/hub`), so a file
/// either side downloaded is reused.
pub async fn fetch(repository: &str, revision: &str, file: &str) -> anyhow::Result<PathBuf> {
    let (owner, name) = repository
        .split_once('/')
        .with_context(|| format!("repository `{repository}` is not `owner/name`"))?;
    HFClient::new()?
        .model(owner, name)
        .download_file()
        .filename(file)
        .revision(revision)
        .send()
        .await
        .with_context(|| format!("downloading {file} from {repository}@{revision}"))
}
