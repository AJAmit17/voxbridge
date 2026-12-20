//! Loaded models: each is loaded on its first request and kept for later ones.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Context;
use tokio::sync::OnceCell;

use crate::registry::{Manifest, Registry, Runtime, Task};
use crate::stt::SpeechToText;
use crate::weights;
use crate::whisper::Whisper;

pub struct ModelManager {
    registry: Registry,
    /// One cell per speech-to-text model. Concurrent first requests wait on the same
    /// cell, so a model loads once; a failed load leaves it empty for the next request.
    speech_to_text: HashMap<String, OnceCell<Arc<dyn SpeechToText>>>,
}

impl ModelManager {
    pub fn new(registry: Registry) -> Self {
        let speech_to_text = registry
            .iter()
            .filter(|m| m.has_task(Task::Stt))
            .map(|m| (m.id.clone(), OnceCell::new()))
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
            .is_some_and(OnceCell::initialized)
    }

    /// The loaded speech-to-text model `id`, loading it first if needed.
    pub async fn speech_to_text(&self, id: &str) -> anyhow::Result<Arc<dyn SpeechToText>> {
        let cell = self
            .speech_to_text
            .get(id)
            .with_context(|| format!("`{id}` is not a speech-to-text model"))?;
        let manifest = self.registry.get(id).expect("cells come from the registry");
        cell.get_or_try_init(|| load(manifest)).await.cloned()
    }
}

async fn load(manifest: &Manifest) -> anyhow::Result<Arc<dyn SpeechToText>> {
    // Registry validation guarantees at least one backend. Every runtime the core has
    // today is portable, so the first backend serves on any platform.
    let backend = &manifest.backends[0];
    let path = weights::fetch(&manifest.repository, &manifest.revision, &backend.file).await?;
    match backend.runtime {
        Runtime::WhisperCpp => {
            let model = tokio::task::spawn_blocking(move || {
                Whisper::new(&path.to_string_lossy())
                    .with_context(|| format!("loading {}", path.display()))
            })
            .await??;
            Ok(Arc::new(model))
        }
    }
}
