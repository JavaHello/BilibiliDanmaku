use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, anyhow};
use reqwest::Client;
use serde::{Deserialize, Serialize};

use crate::models::LocalModelEntry;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredModelManifest {
    pub repo_id: String,
    pub revision: String,
    pub model_path: String,
    pub tokenizer_path: String,
    pub downloaded_at: i64,
}

#[derive(Debug, Clone)]
pub struct DownloadModelRequest {
    pub repo_id: String,
    pub revision: String,
    pub model_file: String,
    pub tokenizer_file: String,
}

pub async fn download_model_bundle(
    client: &Client,
    model_root: &Path,
    request: &DownloadModelRequest,
) -> Result<LocalModelEntry> {
    fs::create_dir_all(model_root)
        .with_context(|| format!("failed to create model root {}", model_root.display()))?;

    let bundle_dir = model_root.join(safe_bundle_name(&request.repo_id, &request.revision));
    fs::create_dir_all(&bundle_dir)
        .with_context(|| format!("failed to create bundle dir {}", bundle_dir.display()))?;

    let model_path = bundle_dir.join(file_name(&request.model_file)?);
    let tokenizer_path = bundle_dir.join(file_name(&request.tokenizer_file)?);

    download_file(
        client,
        &hf_file_url(&request.repo_id, &request.revision, &request.model_file),
        &model_path,
    )
    .await?;
    download_file(
        client,
        &hf_file_url(
            &request.repo_id,
            &request.revision,
            &request.tokenizer_file,
        ),
        &tokenizer_path,
    )
    .await?;

    let manifest = StoredModelManifest {
        repo_id: request.repo_id.clone(),
        revision: request.revision.clone(),
        model_path: model_path.display().to_string(),
        tokenizer_path: tokenizer_path.display().to_string(),
        downloaded_at: now_ts_ms(),
    };
    let manifest_path = bundle_dir.join("manifest.json");
    fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)
        .with_context(|| format!("failed to write manifest {}", manifest_path.display()))?;

    Ok(LocalModelEntry {
        repo_id: manifest.repo_id,
        revision: manifest.revision,
        model_path: manifest.model_path,
        tokenizer_path: manifest.tokenizer_path,
        downloaded_at: manifest.downloaded_at,
    })
}

pub fn list_local_models(model_root: &Path) -> Result<Vec<LocalModelEntry>> {
    if !model_root.exists() {
        return Ok(Vec::new());
    }

    let mut items = Vec::new();
    for entry in fs::read_dir(model_root)
        .with_context(|| format!("failed to read model root {}", model_root.display()))?
    {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let manifest_path = entry.path().join("manifest.json");
        if !manifest_path.exists() {
            continue;
        }
        let manifest: StoredModelManifest = serde_json::from_slice(
            &fs::read(&manifest_path)
                .with_context(|| format!("failed to read {}", manifest_path.display()))?,
        )
        .with_context(|| format!("failed to parse {}", manifest_path.display()))?;
        items.push(LocalModelEntry {
            repo_id: manifest.repo_id,
            revision: manifest.revision,
            model_path: manifest.model_path,
            tokenizer_path: manifest.tokenizer_path,
            downloaded_at: manifest.downloaded_at,
        });
    }

    items.sort_by(|a, b| {
        b.downloaded_at
            .cmp(&a.downloaded_at)
            .then_with(|| a.repo_id.cmp(&b.repo_id))
    });
    Ok(items)
}

async fn download_file(client: &Client, url: &str, path: &Path) -> Result<()> {
    let bytes = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("failed to request {url}"))?
        .error_for_status()
        .with_context(|| format!("download failed for {url}"))?
        .bytes()
        .await
        .with_context(|| format!("failed to read bytes from {url}"))?;

    tokio::fs::write(path, bytes)
        .await
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

fn hf_file_url(repo_id: &str, revision: &str, file: &str) -> String {
    format!(
        "https://huggingface.co/{repo_id}/resolve/{revision}/{}",
        file.trim_start_matches('/')
    )
}

fn safe_bundle_name(repo_id: &str, revision: &str) -> String {
    format!("{repo_id}--{revision}")
        .replace('/', "__")
        .replace('\\', "__")
        .replace(':', "_")
}

fn file_name(path: &str) -> Result<PathBuf> {
    Path::new(path)
        .file_name()
        .map(PathBuf::from)
        .ok_or_else(|| anyhow!("invalid file path: {path}"))
}

fn now_ts_ms() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};

    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_name_is_sanitized() {
        assert_eq!(safe_bundle_name("a/b", "main"), "a__b--main");
    }

    #[test]
    fn hf_url_is_constructed() {
        assert_eq!(
            hf_file_url("repo/model", "main", "onnx/model.onnx"),
            "https://huggingface.co/repo/model/resolve/main/onnx/model.onnx"
        );
    }
}
