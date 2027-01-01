"""Hugging Face Hub download and upload helpers for model weights, features, and scores."""
from __future__ import annotations

from pathlib import Path


def download_from_hub(
    repo_id: str,
    local_dir: str | Path | None = None,
    revision: str | None = None,
    allow_patterns: list[str] | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    kwargs: dict[str, object] = {}
    if revision is not None:
        kwargs["revision"] = revision
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)
    if allow_patterns is not None:
        kwargs["allow_patterns"] = allow_patterns
    return Path(snapshot_download(repo_id=repo_id, **kwargs))


def push_to_hub(
    repo_dir: str | Path,
    repo_id: str,
    *,
    private: bool = True,
    include_only: list[str] | None = None,
    commit_message: str = "Upload eeg-audiovisual-retrieval assets",
) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    return api.upload_folder(
        folder_path=str(Path(repo_dir).resolve()),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        allow_patterns=include_only,
        ignore_patterns=[
            ".gitignore",
            "data/*",
            "data.zip",
            "outputs/*",
            "*.mp4",
            ".git/*",
            "__pycache__/*",
            ".pytest_cache/*",
        ],
    )
