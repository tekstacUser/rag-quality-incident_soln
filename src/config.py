"""
src/config.py
==============
Shared configuration loader used by every other module.

This project requires NO API key and NO Hugging Face token. Both
models (the local LLM and the local embedding model) are downloaded
once by scripts/download_models.py and loaded from disk at runtime.
"""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "rag_config.yaml"


def load_env():
    """
    Load optional local runtime settings from .env, if present.

    Nothing in this project requires a .env file to exist -- it only
    holds optional overrides like MODEL_ROOT or HF_HUB_OFFLINE, never
    a secret or API key.
    """
    env_path = PROJECT_ROOT / ".env"
    load_dotenv(dotenv_path=env_path)


def load_config():
    """Load config/rag_config.yaml as a Python dict."""
    load_env()

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Config file not found at {CONFIG_PATH}")

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not config:
        raise ValueError(f"Config file at {CONFIG_PATH} is empty or invalid YAML.")

    return config


def project_path(relative_path):
    """Resolve a path relative to the project root, regardless of current working directory."""
    return PROJECT_ROOT / relative_path


def model_root():
    """
    Root directory that local model folders live under.

    Defaults to <project_root>/models_app. Can be overridden with the
    MODEL_ROOT environment variable (e.g. to point at a shared model
    cache on a lab VM). This is a path override only -- never a secret.
    """
    load_env()
    override = os.environ.get("MODEL_ROOT")
    if override:
        return Path(override)
    return PROJECT_ROOT / "models_app"


def resolve_model_path(local_path):
    """
    Resolve a model's `local_path` (as written in config/rag_config.yaml,
    e.g. "models_app/Qwen2.5-0.5B-Instruct") to an absolute path on disk, honoring
    MODEL_ROOT if it's set.
    """
    local_path = Path(local_path)
    if local_path.is_absolute():
        return local_path
    return model_root() / local_path.name


def is_offline_mode():
    """True if HF_HUB_OFFLINE=1 is set (recommended for normal lab runs after download)."""
    load_env()
    return os.environ.get("HF_HUB_OFFLINE", "").strip() == "1"
