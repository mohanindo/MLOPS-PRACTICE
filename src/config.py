"""Load and validate the shared pipeline YAML configuration."""

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_pipeline_config(config_path=None):
    path = Path(
        config_path
        or os.getenv("PIPELINE_CONFIG_PATH", PROJECT_ROOT / "config" / "pipeline.yml")
    )
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Pipeline configuration not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    required_sections = {
        "project", "data", "s3", "validation", "transformation",
        "training", "evaluation", "mlflow",
    }
    missing = sorted(required_sections - set(config or {}))
    if missing:
        raise ValueError(f"Pipeline configuration sections are missing: {missing}")
    return config


def project_path(relative_path):
    return PROJECT_ROOT / relative_path
