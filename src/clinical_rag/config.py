"""Central configuration, read from environment variables (and a local .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

CHUNK_STRATEGIES = ("fixed", "semantic", "section")


@dataclass(frozen=True)
class Settings:
    deepinfra_api_key: str | None = field(default_factory=lambda: os.getenv("DEEPINFRA_API_KEY"))
    deepinfra_base_url: str = field(
        default_factory=lambda: os.getenv("DEEPINFRA_BASE_URL", "https://api.deepinfra.com/v1/openai")
    )
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-8B"))
    raw_dir: Path = field(default_factory=lambda: Path(os.getenv("RAW_DIR", PROJECT_ROOT / "data" / "raw")))
    processed_dir: Path = field(
        default_factory=lambda: Path(os.getenv("PROCESSED_DIR", PROJECT_ROOT / "data" / "processed"))
    )
    chroma_dir: Path = field(default_factory=lambda: Path(os.getenv("CHROMA_DIR", PROJECT_ROOT / "chroma_db")))

    # Chunking parameters
    fixed_chunk_size: int = 800
    fixed_chunk_overlap: int = 120
    section_max_chars: int = 1500


def get_settings() -> Settings:
    return Settings()


def collection_name(strategy: str) -> str:
    if strategy not in CHUNK_STRATEGIES:
        raise ValueError(f"Unknown chunk strategy {strategy!r}; expected one of {CHUNK_STRATEGIES}")
    return f"cgh_{strategy}"
