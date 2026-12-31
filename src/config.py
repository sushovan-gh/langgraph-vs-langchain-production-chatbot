"""Runtime settings read from environment variables and an optional .env file.

Why a single frozen dataclass: the graph, the linear chain, the API, the UI and the
benchmark must agree on the same model, paths and retry budget. Reading the environment
once and passing an immutable object around makes it impossible for one component to
silently use a different database or model than another, and lets tests build isolated
settings with `dataclasses.replace` instead of mutating global state.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def _flag(value: str | None, default: bool) -> bool:
    """Parse a boolean env var; accepting several spellings avoids surprising typos in .env."""
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Everything that changes between mock mode, real Ollama mode and tests."""

    mock_mode: bool = False
    ollama_model: str = "llama3.1:8b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout_s: float = 600.0
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    docs_dir: Path = field(default=ROOT / "data" / "sample_docs")
    chroma_dir: Path = field(default=ROOT / "chroma_db")
    checkpoint_db: Path = field(default=ROOT / "checkpoints.db")
    tickets_db: Path = field(default=ROOT / "tickets.db")
    max_retries: int = 3
    top_k: int = 3

    @property
    def collection_name(self) -> str:
        """Separate collections per embedding backend, because their vector sizes differ."""
        return "support_docs_mock" if self.mock_mode else "support_docs_minilm"

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from the process environment, loading .env first if present.

        `override=False` keeps explicit shell variables (for example `MOCK_MODE=true pytest`)
        stronger than the file, which is what people expect when they type them.
        """
        load_dotenv(ROOT / ".env", override=False)
        env = os.environ
        defaults = cls()
        return cls(
            mock_mode=_flag(env.get("MOCK_MODE"), defaults.mock_mode),
            ollama_model=env.get("OLLAMA_MODEL", defaults.ollama_model),
            ollama_base_url=env.get("OLLAMA_BASE_URL", defaults.ollama_base_url).rstrip("/"),
            ollama_timeout_s=float(env.get("OLLAMA_TIMEOUT_S", defaults.ollama_timeout_s)),
            embedding_model=env.get("EMBEDDING_MODEL", defaults.embedding_model),
            docs_dir=Path(env.get("DOCS_DIR", defaults.docs_dir)),
            chroma_dir=Path(env.get("CHROMA_DIR", defaults.chroma_dir)),
            checkpoint_db=Path(env.get("CHECKPOINT_DB", defaults.checkpoint_db)),
            tickets_db=Path(env.get("TICKETS_DB", defaults.tickets_db)),
            max_retries=int(env.get("MAX_RETRIES", defaults.max_retries)),
            top_k=int(env.get("TOP_K", defaults.top_k)),
        )
