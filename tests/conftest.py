"""Shared fixtures: every test gets mock mode and its own temp databases.

Why per-test temp paths: checkpoints and tickets are persistent by design, so sharing them
between tests would let one test's paused thread or ticket leak into another's assertions.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from src.config import Settings
from src.graph import SupportAssistant


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return replace(
        Settings(),
        mock_mode=True,
        chroma_dir=tmp_path / "chroma",
        checkpoint_db=tmp_path / "checkpoints.db",
        tickets_db=tmp_path / "tickets.db",
    )


@pytest.fixture
def assistant(settings: Settings) -> Iterator[SupportAssistant]:
    bot = SupportAssistant(settings)
    yield bot
    bot.close()
