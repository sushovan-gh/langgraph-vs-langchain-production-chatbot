"""Small pure functions: grade parsing, ticket intent detection and mock embeddings."""

from __future__ import annotations

import pytest

from src.config import Settings
from src.ingest import load_chunks
from src.llm import HashingEmbeddings
from src.nodes import detect_ticket_action, parse_grade


@pytest.mark.parametrize(
    ("raw", "grade"),
    [
        ("relevant", "relevant"),
        ("Relevant.", "relevant"),
        ("weak", "weak"),
        ("not relevant", "weak"),
        ("irrelevant", "weak"),
        ("I am unsure", "weak"),
    ],
)
def test_parse_grade_defaults_to_weak(raw: str, grade: str) -> None:
    assert parse_grade(raw) == grade


def test_detect_create_and_update() -> None:
    create = detect_ticket_action(
        "Can you open a support ticket about an outage in the EU region?", ""
    )
    assert create and create["kind"] == "create_ticket" and create["priority"] == "urgent"
    update = detect_ticket_action("Escalate ticket #42 please", "")
    assert update and update["kind"] == "update_ticket" and update["ticket_id"] == 42
    assert update["changes"] == {"priority": "urgent"}
    close = detect_ticket_action("close ticket 7", "")
    assert close and close["changes"] == {"status": "closed"}
    assert detect_ticket_action("How do I download invoices?", "") is None


def test_hashing_embeddings_are_deterministic_and_normalised() -> None:
    emb = HashingEmbeddings()
    a, b = emb.embed_query("refund policy"), emb.embed_query("refund policy")
    assert a == b and abs(sum(x * x for x in a) - 1.0) < 1e-9
    assert len(a) == 384


def test_sample_docs_chunk_by_section() -> None:
    chunks = load_chunks(Settings().docs_dir)
    sources = {c.metadata["source"] for c in chunks}
    assert len(sources) == 9
    assert all(c.metadata["section"] for c in chunks)
