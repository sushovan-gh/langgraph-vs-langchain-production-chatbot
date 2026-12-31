"""Load the markdown help-centre docs into a persistent Chroma collection.

Usage: `python -m src.ingest` (add `--reset` to rebuild).

Why split on '## ' headings instead of fixed-size windows: each section of a help article
answers one question, so section chunks keep a fact and its heading together and give
citations a meaningful '#section' anchor. The docs are small, so no chunk needs splitting.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import Settings
from src.llm import get_embeddings

log = logging.getLogger("support.ingest")


def load_chunks(docs_dir: Path) -> list[Document]:
    """Split every markdown file into one Document per '## ' section."""
    chunks: list[Document] = []
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        for part in text.split("\n## ")[1:]:
            heading, _, body = part.partition("\n")
            body = " ".join(body.split())
            if body:
                chunks.append(
                    Document(
                        page_content=f"{title} - {heading.strip()}: {body}",
                        metadata={"source": path.name, "section": heading.strip()},
                    )
                )
    return chunks


def open_vectorstore(settings: Settings) -> Chroma:
    """Open (or create) the collection with telemetry off and cosine distance.

    Cosine matches how both embedding backends are normalised, so the stored distance can
    be turned into an intuitive 0..1 similarity for the state panel.
    """
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(settings.chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    return Chroma(
        client=client,
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(settings),
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_index(settings: Settings, reset: bool = False) -> Chroma:
    """Index the sample docs; skip work if the collection is already filled.

    Ids are deterministic ('file::n') so re-running ingestion overwrites instead of
    duplicating chunks, which would otherwise crowd the top-k with copies.
    """
    store = open_vectorstore(settings)
    if reset:
        store.delete_collection()
        store = open_vectorstore(settings)
    existing = store.get(limit=1)["ids"]
    if existing and not reset:
        return store
    chunks = load_chunks(settings.docs_dir)
    ids = [f"{c.metadata['source']}::{i}" for i, c in enumerate(chunks)]
    store.add_documents(chunks, ids=ids)
    log.info(
        "indexed %d chunks into %s (%s)", len(chunks), settings.chroma_dir, settings.collection_name
    )
    return store


def main() -> None:
    parser = argparse.ArgumentParser(description="Index data/sample_docs into Chroma.")
    parser.add_argument("--reset", action="store_true", help="drop and rebuild the collection")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")
    settings = Settings.from_env()
    store = build_index(settings, reset=args.reset)
    count = len(store.get()["ids"])
    mode = "mock hashing embeddings" if settings.mock_mode else settings.embedding_model
    print(f"Collection '{settings.collection_name}' has {count} chunks ({mode}).")


if __name__ == "__main__":
    main()
