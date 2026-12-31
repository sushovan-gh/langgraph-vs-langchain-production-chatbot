"""Model factories: prompts, the deterministic mock LLM, embeddings and usage tracking.

Why one module owns all of this: the LangGraph version and the linear chain must use the
exact same answer prompt, model and embeddings, otherwise a comparison measures prompt
differences instead of architecture differences. Mock mode swaps both the chat model and
the embeddings for deterministic local fakes so tests and CI never need Ollama, torch or a
model download.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any

import httpx
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult, LLMResult
from langchain_core.prompts import ChatPromptTemplate

from src.config import Settings

REFUSAL = "I don't know based on the available documentation."

ANSWER_SYSTEM = (
    "You are the support assistant for Quillstack, a team workspace SaaS product. "
    "Answer ONLY with facts from the CONTEXT. Cite the source file in square brackets, "
    "for example [billing-and-invoices.md]. Keep the answer under 80 words. "
    f"If the CONTEXT does not contain the answer, reply exactly: {REFUSAL}"
)
# Both architectures use this prompt. The graph only adds a RETRIEVAL_NOTE line when its
# grader gave up after the retry budget, which is information a linear chain never has.
ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", ANSWER_SYSTEM),
        (
            "human",
            "TASK: generate_answer\n{retrieval_note}QUESTION: {question}\nCONTEXT:\n{context}\nAnswer:",
        ),
    ]
)

GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You check search results for a support assistant. Reply with exactly one word: "
            "relevant or weak. Reply relevant only if the DOCUMENTS contain the specific facts "
            "needed to answer the QUESTION. Reply weak if they are off-topic, too general, or "
            "about a related but different case.",
        ),
        (
            "human",
            "TASK: grade_documents\nQUESTION: {question}\nSEARCH_QUERY: {query}\n"
            "DOCUMENTS:\n{context}\nGrade (relevant or weak):",
        ),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You improve search queries for a support knowledge base. The previous query found "
            "unhelpful documents. Write ONE new search query that uses different, more specific "
            "vocabulary (synonyms, billing or account terms). Return only the query text.",
        ),
        (
            "human",
            "TASK: rewrite_query\nQUESTION: {question}\nPREVIOUS_QUERY: {query}\n"
            "ATTEMPT: {attempt}\nNew query:",
        ),
    ]
)


class OllamaUnavailableError(RuntimeError):
    """Raised when real mode is selected but Ollama or the model is missing."""


# --------------------------------------------------------------------------- text utils
_STOPWORDS = frozenset(
    """a an the and or but if of to in on for with at by from as is are was were be been
    it its this that these those i me my we our you your they their what which who how
    when where why can could do does did will would should may might must have has had
    not no so than then there here about into over after before up down out any all
    some per quillstack get got want need please tell much many""".split()
)


def stem(word: str) -> str:
    """Very small suffix stripper so 'refunded', 'refunds' and 'refund' match in mock mode."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def content_terms(text: str) -> list[str]:
    """Lower-cased, stemmed content words; the vocabulary both mock components work on."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if w not in _STOPWORDS and len(w) > 1]


# --------------------------------------------------------------------------- embeddings
class HashingEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings using a stable hash (not Python's salted hash).

    Why: mock mode must not download all-MiniLM-L6-v2 or import torch, yet retrieval still
    has to behave like retrieval (similar wording ranks higher) so the demo and tests run
    through the real Chroma code path.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for term in content_terms(text):
            digest = hashlib.blake2b(term.encode(), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embeddings(settings: Settings) -> Embeddings:
    """Hashing embeddings in mock mode, all-MiniLM-L6-v2 on CPU otherwise.

    The Hugging Face import is lazy so that CI, which installs no torch, never touches it.
    """
    if settings.mock_mode:
        return HashingEmbeddings()
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# --------------------------------------------------------------------------- mock LLM
# Canned rewrites make the retry loop reproducible: the first query for this phrase is
# always graded weak (by spec), and the rewrite uses the vocabulary of the article that
# actually holds the answer.
MOCK_WEAK_TRIGGER = "refund policy for annual plan"
_MOCK_REWRITES: dict[str, str] = {
    MOCK_WEAK_TRIGGER: "yearly commitment cancelled refunded 30 days start date",
}
_FIELD = re.compile(
    r"^(TASK|QUESTION|SEARCH_QUERY|PREVIOUS_QUERY|ATTEMPT|RETRIEVAL_NOTE): ?(.*)$", re.M
)
_DOC_BLOCK = re.compile(r"^\[([^\]]+)\]\s*(.*?)(?=^\[[^\]]+\]|\Z)", re.M | re.S)


def _fields(text: str) -> dict[str, str]:
    return {k: v.strip() for k, v in _FIELD.findall(text)}


def _context_block(text: str, header: str) -> str:
    _, _, tail = text.partition(f"{header}:\n")
    return tail.rsplit("\n", 1)[0] if tail else ""


def _overlap(query: str, docs_text: str) -> float:
    terms = set(content_terms(query))
    if not terms:
        return 0.0
    return len(terms & set(content_terms(docs_text))) / len(terms)


class MockSupportLLM(BaseChatModel):
    """A fake chat model that reads the TASK line of our prompts and answers by rule.

    It is not trying to be smart. It mimics a typical failure mode: when the answer prompt
    has no warning that retrieval was weak, it answers from whatever context it was given
    (the sentence with the most word overlap), just as a real model often trusts bad
    context. The real benchmark with llama3.1:8b, not this mock, is the evidence.
    """

    relevance_threshold: float = 0.5

    @property
    def _llm_type(self) -> str:
        return "mock-support-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = "\n".join(str(m.content) for m in messages)
        fields = _fields(text)
        task = fields.get("TASK", "")
        if task == "grade_documents":
            out = self._grade(fields, _context_block(text, "DOCUMENTS"))
        elif task == "rewrite_query":
            out = self._rewrite(fields)
        else:
            out = self._answer(fields, _context_block(text, "CONTEXT"))
        usage = {
            "input_tokens": len(text.split()),
            "output_tokens": len(out.split()),
            "total_tokens": len(text.split()) + len(out.split()),
        }
        message = AIMessage(content=out, usage_metadata=usage)  # type: ignore[arg-type]
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _grade(self, fields: dict[str, str], docs: str) -> str:
        query = fields.get("SEARCH_QUERY", "")
        if MOCK_WEAK_TRIGGER in query.lower():
            return "weak"
        return "relevant" if _overlap(query, docs) >= self.relevance_threshold else "weak"

    def _rewrite(self, fields: dict[str, str]) -> str:
        question = fields.get("QUESTION", "").lower()
        for phrase, rewrite in _MOCK_REWRITES.items():
            if phrase in question:
                return rewrite
        attempt = fields.get("ATTEMPT", "1")
        return " ".join(content_terms(question)) + f" help article {attempt}"

    def _answer(self, fields: dict[str, str], context: str) -> str:
        if fields.get("RETRIEVAL_NOTE"):
            return REFUSAL
        q_terms = set(content_terms(fields.get("QUESTION", "")))
        best: tuple[int, str, str] = (0, "", "")
        for source, body in _DOC_BLOCK.findall(context):
            body = body.split(": ", 1)[-1]  # drop the "Title - Section:" prefix
            for sentence in re.split(r"(?<=[.!?])\s+", body.strip()):
                score = len(q_terms & set(content_terms(sentence)))
                if score > best[0]:
                    best = (score, source.split("#")[0].strip(), sentence.strip())
        if best[0] == 0:
            return REFUSAL
        return f"{best[2]} [{best[1]}]"


# --------------------------------------------------------------------------- factory
def check_ollama(settings: Settings) -> None:
    """Fail fast with an actionable message instead of a stack trace deep inside a node."""
    hint = "Or set MOCK_MODE=true in .env to run the deterministic mock without Ollama."
    try:
        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=3.0)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise OllamaUnavailableError(
            f"Ollama is not reachable at {settings.ollama_base_url} ({exc.__class__.__name__}). "
            f"Start it with 'ollama serve' and run 'ollama pull {settings.ollama_model}'. {hint}"
        ) from exc
    names = {m.get("name", "") for m in resp.json().get("models", [])}
    wanted = (
        settings.ollama_model if ":" in settings.ollama_model else f"{settings.ollama_model}:latest"
    )
    if wanted not in names:
        raise OllamaUnavailableError(
            f"Ollama is running but model '{settings.ollama_model}' is not pulled. "
            f"Run 'ollama pull {settings.ollama_model}'. {hint}"
        )


def get_chat_model(settings: Settings) -> BaseChatModel:
    """Return the mock in mock mode; otherwise a temperature-0 ChatOllama after a health check.

    Temperature 0 and a fixed seed keep real runs as repeatable as CPU inference allows.
    """
    if settings.mock_mode:
        return MockSupportLLM()
    check_ollama(settings)
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        seed=42,
        num_ctx=4096,
        num_predict=160,
        client_kwargs={"timeout": settings.ollama_timeout_s},
    )


def format_docs(docs: Sequence[Any]) -> str:
    """Render retrieved chunks as '[source#section] text' blocks for prompts and the mock.

    Accepts both LangChain `Document` objects (linear chain) and our `RetrievedDoc` dicts
    (graph) so the two versions show the model byte-identical context.
    """
    blocks = []
    for d in docs:
        if isinstance(d, dict):
            source, section, content = d["source"], d["section"], d["content"]
        else:
            source = d.metadata.get("source", "?")
            section = d.metadata.get("section", "")
            content = d.page_content
        blocks.append(f"[{source}#{section}] {content}")
    return "\n".join(blocks) if blocks else "(no documents found)"


class UsageTracker(BaseCallbackHandler):
    """Counts chat-model calls and generated tokens for the benchmark and the UI.

    A callback is used instead of counting inside nodes so that the linear chain and the
    graph are measured by exactly the same code.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.output_tokens = 0

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[BaseMessage]], **kwargs: Any
    ) -> None:
        self.calls += 1

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for gens in response.generations:
            for gen in gens:
                message = getattr(gen, "message", None)
                usage = getattr(message, "usage_metadata", None) or {}
                self.output_tokens += int(usage.get("output_tokens", 0))
