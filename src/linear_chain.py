"""The baseline: the same retrieve -> generate flow as one linear LCEL chain.

Why this exists: it is the version most tutorials ship. It uses the same retriever, the
same answer prompt and the same model as the graph, so any difference in the comparison
comes from the architecture: no grading, no loop-back, no checkpoint, no approval step.
Whatever the retriever returns is what the model must answer from.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel, RunnablePassthrough

from src.llm import ANSWER_PROMPT, format_docs


@dataclass
class LinearResult:
    """Answer plus the sources it was given, so the demo can show what went wrong."""

    answer: str
    sources: list[str]
    retries: int = 0  # Always 0: a linear chain has no path back to retrieval.


def build_linear_chain(store: Chroma, llm: BaseChatModel, top_k: int) -> Runnable:
    """retriever -> prompt -> llm -> parser, written in LCEL.

    The retrieved documents are passed through alongside the answer so callers can cite or
    inspect them; this does not change the single pass through the model.
    """
    retriever = store.as_retriever(search_kwargs={"k": top_k})
    retrieve = RunnableParallel(docs=retriever, question=RunnablePassthrough())
    answer = (
        RunnableLambda(
            lambda x: {
                "context": format_docs(x["docs"]),
                "question": x["question"],
                "retrieval_note": "",
            }
        )
        | ANSWER_PROMPT
        | llm
        | StrOutputParser()
    )
    return retrieve | RunnablePassthrough.assign(answer=answer)


def run_linear(
    chain: Runnable, question: str, callbacks: list[BaseCallbackHandler] | None = None
) -> LinearResult:
    out = chain.invoke(question, {"callbacks": callbacks or []})
    docs: list[Document] = out["docs"]
    return LinearResult(
        answer=str(out["answer"]).strip(), sources=[str(d.metadata.get("source")) for d in docs]
    )
