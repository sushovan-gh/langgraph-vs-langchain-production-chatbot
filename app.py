"""Streamlit UI: chat, live graph-state panel, approval buttons and the graph diagram.

Run: `streamlit run app.py`

Why the UI streams node updates instead of calling invoke(): the point of the project is to
make the state machine visible. Each node that finishes updates the side panel, so a
reviewer can watch grade -> rewrite -> retrieve happen and see the retry counter climb.
"""

from __future__ import annotations

import json
import uuid

import streamlit as st

from src.config import Settings
from src.graph import SupportAssistant
from src.llm import OllamaUnavailableError

st.set_page_config(page_title="LangGraph Support Assistant", layout="wide")


@st.cache_resource(show_spinner="Loading index, model and checkpointer...")
def get_assistant() -> SupportAssistant:
    """One assistant per Streamlit server process; threads are separated by thread_id."""
    return SupportAssistant(Settings.from_env())


def graph_dot(assistant: SupportAssistant) -> str:
    """Convert graph.get_graph() to Graphviz DOT for st.graphviz_chart.

    Why not render the Mermaid text directly: Streamlit has no built-in Mermaid renderer and
    loading mermaid.js from a CDN would break the fully local promise. Streamlit renders
    DOT in the browser with its bundled engine; the Mermaid source is shown next to it.
    Conditional edges are dashed so the loop-back path stands out.
    """
    g = assistant.graph.get_graph()
    lines = [
        "digraph G {",
        'rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#eef3ff"];',
    ]
    for node_id in g.nodes:
        shape = ', shape=ellipse, fillcolor="#dddddd"' if node_id.startswith("__") else ""
        lines.append(f'"{node_id}" [label="{node_id.strip("_")}"{shape}];')
    for e in g.edges:
        style = ' [style=dashed, label="conditional"]' if e.conditional else ""
        lines.append(f'"{e.source}" -> "{e.target}"{style};')
    lines.append("}")
    return "\n".join(lines)


try:
    bot = get_assistant()
except OllamaUnavailableError as exc:
    st.error(str(exc))
    st.stop()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.current_node = "-"
thread_id: str = st.session_state.thread_id

st.title("Support Ticket Assistant")
st.caption(
    "LangGraph state machine: retrieve -> grade -> (rewrite and loop) -> answer -> "
    "propose ticket action -> human approval -> write to SQLite. "
    + (
        "Running in MOCK mode."
        if bot.settings.mock_mode
        else f"Model: {bot.settings.ollama_model} via Ollama."
    )
)

chat_col, state_col = st.columns([3, 2])

with state_col:
    st.subheader("Live graph state")
    panel = st.empty()

    def render_panel() -> None:
        snap = (
            bot.snapshot(thread_id)
            if bot.exists(thread_id)
            else {"values": {}, "next": [], "awaiting_approval": False}
        )
        v = snap["values"]
        with panel.container():
            c1, c2 = st.columns(2)
            c1.metric("Current node", st.session_state.current_node)
            c2.metric("retry_count", v.get("retry_count", 0))
            c1.metric("doc_grade", v.get("doc_grade") or "-")
            c2.metric("approval_status", v.get("approval_status") or "-")
            st.code(
                f"thread_id: {thread_id}\nnext: {snap['next']}\ncheckpoint_id: {snap.get('checkpoint_id')}"
            )
            if v.get("rewritten_query"):
                st.write(f"Rewritten query: `{v['rewritten_query']}`")
            if v.get("documents"):
                st.write(
                    "Retrieved: "
                    + ", ".join(f"{d['source']} ({d['score']:.2f})" for d in v["documents"])
                )

    render_panel()
    if st.button("New conversation"):
        del st.session_state["thread_id"]
        st.rerun()

with chat_col:
    if bot.exists(thread_id):
        for m in bot.snapshot(thread_id)["values"]["messages"]:
            st.chat_message("user" if m["role"] == "human" else "assistant").write(m["content"])

    if bot.exists(thread_id) and bot.pending_approval(thread_id):
        action = bot.snapshot(thread_id)["values"].get("proposed_action")
        st.warning("The assistant wants to write to the ticket database. Approve?")
        st.code(json.dumps(action, indent=2), language="json")
        a, r = st.columns(2)
        if a.button("Approve", type="primary"):
            bot.decide(thread_id, True, "streamlit-user")
            st.session_state.current_node = "execute_action"
            st.rerun()
        if r.button("Reject"):
            bot.decide(thread_id, False, "streamlit-user")
            st.session_state.current_node = "human_approval (rejected)"
            st.rerun()
    elif prompt := st.chat_input(
        "Ask about billing, refunds, passwords... or 'create a ticket: ...'"
    ):
        st.chat_message("user").write(prompt)
        with st.status("Running graph...", expanded=True) as status:
            for node, update in bot.stream_ask(prompt, thread_id):
                st.session_state.current_node = node
                grade = update.get("doc_grade") if isinstance(update, dict) else None
                st.write(f"node `{node}`" + (f" -> grade **{grade}**" if grade else ""))
                render_panel()
            status.update(label="Done", state="complete")
        st.rerun()

with st.expander("Graph diagram (generated from graph.get_graph())", expanded=False):
    st.graphviz_chart(graph_dot(bot))
    st.caption("Mermaid source from graph.get_graph().draw_mermaid():")
    st.code(bot.mermaid(), language="text")
