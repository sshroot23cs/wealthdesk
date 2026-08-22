"""
app.py
------
STARTER FILE -- Session 13: Streamlit Frontend + Human-in-the-Loop.

What is already provided (no changes needed):
  - compliance_badge()    returns a display badge string for compliance_status
  - format_route_label()  formats the routing info into one line
  - _init_session()       initialises graph + session state on first load
  - _sidebar()            renders the sidebar with agent descriptions
  - _render_history()     renders previous chat turns
  - _handle_hitl()        shows the HITL approval form when compliance revision needed
  - main()                wires everything together

Run when done:
    streamlit run app.py   (from inside s13/starter/)
"""
import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
load_dotenv()

from wealthdesk.agent import build_graph  # noqa: E402


def build_input_state(message: str) -> dict:
    return {
        "customer_message": message,
        "response": "",
        "specialist": "",
        "retrieved_docs": [],
        "compliance_status": "",
    }


def get_thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def compliance_badge(status: str) -> str:
    # TODO 3: Return human-readable badge for compliance status.
    # PASS → "✅ Compliant", REVISED → "⚠️ Revised", FAIL* → "❌ Violation", else ""
    if status == "PASS":
        return "✅ Compliant"
    elif status == "REVISED":
        return "⚠️ Revised"
    elif status == "FAIL":
        return "❌ Violation"
    else:
        return ""
    
def needs_human_review(result: dict) -> bool:
    return result.get("compliance_status") == "REVISED"


def format_route_label(result: dict) -> str:
    specialist = result.get("specialist", "")
    compliance_status = result.get("compliance_status", "")
    badge = compliance_badge(compliance_status)
    
    if badge:
        return f"Route: {specialist} | {badge}"
    else:
        return f"Route: {specialist}"


def _init_session() -> None:
    if "graph" not in st.session_state:
        from langgraph.checkpoint.memory import MemorySaver
        st.session_state.graph     = build_graph(checkpointer=MemorySaver())
        st.session_state.thread_id = str(uuid4())
        st.session_state.messages  = []
        st.session_state.routes    = []


def _sidebar() -> None:
    with st.sidebar:
        st.header("🏦 WealthDesk")
        st.caption("BNB Customer Assistant")
        st.divider()
        if st.button("🔄 New Conversation", use_container_width=True):
            for key in ["graph", "thread_id", "messages", "routes", "pending_hitl"]:
                st.session_state.pop(key, None)
            st.rerun()
        if "thread_id" in st.session_state:
            st.caption(f"Session: {st.session_state.thread_id[:8]}…")
        st.divider()
        st.subheader("Agents")
        st.markdown(
            "- **Supervisor** — classifies query\n"
            "- **Documents Agent** — handles document queries\n"
            "- **Rates Agent** — handles rates & policy queries\n"
            "- **Compliance Agent** — SEBI rules check\n"
            "- **Human-in-the-Loop** — reviews revisions"
        )


def _render_history() -> None:
    messages = st.session_state.get("messages", [])
    routes   = st.session_state.get("routes",   [])
    assistant_idx = 0
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if assistant_idx < len(routes):
                st.caption(routes[assistant_idx])
            assistant_idx += 1


def _handle_hitl() -> bool:
    if "pending_hitl" not in st.session_state:
        return False
    pending = st.session_state.pending_hitl
    st.warning(
        "⚠️ **Compliance Review Required** — The Compliance Agent revised this response. "
        "Please review and approve before sending to the customer."
    )
    with st.form("hitl_approval"):
        edited    = st.text_area("Review and edit the response if needed:", value=pending["response"], height=220)
        col1, col2 = st.columns(2)
        approved  = col1.form_submit_button("✅ Approve & Send", use_container_width=True)
        discarded = col2.form_submit_button("❌ Discard",         use_container_width=True)
    if approved:
        st.session_state.messages.append({"role": "assistant", "content": edited})
        st.session_state.routes.append(pending["route_label"])
        del st.session_state.pending_hitl
        st.rerun()
    elif discarded:
        del st.session_state.pending_hitl
        st.rerun()
    return True


def main() -> None:
    st.set_page_config(page_title="WealthDesk | Bharat National Bank", page_icon="🏦", layout="wide")
    st.title("🏦 WealthDesk | Bharat National Bank")
    st.caption("AI-powered wealth assistant — Session 13: Streamlit UI + Human-in-the-Loop")

    _init_session()
    _sidebar()
    _render_history()

    hitl_active = _handle_hitl()

    if not hitl_active:
        prompt = st.chat_input("Ask about BNB deposits, home loans, or investment options…")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.spinner("WealthDesk is thinking…"):
                result = st.session_state.graph.invoke(
                    build_input_state(prompt),
                    config=get_thread_config(st.session_state.thread_id),
                )

            route_label = format_route_label(result)

            if needs_human_review(result):
                st.session_state.pending_hitl = {
                    "response":    result["response"],
                    "route_label": route_label,
                }
                st.rerun()
            else:
                response = result["response"]
                with st.chat_message("assistant"):
                    st.markdown(response)
                st.caption(route_label)
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.session_state.routes.append(route_label)


if __name__ == "__main__":
    main()
