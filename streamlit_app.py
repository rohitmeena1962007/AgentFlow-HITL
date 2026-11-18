"""
Thin Streamlit UI client for AgentFlow-LangGraph.
All AI/ML logic (LangGraph, FAISS+BM25+FlashRank, HITL Email Interrupts, JWT auth,
SQLite memory) lives strictly inside the decoupled FastAPI backend (`app/api.py`).
"""

import html
import os
import re
import uuid

import requests
import streamlit as st

API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

STARTERS = [
    ("RAG • Attendance", "What is the minimum attendance requirement for undergraduate students?"),
    ("RAG • DASA Fees", "Show the B.Tech fee structure for DASA and ICCR students."),
    ("Web Search • Live", "What is the latest Nifty 50 price today?"),
    ("Memory • Direct", "Hi, my name is Rohit and I am preparing for AI/ML Engineer interviews."),
]

st.set_page_config(
    page_title="AgentFlow — Hybrid RAG & HITL Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container { padding-top: 2rem !important; padding-bottom: 2.5rem !important; max-width: 980px; }
.af-header { padding-bottom: 0.85rem; margin-bottom: 1.1rem; border-bottom: 1px solid #e2e8f0; }
.af-title-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.af-title { font-size: 1.65rem; font-weight: 700; color: #0f172a; letter-spacing: -0.02em; margin: 0; }
.af-session-pill { font-family: ui-monospace, monospace; font-size: 0.76rem; font-weight: 600; color: #475569; background: #f1f5f9; border: 1px solid #e2e8f0; padding: 3px 9px; border-radius: 999px; }
.af-subtitle { margin-top: 0.35rem; font-size: 0.84rem; color: #64748b; }
.af-brand { font-size: 1.45rem; font-weight: 750; color: #0f172a; letter-spacing: -0.02em; }
.af-brand-sub { font-size: 0.78rem; color: #64748b; margin-bottom: 0.85rem; }
.af-status { display: flex; align-items: center; gap: 8px; padding: 8px 11px; border-radius: 8px; font-size: 0.82rem; font-weight: 600; }
.af-status-ok { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
.af-status-err { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
.af-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
.af-dot-ok { background: #10b981; }
.af-dot-err { background: #ef4444; }
.af-doc-item { font-size: 0.8rem; color: #334155; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px; padding: 5px 9px; margin-bottom: 6px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.af-trace-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 0.55rem; }
.af-pill { font-family: ui-monospace, monospace; font-size: 0.72rem; font-weight: 700; padding: 2px 9px; border-radius: 999px; }
.af-pill-rag { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
.af-pill-web { background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }
.af-pill-direct { background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }
.af-pill-fallback { background: #fffbeb; color: #b45309; border: 1px solid #fde68a; }
.af-pill-pii { background: #fdf2f8; color: #be185d; border: 1px solid #fbcfe8; }
.af-pill-hitl { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
.af-metric { font-family: ui-monospace, monospace; font-size: 0.74rem; color: #64748b; }
.af-hitl-banner { background: #fffbeb; border: 1px solid #fcd34d; border-radius: 10px; padding: 10px 14px; margin: 0.5rem 0 0.75rem 0; font-size: 0.85rem; color: #78350f; }
[data-testid="stMain"] .stButton > button { text-align: left; justify-content: flex-start; border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.7rem 0.95rem; background: #ffffff; transition: all 0.15s ease; }
[data-testid="stMain"] .stButton > button:hover { border-color: #94a3b8; box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06); transform: translateY(-1px); }
[data-testid="stChatMessage"] table { width: 100%; border-collapse: collapse; font-size: 0.9rem; margin: 0.6rem 0; }
[data-testid="stChatMessage"] th { background: #f8fafc; color: #0f172a; font-weight: 600; text-align: left; }
[data-testid="stChatMessage"] th, [data-testid="stChatMessage"] td { border: 1px solid #e2e8f0; padding: 7px 11px; }
[data-testid="stExpander"] { border: 1px solid #e2e8f0; border-radius: 8px; background: #f8fafc; }
</style>
"""


def _new_thread_id() -> str:
    return f"session-{uuid.uuid4().hex[:6]}"


def _headers() -> dict[str, str]:
    token = st.session_state.get("jwt_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _safe_markdown(text: str) -> str:
    """Escape bare '$' signs so currency figures like 'US$ 8,000' don't trigger LaTeX math."""
    return re.sub(r"(?<!\\)\$", lambda _: r"\$", text or "")


def _error_detail(res: requests.Response, fallback: str = "Request failed.") -> str:
    try:
        detail = res.json().get("detail", res.text or fallback)
        return str(detail)
    except ValueError:
        return res.text[:240] or fallback


def _init_state() -> None:
    defaults = {
        "jwt_token": None,
        "username": None,
        "role": None,
        "thread_id": _new_thread_id(),
        "messages": [],
        "pending_prompt": None,
        "active_email_draft": None,
        "last_email_outcome": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _logout() -> None:
    st.session_state.jwt_token = None
    st.session_state.username = None
    st.session_state.role = None
    st.session_state.thread_id = _new_thread_id()
    st.session_state.messages = []
    st.session_state.active_email_draft = None
    st.session_state.last_email_outcome = None


def _load_thread_history(tid: str) -> None:
    st.session_state.thread_id = tid
    st.session_state.active_email_draft = None
    st.session_state.last_email_outcome = None
    try:
        res = requests.get(f"{API_BASE}/history/{tid}", headers=_headers(), timeout=15)
        if res.status_code == 401:
            _logout()
            return
        if res.ok:
            st.session_state.messages = res.json().get("messages", [])
        else:
            st.session_state.messages = []
    except requests.RequestException:
        st.session_state.messages = []


def _fetch_health() -> dict | None:
    try:
        res = requests.get(f"{API_BASE}/health", timeout=8)
        return res.json() if res.ok else None
    except requests.RequestException:
        return None


def _render_trace(meta: dict) -> None:
    route_raw = (meta.get("route_taken") or "direct").lower()
    route_label = html.escape(route_raw.replace("_", " ").upper())

    if route_raw == "rag":
        pill_cls = "af-pill-rag"
    elif route_raw == "web_search":
        pill_cls = "af-pill-web"
    else:
        pill_cls = "af-pill-direct"

    badges = [f'<span class="af-pill {pill_cls}">ROUTE: {route_label}</span>']

    if meta.get("fallback_used"):
        badges.append('<span class="af-pill af-pill-fallback">RAG → WEB FALLBACK</span>')

    if meta.get("pii_redacted"):
        pii_list = html.escape(", ".join(meta["pii_redacted"]))
        badges.append(f'<span class="af-pill af-pill-pii">PII MASKED: {pii_list}</span>')

    metrics = []
    if meta.get("retrieval_ms") is not None:
        metrics.append(f"Retrieval {meta['retrieval_ms']} ms")
    if meta.get("latency_ms") is not None:
        metrics.append(f"Total {meta['latency_ms'] / 1000:.2f} s")

    if metrics:
        badges.append(f'<span class="af-metric">{" • ".join(metrics)}</span>')

    st.markdown(f'<div class="af-trace-bar">{"".join(badges)}</div>', unsafe_allow_html=True)

    citations = meta.get("citations") or []
    reason = meta.get("route_reason") or ""
    if citations or reason:
        with st.expander(f"Agent Trace & Citations ({len(citations)})"):
            if reason:
                st.markdown(f"**Router decision:** {_safe_markdown(reason)}")
            if meta.get("provider_used"):
                st.markdown(f"**LLM Provider:** `{meta['provider_used']}`")
            if citations:
                st.markdown("**Retrieved Sources:**")
                for c in citations:
                    snippet = _safe_markdown(c.get("snippet", ""))
                    st.markdown(f"- **`{c.get('source', 'source')}`** — {snippet}")


def _render_email_composer(msg_idx: int, user_query: str, assistant_answer: str) -> None:
    """Compact expander under an assistant response to trigger the HITL email draft."""
    with st.expander("✉️ Draft & Send Email from this Response (Human-in-the-Loop)"):
        with st.form(key=f"email_draft_form_{msg_idx}"):
            col1, col2 = st.columns([3, 2])
            recipient = col1.text_input(
                "Recipient Email",
                placeholder="e.g., dean@mnit.ac.in",
                key=f"recip_{msg_idx}",
            )
            sender_name = col2.text_input(
                "Your Name (optional)",
                value="",
                placeholder="e.g., Rohit Meena",
                key=f"sender_{msg_idx}",
            )
            reply_to = st.text_input(
                "Your Email for Replies — Reply-To (optional)",
                value="",
                placeholder="e.g., yourname@gmail.com (recipient replies go straight to your inbox)",
                key=f"reply_to_{msg_idx}",
            )
            instruction = st.text_area(
                "Purpose / Instructions for the LLM",
                placeholder="e.g., Politely request clarification on medical leave attendance relaxation citing this policy.",
                height=80,
                key=f"instr_{msg_idx}",
            )
            draft_clicked = st.form_submit_button(
                "Generate Draft (Pauses for Human Review)",
                type="primary",
                use_container_width=True,
            )

        if draft_clicked:
            if not recipient.strip() or not instruction.strip():
                st.warning("Please enter both a recipient email address and your purpose/instructions.")
                return
            with st.spinner("Drafting grounded email & pausing at LangGraph HITL checkpoint..."):
                try:
                    res = requests.post(
                        f"{API_BASE}/email/draft",
                        headers=_headers(),
                        json={
                            "original_query": user_query or "Previous conversation context",
                            "original_answer": assistant_answer,
                            "recipient_email": recipient.strip(),
                            "instruction": instruction.strip(),
                            "sender_name": sender_name.strip(),
                            "reply_to_email": reply_to.strip() or None,
                        },
                        timeout=60,
                    )
                except requests.RequestException as exc:
                    st.error(f"Connection error calling `/email/draft`: {exc}")
                    return

            if res.status_code == 401:
                _logout()
                st.warning("Session expired. Please sign in again.")
                st.rerun()

            if not res.ok:
                st.error(f"Draft failed ({res.status_code}): {_error_detail(res)}")
                return

            st.session_state.active_email_draft = res.json()
            st.session_state.last_email_outcome = None
            st.rerun()


def _render_hitl_approval_card() -> None:
    """Render the editable Human-in-the-Loop approval panel for a paused email checkpoint."""
    draft = st.session_state.get("active_email_draft")
    if not draft:
        return

    draft_id = draft["draft_id"]
    display_name = draft.get("sender_display_name") or "AgentFlow Assistant"
    delivery_mode = draft.get("delivery_mode")
    if delivery_mode == "gmail_webhook":
        mode_label = "LIVE DELIVERY (Gmail HTTPS Webhook)"
    elif delivery_mode == "brevo":
        mode_label = "LIVE DELIVERY (Brevo HTTPS)"
    else:
        mode_label = "DRY-RUN SIMULATION (Set EMAIL_WEBHOOK_URL for live send)"

    st.markdown(
        f'<div class="af-hitl-banner">'
        f'<span class="af-pill af-pill-hitl">HITL PAUSED • AWAITING APPROVAL</span> '
        f'&nbsp;<strong>Checkpoint:</strong> <code>{html.escape(draft_id)}</code> '
        f'&nbsp;•&nbsp; <strong>From:</strong> {html.escape(display_name)} '
        f'&nbsp;•&nbsp; <strong>Mode:</strong> {html.escape(mode_label)}'
        f'</div>',
        unsafe_allow_html=True,
    )

    if draft.get("pii_warnings"):
        st.warning(f"Outbound secret guardrail triggered: {', '.join(draft['pii_warnings'])}")

    with st.container(border=True):
        st.markdown("#### Review & Edit Email Before Sending")
        st.caption(
            "LangGraph execution is paused right before `send_email`. "
            "Edit any field below and click **Approve & Send** to resume the checkpoint, or **Reject** to cancel."
        )
        col_to, col_rt = st.columns(2)
        edited_to = col_to.text_input("To", value=draft.get("recipient_email", ""), key=f"hitl_to_{draft_id}")
        edited_reply_to = col_rt.text_input(
            "Reply-To (optional)",
            value=draft.get("reply_to_email") or "",
            placeholder="Replies route to this email",
            key=f"hitl_reply_to_{draft_id}",
        )
        edited_subject = st.text_input("Subject", value=draft.get("subject", ""), key=f"hitl_subj_{draft_id}")
        edited_body = st.text_area("Body", value=draft.get("body", ""), height=220, key=f"hitl_body_{draft_id}")

        col_ok, col_no = st.columns(2)
        approve_btn = col_ok.button(
            "✅ Approve & Send Email",
            type="primary",
            use_container_width=True,
            key=f"hitl_approve_{draft_id}",
        )
        reject_btn = col_no.button(
            "❌ Reject & Discard Draft",
            use_container_width=True,
            key=f"hitl_reject_{draft_id}",
        )

        if approve_btn or reject_btn:
            approved = bool(approve_btn)
            spinner_text = "Resuming LangGraph checkpoint & dispatching email..." if approved else "Canceling paused checkpoint..."
            with st.spinner(spinner_text):
                try:
                    payload = {
                        "draft_id": draft_id,
                        "approved": approved,
                        "recipient_email": edited_to.strip() if approved else None,
                        "subject": edited_subject.strip() if approved else None,
                        "body": edited_body.strip() if approved else None,
                    }
                    if approved:
                        payload["reply_to_email"] = edited_reply_to.strip() or None
                    res = requests.post(
                        f"{API_BASE}/email/approve",
                        headers=_headers(),
                        json=payload,
                        timeout=30,
                    )
                except requests.RequestException as exc:
                    st.error(f"Connection error calling `/email/approve`: {exc}")
                    return

            if res.status_code == 401:
                _logout()
                st.warning("Session expired. Please sign in again.")
                st.rerun()

            if not res.ok:
                st.error(f"Action failed ({res.status_code}): {_error_detail(res)}")
                return

            st.session_state.last_email_outcome = res.json()
            st.session_state.active_email_draft = None
            st.rerun()


def _send_query(prompt: str) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(_safe_markdown(prompt))

    with st.chat_message("assistant"):
        with st.spinner("Routing & retrieving context..."):
            try:
                res = requests.post(
                    f"{API_BASE}/query",
                    headers=_headers(),
                    json={"query": prompt, "thread_id": st.session_state.thread_id},
                    timeout=90,
                )
            except requests.RequestException as exc:
                err_msg = f"Connection error calling FastAPI (`{API_BASE}`): {exc}"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})
                return

        if res.status_code == 401:
            _logout()
            st.warning("Session expired. Please sign in again.")
            st.rerun()

        if not res.ok:
            err_msg = f"Error ({res.status_code}): {_error_detail(res)}"
            st.error(err_msg)
            st.session_state.messages.append({"role": "assistant", "content": err_msg})
            return

        data = res.json()
        _render_trace(data)
        st.markdown(_safe_markdown(data["answer"]))
        st.session_state.messages.append(
            {"role": "assistant", "content": data["answer"], "meta": data}
        )
    st.rerun()


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_state()
    health = _fetch_health()

    with st.sidebar:
        st.markdown('<div class="af-brand">⚡ AgentFlow</div>', unsafe_allow_html=True)
        st.markdown('<div class="af-brand-sub">LangGraph • FastAPI • HITL • JWT</div>', unsafe_allow_html=True)

        if health:
            chunks = health.get("chunks", 0)
            email_mode = health.get("email_delivery_mode", "dry_run")
            st.markdown(
                f'<div class="af-status af-status-ok">'
                f'<span class="af-dot af-dot-ok"></span>'
                f'API Online • {chunks} chunks indexed</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"HITL Email Mode: `{email_mode}`")
        else:
            st.markdown(
                '<div class="af-status af-status-err">'
                '<span class="af-dot af-dot-err"></span>'
                'API Waking Up / Offline</div>',
                unsafe_allow_html=True,
            )
            st.caption("If hosted on Render free tier, wait ~30s and refresh.")

        st.divider()

        if not st.session_state.jwt_token:
            st.subheader("Sign In (JWT)")
            mode = st.radio(
                "Action",
                ["Sign In", "Create Account"],
                horizontal=True,
                label_visibility="collapsed",
            )
            with st.form("auth_form"):
                username = st.text_input("Username", value="demo" if mode == "Sign In" else "")
                password = st.text_input(
                    "Password",
                    value="agentflow123" if mode == "Sign In" else "",
                    type="password",
                )
                submitted = st.form_submit_button(mode, type="primary", use_container_width=True)

            st.caption("Seeded demo account: `demo` / `agentflow123`")

            if submitted:
                endpoint = "/auth/login" if mode == "Sign In" else "/auth/register"
                try:
                    res = requests.post(
                        f"{API_BASE}{endpoint}",
                        json={"username": username.strip(), "password": password},
                        timeout=15,
                    )
                    if res.ok:
                        data = res.json()
                        st.session_state.jwt_token = data["access_token"]
                        st.session_state.username = data["username"]
                        st.session_state.role = data["role"]
                        st.session_state.thread_id = _new_thread_id()
                        st.session_state.messages = []
                        st.session_state.active_email_draft = None
                        st.session_state.last_email_outcome = None
                        st.rerun()
                    else:
                        st.error(_error_detail(res, "Authentication failed."))
                except requests.RequestException:
                    st.error("Cannot reach FastAPI backend.")
        else:
            col_u, col_out = st.columns([3, 2])
            col_u.markdown(f"**{st.session_state.username}**  \n`JWT • {st.session_state.role}`")
            if col_out.button("Logout", use_container_width=True):
                _logout()
                st.rerun()

            if st.button("+ New Session", type="primary", use_container_width=True):
                st.session_state.thread_id = _new_thread_id()
                st.session_state.messages = []
                st.session_state.active_email_draft = None
                st.session_state.last_email_outcome = None
                st.rerun()

            st.subheader("Memory Threads")
            threads: list[str] = []
            try:
                t_res = requests.get(f"{API_BASE}/threads", headers=_headers(), timeout=8)
                if t_res.ok:
                    threads = t_res.json().get("threads", [])
            except requests.RequestException:
                pass

            if st.session_state.thread_id not in threads:
                threads = [st.session_state.thread_id] + threads

            selected = st.selectbox(
                "Active Thread",
                options=threads,
                index=threads.index(st.session_state.thread_id),
                label_visibility="collapsed",
            )
            if selected != st.session_state.thread_id:
                _load_thread_history(selected)
                st.rerun()

            if st.button("Delete Active Thread", use_container_width=True):
                try:
                    requests.delete(
                        f"{API_BASE}/threads/{st.session_state.thread_id}",
                        headers=_headers(),
                        timeout=8,
                    )
                except requests.RequestException:
                    pass
                st.session_state.thread_id = _new_thread_id()
                st.session_state.messages = []
                st.session_state.active_email_draft = None
                st.rerun()

            st.divider()

            st.subheader("Indexed PDFs")
            try:
                d_res = requests.get(f"{API_BASE}/documents", timeout=8)
                if d_res.ok:
                    for doc_name in d_res.json().get("documents", []):
                        safe_doc = html.escape(doc_name)
                        st.markdown(
                            f'<div class="af-doc-item" title="{safe_doc}">📄 {safe_doc}</div>',
                            unsafe_allow_html=True,
                        )
            except requests.RequestException:
                pass

            uploaded = st.file_uploader("Upload PDF & Re-index", type=["pdf"])
            if uploaded is not None and st.button("Index Uploaded PDF", use_container_width=True):
                with st.spinner("Uploading & updating FAISS + BM25..."):
                    try:
                        u_res = requests.post(
                            f"{API_BASE}/upload",
                            headers=_headers(),
                            files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                            timeout=120,
                        )
                        if u_res.ok:
                            info = u_res.json()
                            st.success(f"Indexed {info['filename']} ({info['total_chunks']} chunks)")
                            st.rerun()
                        else:
                            st.error(_error_detail(u_res, "Upload failed."))
                    except requests.RequestException as exc:
                        st.error(f"Upload failed: {exc}")

    safe_tid = html.escape(st.session_state.thread_id)
    st.markdown(
        f'<div class="af-header">'
        f'  <div class="af-title-row">'
        f'    <h1 class="af-title">AgentFlow Research Assistant</h1>'
        f'    <span class="af-session-pill">{safe_tid}</span>'
        f'  </div>'
        f'  <div class="af-subtitle">'
        f'    FAISS + BM25 (RRF) + Two-Stage Re-Ranking • Tavily Web Search • HITL Email Approval • XML/PII Guardrails • SQLite Per-User Memory'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.jwt_token:
        st.info("Sign in from the left sidebar (seeded demo: `demo` / `agentflow123`) to start chatting with per-user JWT session isolation.")
        return

    if not st.session_state.messages:
        cols = st.columns(2)
        for idx, (label, q) in enumerate(STARTERS):
            if cols[idx % 2].button(f"**{label}**  \n{q}", key=f"starter_{idx}", use_container_width=True):
                st.session_state.pending_prompt = q
                st.rerun()

    last_user_query = ""
    for idx, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            last_user_query = msg["content"]
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("meta"):
                _render_trace(msg["meta"])
            st.markdown(_safe_markdown(msg["content"]))
            if msg["role"] == "assistant":
                _render_email_composer(idx, last_user_query, msg["content"])

    # Show active HITL Email Approval Card if paused
    _render_hitl_approval_card()

    # Show most recent HITL email outcome banner
    outcome = st.session_state.get("last_email_outcome")
    if outcome:
        st_status = outcome.get("status")
        detail = outcome.get("detail", "")
        if st_status == "sent":
            st.success(f"✉️ {detail}")
        elif st_status == "sent_dry_run":
            st.success(f"✉️ {detail}")
        elif st_status == "rejected":
            st.info(f"🛑 {detail}")
        else:
            st.error(f"⚠️ {detail}")

    prompt = st.chat_input("Ask about UG regulations, fees, live web facts, or test multi-turn memory...")
    if not prompt and st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if prompt:
        _send_query(prompt)


if __name__ == "__main__":
    main()
