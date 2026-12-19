# AgentFlow-HITL

A production-structured, JWT-authenticated **Agentic Hybrid-RAG, Web-Search & Human-in-the-Loop (HITL) Email Action Assistant** built with **LangGraph**, **FastAPI**, **Two-Stage Hybrid Retrieval (FAISS + BM25 + RRF + Re-Ranking)**, **Tavily Web Search**, **LangGraph State Interrupts (HITL Email Approval)**, **Groq-to-Gemini LLM failover**, **XML/PII Guardrails**, and a **decoupled thin Streamlit client**.

## Live Deployment

- **Web App (Streamlit UI):** [[https://agentflow-langgraph.streamlit.app](https://agentflow-hitl-k6z3a9ec4h8xx6xr2jutph.streamlit.app/)](https://agentflow-hitl-k6z3a9ec4h8xx6xr2jutph.streamlit.app/) *(Demo login: `demo` / `agentflow123`)*
- **API Docs (FastAPI Swagger):** https://agentflow-hitl-api.onrender.com/docs
- **Health Check:** https://agentflow-hitl-api.onrender.com/health
- **Demo Account:** `demo` / `agentflow123`

> **Note:** The FastAPI backend runs on Render's free tier (512 MB RAM) using lightweight CPU search libraries (`FastEmbed` + lazy-loaded `FlashRank`) with low-RAM batched indexing. If the container sleeps after inactivity, the first request may take ~45–50 seconds.

## Architecture

```mermaid
flowchart TD
    UI[Thin Streamlit Client<br/>streamlit_app.py] -->|HTTP + Bearer JWT| AUTH[FastAPI Auth & PII Guardrail]
    AUTH -->|user::thread_id| ROUTER[LangGraph Router Node<br/>Pydantic RouteDecision]
    ROUTER -->|rag| RAG[Hybrid Retriever<br/>pdfplumber + FAISS + BM25 -> RRF -> FlashRank]
    ROUTER -->|web_search| WEB[Web Search Node<br/>Tavily API + DuckDuckGo Fallback]
    ROUTER -->|direct| DIRECT[Direct Node]
    RAG -->|low confidence & retries < 1| WEB
    RAG -->|XML-isolated context| GEN[Generate Node<br/>Grounded Citations + Abstention]
    WEB --> GEN
    DIRECT --> GEN
    GEN --> MEM[(SQLite Checkpointer<br/>Per-User Isolated Memory)]
    GEN --> OUT[QueryResponse JSON<br/>answer, route, citations, retrieval_ms, latency_ms]

    OUT -->|Optional: Draft Email| DRAFT[HITL Email Node<br/>draft_email + Secret Guardrail]
    DRAFT -->|LangGraph interrupt_before| PAUSE{Human Review & Edit<br/>To / Reply-To / Subject / Body}
    PAUSE -->|POST /email/approve| SEND[send_email Node<br/>Gmail HTTPS Webhook / Brevo / Safe Dry-Run]
    PAUSE -->|Reject| CANCEL[Cancelled Safely]
```

## Key Engineering Features

- **Human-in-the-Loop (HITL) Email Action Workflow (`app/email_agent.py`, `app/api.py`):**
  - Converts any grounded Q&A turn into a tailored plain-text email using the existing Groq-to-Gemini LLM failover.
  - Compiles a dedicated 2-node LangGraph workflow with `interrupt_before=["send_email"]`, persisting paused drafts in SQLite (`email::username::draft_id`) so a human can review, edit (`To`, `Reply-To`, `Subject`, `Body`), approve, or reject before execution (`POST /email/draft` → `POST /email/approve`).
  - Supports live delivery over HTTPS port 443 via a **Google Apps Script Gmail Webhook** (`EMAIL_WEBHOOK_URL` + `EMAIL_WEBHOOK_SECRET`), optional Brevo fallback, or safe **Dry-Run** simulation—complete with `<Name> via AgentFlow` display-name formatting, `Reply-To` inbox routing, outbound secret redaction, and per-user hourly rate limiting.
- **Decoupled FastAPI Backend + Thin Streamlit UI (`app/api.py`, `streamlit_app.py`):** All agent state, retrieval, HITL interrupts, guardrails, and auth live strictly inside FastAPI. Streamlit acts purely as a thin HTTP client over REST.
- **JWT Authentication & Per-User Memory Isolation (`app/auth.py`, `app/api.py`):** Stateless HS256 JWT tokens (`PyJWT`) with PBKDF2-HMAC-SHA256 salted password hashing and `username::thread_id` SQLite checkpoint isolation.
- **Low-RAM Two-Stage Hybrid Retrieval (`app/retriever.py`):**
  - *Memory-Safe Ingestion:* Table-aware `pdfplumber` parsing (with per-page cache flushing) for tabular fee schedules, paired with `PyPDFLoader` for long prose manuals, near-duplicate chunk filtering, and plural-normalized BM25 tokenization.
  - *Stage 1 (Recall):* Vector search (`FAISS` + lightweight CPU `FastEmbed`, `batch_size=8`) merged with sparse keyword search (`BM25Okapi`) via **Reciprocal Rank Fusion (`k=60`)**.
  - *Stage 2 (Precision):* Lazy-loaded CPU `FlashRank` second-stage re-ranking running comfortably inside Render's 512 MB RAM tier.
  - *Incremental Indexing:* Live PDF upload (`POST /upload`) appends only the new document's embeddings (`add_pdf`).
- **Guardrails & Prompt-Injection Defense (`app/guardrails.py`, `app/graph.py`):** Regex PII/secret redaction on prompts and outbound email drafts, `<untrusted_context>` XML delimiters, strict citation grounding, and explicit abstention when evidence is missing.

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
cp .env.example .env  # Add GROQ_API_KEY, GOOGLE_API_KEY (optional: TAVILY_API_KEY, EMAIL_WEBHOOK_URL, EMAIL_WEBHOOK_SECRET)
```

### 2. Run Backend (Terminal 1)
```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000
```
Swagger UI is live at `http://127.0.0.1:8000/docs`.

### 3. Run Thin Streamlit Client (Terminal 2)
```bash
streamlit run streamlit_app.py
```
Sign in with the seeded demo account (`demo` / `agentflow123`) or create a new account.

### 4. Run Unit Tests & Benchmarks
```bash
pytest -v
python eval.py --retrieval-only
```
