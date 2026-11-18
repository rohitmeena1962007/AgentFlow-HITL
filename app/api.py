import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage

from app.auth import (
    authenticate_user,
    create_access_token,
    get_current_user,
    init_auth_db,
    register_user,
)
from app.email_agent import (
    create_email_draft,
    get_email_delivery_mode,
    resolve_email_draft,
)
from app.graph import (
    _get_retriever,
    add_pdf_to_retriever,
    agent_graph,
    delete_user_thread,
    get_user_thread_history,
    list_user_threads,
    reload_retriever,
    scoped_thread_id,
)
from app.guardrails import redact_pii
from app.observability import get_langfuse_callbacks
from app.retriever import DATA_DIR
from app.schemas import (
    AuthRequest,
    Citation,
    DocumentListResponse,
    EmailApprovalRequest,
    EmailApprovalResponse,
    EmailDraftRequest,
    EmailDraftResponse,
    HistoryMessage,
    HistoryResponse,
    QueryRequest,
    QueryResponse,
    ThreadListResponse,
    TokenResponse,
    UserInfo,
)

MAX_UPLOAD_BYTES = 2 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize SQLite auth table and preload FAISS + BM25 + FlashRank once at startup
    init_auth_db()
    _get_retriever()
    yield


app = FastAPI(
    title="AgentFlow-LangGraph",
    description="JWT-authenticated Stateful Hybrid-RAG, Web-Search & HITL Email Agent API with Groq-to-Gemini failover.",
    version="2.1.0",
    lifespan=lifespan,
)

cors_origins = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "*").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "service": "AgentFlow-LangGraph API",
        "docs": "/docs",
        "health": "/health",
        "ui": "Run `streamlit run streamlit_app.py` for the decoupled Python UI.",
    }


@app.get("/health")
def health_check():
    retriever = _get_retriever()
    return {
        "status": "ok",
        "service": "agentflow-langgraph",
        "auth": "jwt-hs256",
        "hitl_email": True,
        "email_delivery_mode": get_email_delivery_mode(),
        "documents": len(retriever.list_documents()),
        "chunks": len(retriever.chunks),
    }


@app.post("/auth/register", response_model=TokenResponse)
def register(payload: AuthRequest):
    user = register_user(payload.username, payload.password)
    token = create_access_token(user)
    return TokenResponse(access_token=token, username=user.username, role=user.role)


@app.post("/auth/login", response_model=TokenResponse)
def login(payload: AuthRequest):
    user = authenticate_user(payload.username, payload.password)
    token = create_access_token(user)
    return TokenResponse(access_token=token, username=user.username, role=user.role)


@app.get("/auth/me", response_model=UserInfo)
def me(current_user: UserInfo = Depends(get_current_user)):
    return current_user


@app.post("/query", response_model=QueryResponse)
def query_agent(req: QueryRequest, current_user: UserInfo = Depends(get_current_user)):
    start = time.perf_counter()
    clean_query, pii_flags = redact_pii(req.query)

    full_tid = scoped_thread_id(current_user.username, req.thread_id)
    callbacks = get_langfuse_callbacks(user_id=current_user.username, session_id=full_tid)
    config = {"configurable": {"thread_id": full_tid}}
    if callbacks:
        config["callbacks"] = callbacks

    try:
        result = agent_graph.invoke(
            {"messages": [HumanMessage(content=clean_query)]},
            config=config,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}")

    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
    citations = [
        Citation(source=c["source"], snippet=c["snippet"])
        for c in result.get("citations", [])
    ]

    return QueryResponse(
        answer=result["messages"][-1].content,
        route_taken=result.get("route", "direct"),
        route_reason=result.get("route_reason", ""),
        citations=citations,
        retrieval_ms=result.get("retrieval_ms"),
        latency_ms=elapsed_ms,
        fallback_used=result.get("fallback_count", 0) > 0 and result.get("retrieval_ms") is not None,
        pii_redacted=pii_flags,
        provider_used="groq (fallback: gemini)",
    )


@app.post("/email/draft", response_model=EmailDraftResponse)
def draft_email_endpoint(
    req: EmailDraftRequest,
    current_user: UserInfo = Depends(get_current_user),
):
    """Generate a grounded email draft and pause at the LangGraph HITL interrupt before sending."""
    try:
        data = create_email_draft(current_user.username, req)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Email drafting failed: {exc}")
    return EmailDraftResponse(**data)


@app.post("/email/approve", response_model=EmailApprovalResponse)
def approve_email_endpoint(
    req: EmailApprovalRequest,
    current_user: UserInfo = Depends(get_current_user),
):
    """Approve (with optional human edits) or reject a paused HITL email checkpoint."""
    try:
        data = resolve_email_draft(current_user.username, req)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Email approval failed: {exc}")
    return EmailApprovalResponse(**data)


@app.get("/threads", response_model=ThreadListResponse)
def get_threads(current_user: UserInfo = Depends(get_current_user)):
    return ThreadListResponse(threads=list_user_threads(current_user.username))


@app.get("/history/{thread_id}", response_model=HistoryResponse)
def get_history(thread_id: str, current_user: UserInfo = Depends(get_current_user)):
    msgs = [HistoryMessage(**m) for m in get_user_thread_history(current_user.username, thread_id)]
    return HistoryResponse(thread_id=thread_id, messages=msgs)


@app.delete("/threads/{thread_id}")
def remove_thread(thread_id: str, current_user: UserInfo = Depends(get_current_user)):
    delete_user_thread(current_user.username, thread_id)
    return {"status": "deleted", "thread_id": thread_id}


@app.get("/documents", response_model=DocumentListResponse)
def get_documents():
    retriever = _get_retriever()
    return DocumentListResponse(
        documents=retriever.list_documents(),
        total_chunks=len(retriever.chunks),
    )


@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    current_user: UserInfo = Depends(get_current_user),
):
    safe_name = Path(file.filename or "").name
    if not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="PDF exceeds 2 MB size limit.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_DIR / safe_name
    existed_before = dest.exists()
    dest.write_bytes(data)

    try:
        total_chunks = reload_retriever() if existed_before else add_pdf_to_retriever(dest)
    except Exception as exc:
        if not existed_before and dest.exists():
            dest.unlink()
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}")

    return {
        "status": "indexed",
        "filename": safe_name,
        "uploaded_by": current_user.username,
        "total_chunks": total_chunks,
    }
