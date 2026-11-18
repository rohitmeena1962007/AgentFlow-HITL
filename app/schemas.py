from typing import Literal
from pydantic import BaseModel, Field, field_validator

EMAIL_REGEX = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"


class RouteDecision(BaseModel):
    """Structured output enforced on the router LLM node."""
    route: Literal["rag", "web_search", "direct"] = Field(
        description="Use 'rag' for internal documents, 'web_search' for recent/live facts, 'direct' for greetings or follow-ups answerable from chat history."
    )
    reason: str = Field(
        description="One-sentence justification for choosing this route."
    )


class EmailDraftOutput(BaseModel):
    """Structured output enforced on the HITL email drafting LLM node."""
    subject: str = Field(description="Clear, concise email subject line.")
    body: str = Field(description="Polite, plain-text email body grounded strictly in the provided context.")


class AuthRequest(BaseModel):
    """Register / login credentials payload."""
    username: str = Field(..., min_length=3, max_length=40, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(..., min_length=6, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str = "user"


class UserInfo(BaseModel):
    username: str
    role: str = "user"


class QueryRequest(BaseModel):
    """Incoming FastAPI payload."""
    query: str = Field(..., min_length=2, max_length=1000)
    thread_id: str = Field(default="default-session", min_length=1, max_length=100)


class Citation(BaseModel):
    source: str
    snippet: str


class QueryResponse(BaseModel):
    """Strict outgoing response contract."""
    answer: str
    route_taken: Literal["rag", "web_search", "direct"]
    route_reason: str = ""
    citations: list[Citation] = Field(default_factory=list)
    retrieval_ms: float | None = None
    latency_ms: float
    fallback_used: bool = False
    pii_redacted: list[str] = Field(default_factory=list)
    provider_used: str


class EmailDraftRequest(BaseModel):
    """Request to draft a grounded email from a prior Q&A turn (pauses at HITL checkpoint)."""
    original_query: str = Field(..., min_length=1, max_length=1500)
    original_answer: str = Field(..., min_length=1, max_length=8000)
    recipient_email: str = Field(..., pattern=EMAIL_REGEX, max_length=254)
    instruction: str = Field(..., min_length=3, max_length=600)
    sender_name: str = Field(default="", max_length=80)
    reply_to_email: str | None = Field(default=None, pattern=EMAIL_REGEX, max_length=254)

    @field_validator("reply_to_email", mode="before")
    @classmethod
    def _empty_reply_to_none(cls, v):
        if isinstance(v, str) and not v.strip():
            return None
        return v.strip() if isinstance(v, str) else v


class EmailDraftResponse(BaseModel):
    """Paused HITL email draft waiting for human review and approval."""
    draft_id: str
    status: Literal["awaiting_approval"] = "awaiting_approval"
    recipient_email: str
    reply_to_email: str | None = None
    sender_display_name: str = ""
    subject: str
    body: str
    pii_warnings: list[str] = Field(default_factory=list)
    delivery_mode: Literal["gmail_webhook", "brevo", "dry_run"]
    latency_ms: float


class EmailApprovalRequest(BaseModel):
    """Human decision to approve (with optional edits) or reject a paused HITL email draft."""
    draft_id: str = Field(..., min_length=3, max_length=80)
    approved: bool
    recipient_email: str | None = Field(default=None, pattern=EMAIL_REGEX, max_length=254)
    reply_to_email: str | None = Field(default=None, pattern=EMAIL_REGEX, max_length=254)
    subject: str | None = Field(default=None, min_length=1, max_length=250)
    body: str | None = Field(default=None, min_length=1, max_length=8000)

    @field_validator("reply_to_email", mode="before")
    @classmethod
    def _empty_reply_to_none(cls, v):
        if isinstance(v, str) and not v.strip():
            return None
        return v.strip() if isinstance(v, str) else v


class EmailApprovalResponse(BaseModel):
    """Outcome after resuming or rejecting the paused LangGraph HITL checkpoint."""
    draft_id: str
    status: Literal["sent", "sent_dry_run", "rejected", "failed"]
    recipient_email: str
    reply_to_email: str | None = None
    subject: str
    body: str
    delivery_mode: Literal["gmail_webhook", "brevo", "dry_run", "none"]
    detail: str
    pii_warnings: list[str] = Field(default_factory=list)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[HistoryMessage] = Field(default_factory=list)


class ThreadListResponse(BaseModel):
    threads: list[str] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    documents: list[str] = Field(default_factory=list)
    total_chunks: int = 0
