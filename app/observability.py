import os


def get_langfuse_callbacks(user_id: str | None = None, session_id: str | None = None) -> list:
    """
    Returns a Langfuse LangChain CallbackHandler when LANGFUSE_PUBLIC_KEY and
    LANGFUSE_SECRET_KEY are configured in .env; gracefully returns [] otherwise.
    """
    pub = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sec = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not pub or not sec:
        return []

    handler_cls = None
    try:
        from langfuse.langchain import CallbackHandler as _Handler
        handler_cls = _Handler
    except Exception:
        try:
            from langfuse.callback import CallbackHandler as _Handler
            handler_cls = _Handler
        except Exception:
            return []

    try:
        return [handler_cls()]
    except TypeError:
        try:
            return [
                handler_cls(
                    public_key=pub,
                    secret_key=sec,
                    host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
                    user_id=user_id,
                    session_id=session_id,
                )
            ]
        except Exception:
            return []
