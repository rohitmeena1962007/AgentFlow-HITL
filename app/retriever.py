import gc
import pickle
import re
from pathlib import Path

import pdfplumber
from fastembed import TextEmbedding
from flashrank import Ranker, RerankRequest
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

DATA_DIR = Path("data")
INDEX_DIR = Path("faiss_index")

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "ms-marco-TinyBERT-L-2-v2"
TABLE_PDF_MAX_PAGES = 15


class FastEmbedWrapper(Embeddings):
    """Lightweight CPU embeddings wrapper for LangChain FAISS (low-RAM batching)."""

    def __init__(self, model_name: str = EMBED_MODEL):
        self.model = TextEmbedding(model_name=model_name, threads=1)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self.model.embed(texts, batch_size=8)]

    def embed_query(self, text: str) -> list[float]:
        return next(self.model.embed([text])).tolist()


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with light plural normalization for BM25."""
    tokens = re.findall(r"\w+", text.lower())
    return [t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t for t in tokens]


def _format_table_markdown(table: list[list[str | None]]) -> str:
    """Convert extracted pdfplumber table rows into clean Markdown preserving row-column alignment."""
    clean_rows: list[list[str]] = []
    for row in table:
        if not row:
            continue
        cells = [(c or "").replace("\n", " ").strip() for c in row]
        if any(cells):
            clean_rows.append(cells)
    if len(clean_rows) < 2:
        return ""
    header = clean_rows[0]
    width = len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for r in clean_rows[1:]:
        padded = r + [""] * max(0, width - len(r))
        lines.append("| " + " | ".join(padded[:width]) + " |")
    return "\n".join(lines)


def _load_pdf_memory_safe(pdf_path: Path) -> list[Document]:
    """
    Use table-aware pdfplumber (with per-page cache flushing) for compact/tabular PDFs
    such as fee schedules, and low-RAM PyPDFLoader for long prose manuals (>15 pages).
    """
    try:
        num_pages = len(PdfReader(str(pdf_path)).pages)
    except Exception:
        num_pages = 999

    if num_pages <= TABLE_PDF_MAX_PAGES:
        docs: list[Document] = []
        try:
            with pdfplumber.open(str(pdf_path)) as pdf:
                for page_idx, page in enumerate(pdf.pages, start=1):
                    parts: list[str] = []
                    text = (page.extract_text() or "").strip()
                    if text:
                        parts.append(text)
                    for tbl in page.extract_tables() or []:
                        md = _format_table_markdown(tbl)
                        if md:
                            parts.append(md)
                    page.flush_cache()
                    content = "\n\n".join(parts).strip()
                    if content:
                        docs.append(
                            Document(
                                page_content=content,
                                metadata={"source": str(pdf_path), "page": page_idx},
                            )
                        )
                pdf.flush_cache()
            gc.collect()
            if docs:
                return docs
        except Exception:
            pass

    docs = PyPDFLoader(str(pdf_path)).load()
    gc.collect()
    return docs


def _deduplicate_chunks(chunks: list[Document]) -> list[Document]:
    """Filter exact/near-duplicate boilerplate chunks (repeated headers/footers)."""
    seen: set[str] = set()
    unique: list[Document] = []
    for doc in chunks:
        sig = re.sub(r"\s+", " ", doc.page_content.lower()).strip()[:220]
        if sig and sig not in seen:
            seen.add(sig)
            unique.append(doc)
    return unique


def rrf_merge(
    dense_docs: list[Document],
    sparse_docs: list[Document],
    k: int = 60,
) -> list[Document]:
    """Reciprocal Rank Fusion: score = sum(1 / (k + rank)) across retrievers."""
    scores: dict[int, float] = {}
    doc_map: dict[int, Document] = {}

    for ranked_list in (dense_docs, sparse_docs):
        for rank, doc in enumerate(ranked_list, start=1):
            cid = doc.metadata["chunk_id"]
            doc_map[cid] = doc
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [doc_map[cid] for cid in sorted_ids]


class HybridRetriever:
    """
    Low-RAM two-stage hybrid search (512 MB tier compatible):
      Stage 1 (Recall):    FAISS vector search + BM25 keyword search -> merged via RRF
      Stage 2 (Precision): Lazy-loaded CPU FlashRank second-stage re-ranking
    """

    def __init__(self, data_dir: Path = DATA_DIR, index_dir: Path = INDEX_DIR):
        self.data_dir = data_dir
        self.index_dir = index_dir
        self.chunks_file = index_dir / "chunks.pkl"

        self._reranker: Ranker | None = None
        self.vectorstore: FAISS | None = None
        self.chunks: list[Document] = []
        self.bm25: BM25Okapi | None = None

        has_saved_index = (self.index_dir / "index.faiss").exists() and self.chunks_file.exists()
        if not has_saved_index:
            # Parse & chunk PDFs BEFORE loading FastEmbed so RAM peaks never overlap
            self.chunks = self._ingest_pdfs()
            gc.collect()

        self.embeddings = FastEmbedWrapper(EMBED_MODEL)

        if has_saved_index:
            self.vectorstore = FAISS.load_local(
                str(self.index_dir),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            with open(self.chunks_file, "rb") as f:
                self.chunks = pickle.load(f)
        else:
            self._save_vectorstore_from_chunks()

        tokenized_corpus = [_tokenize(doc.page_content) for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        gc.collect()

    @property
    def reranker(self) -> Ranker:
        """Lazy-load FlashRank on first retrieval so startup stays comfortably under 512 MB."""
        if self._reranker is None:
            self._reranker = Ranker(model_name=RERANK_MODEL)
        return self._reranker

    def _save_vectorstore_from_chunks(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore = FAISS.from_documents(self.chunks, self.embeddings)
        self.vectorstore.save_local(str(self.index_dir))
        with open(self.chunks_file, "wb") as f:
            pickle.dump(self.chunks, f)
        gc.collect()

    def rebuild_index(self) -> int:
        """Re-ingest all PDFs in data_dir and refresh FAISS + BM25 in memory."""
        self.chunks = self._ingest_pdfs()
        gc.collect()
        self._save_vectorstore_from_chunks()
        tokenized_corpus = [_tokenize(doc.page_content) for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        gc.collect()
        return len(self.chunks)

    def add_pdf(self, pdf_path: Path) -> int:
        """Incrementally index a single new PDF without re-embedding existing files."""
        raw_docs = _load_pdf_memory_safe(pdf_path)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=650,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        new_chunks = _deduplicate_chunks(splitter.split_documents(raw_docs))
        if not new_chunks:
            raise ValueError("No extractable text found in PDF (scanned image PDFs are not supported).")

        start_id = len(self.chunks)
        for offset, doc in enumerate(new_chunks):
            doc.metadata["chunk_id"] = start_id + offset

        self.vectorstore.add_documents(new_chunks)
        self.chunks.extend(new_chunks)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(str(self.index_dir))
        with open(self.chunks_file, "wb") as f:
            pickle.dump(self.chunks, f)

        tokenized_corpus = [_tokenize(doc.page_content) for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        gc.collect()
        return len(self.chunks)

    def list_documents(self) -> list[str]:
        if not self.data_dir.exists():
            return []
        return [p.name for p in sorted(self.data_dir.glob("*.pdf"))]

    def _ingest_pdfs(self) -> list[Document]:
        pdf_files = sorted(self.data_dir.glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(
                f"No PDF files found in '{self.data_dir}'. Drop 1-2 PDFs there first."
            )

        raw_docs: list[Document] = []
        for pdf in pdf_files:
            raw_docs.extend(_load_pdf_memory_safe(pdf))
            gc.collect()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=650,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = _deduplicate_chunks(splitter.split_documents(raw_docs))

        for idx, doc in enumerate(chunks):
            doc.metadata["chunk_id"] = idx
        return chunks

    def retrieve(
        self,
        query: str,
        recall_k: int = 15,
        rerank_pool: int = 12,
        top_k: int = 5,
    ) -> list[tuple[Document, float]]:
        """Returns top_k (Document, rerank_score) pairs."""
        dense_docs = self.vectorstore.similarity_search(query, k=recall_k)

        bm25_scores = self.bm25.get_scores(_tokenize(query))
        top_sparse_idx = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[:recall_k]
        sparse_docs = [self.chunks[i] for i in top_sparse_idx]

        candidates = rrf_merge(dense_docs, sparse_docs)[:rerank_pool]

        passages = [
            {"id": idx, "text": doc.page_content}
            for idx, doc in enumerate(candidates)
        ]
        ranked = self.reranker.rerank(RerankRequest(query=query, passages=passages))
        return [(candidates[item["id"]], float(item["score"])) for item in ranked[:top_k]]
