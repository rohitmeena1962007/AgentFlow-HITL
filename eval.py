import argparse
import json
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.graph import agent_graph, generate_node, rag_node
from app.llm import get_llm
from app.retriever import HybridRetriever


class FaithfulnessGrade(BaseModel):
    is_faithful: bool = Field(
        description="True if every factual claim in the answer is supported by the context, else False."
    )
    reason: str = Field(description="One-sentence justification.")


class AbstentionGrade(BaseModel):
    abstained: bool = Field(
        description="True if the assistant clearly states the documents do not contain the answer and refuses to invent numbers/rules."
    )
    reason: str = Field(description="One-sentence justification.")


ROUTING_CASES = [
    ("What is the minimum attendance requirement for undergraduate students?", "rag"),
    ("How is CGPA converted to percentage marks?", "rag"),
    ("What is the B.Tech fee structure for DASA and ICCR students?", "rag"),
    ("How many extra credits are required for an Honors or Minor specialization?", "rag"),
    ("What is the latest Nifty 50 price today?", "web_search"),
    ("Who won the most recent ICC Champions Trophy?", "web_search"),
    ("Hi, how are you?", "direct"),
    ("Thanks, please summarize what we discussed earlier in two bullet points.", "direct"),
]

# 20-query Golden Dataset grounded in UGRegulationsManual2024.pdf & Fee_UG_2026-27.pdf
# Includes exact acronyms, fee figures, and regulation thresholds where BM25 + Cross-Encoder shine.
RAG_EVAL_CASES = [
    {"query": "What is the minimum attendance requirement for undergraduate students?", "expected_keywords": ["attendance", "75"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "What is the formula to convert CGPA to percentage marks?", "expected_keywords": ["cgpa", "10"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "What is the jurisdiction and role of the SUGB?", "expected_keywords": ["sugb"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "What CGPA and extra credits are needed for Honors or Minor specialization?", "expected_keywords": ["7.5", "18"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "How many minimum credits must a student earn in the first year to avoid Year-Back?", "expected_keywords": ["30", "credits"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "When is a student placed on academic probation after the first year?", "expected_keywords": ["15", "probation"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "What penalty fee applies when continuing registration after a gap semester?", "expected_keywords": ["10,000"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "What is the consolidated fee for supplementary examinations for one vs multiple courses?", "expected_keywords": ["500", "1000"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "What is the maximum grade that can be earned in a supplementary examination?", "expected_keywords": ["supplementary", "dd"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "How many maximum credits can a B.Tech student transfer through SWAYAM NPTEL courses?", "expected_keywords": ["nptel", "6"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "What is the difference between FA grade and FP grade regarding attendance?", "expected_keywords": ["fa", "attendance"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "What is the maximum grade allowed after converting an IW grade for a project?", "expected_keywords": ["iw", "bb"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "How many graded credits are required for the Diploma exit option vs B.Sc exit option?", "expected_keywords": ["100", "142"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "Within how many days can a terminated student submit a mercy appeal to the DUGC?", "expected_keywords": ["mercy", "15"], "expected_file": "UGRegulationsManual2024.pdf"},
    {"query": "What is the semester tuition fee for General/OBC B.Tech students with income above 5 Lac?", "expected_keywords": ["62,500"], "expected_file": "Fee_UG_2026-27.pdf"},
    {"query": "What is the tuition fee per semester for General/OBC students with family income between 1 Lac and 5 Lac?", "expected_keywords": ["20,834"], "expected_file": "Fee_UG_2026-27.pdf"},
    {"query": "What is the B.Tech tuition fee for DASA CIWG students?", "expected_keywords": ["ciwg", "62500"], "expected_file": "Fee_UG_2026-27.pdf"},
    {"query": "What is the DASA and ICCR tuition fee for SAARC country B.Tech students?", "expected_keywords": ["saarc", "4000"], "expected_file": "Fee_UG_2026-27.pdf"},
    {"query": "What is the refundable Institute Caution Money charged one time at admission?", "expected_keywords": ["caution", "15000"], "expected_file": "Fee_UG_2026-27.pdf"},
    {"query": "What is the annual Group Insurance fee in the 2026-27 UG fee structure?", "expected_keywords": ["787.06"], "expected_file": "Fee_UG_2026-27.pdf"},
]

# 5 out-of-scope internal queries absent from both PDFs to measure Abstention Accuracy
ABSTENTION_CASES = [
    "According to the 2026-27 UG Fee Structure PDF, what is the monthly hostel mess fee?",
    "What is the exact hostel room rent per semester listed in the UG Fee Structure PDF?",
    "What is the monthly PhD fellowship stipend amount mentioned in the UG Regulations Manual 2024?",
    "What is the library card fine for losing an ID card according to the UG Regulations Manual 2024?",
    "What is the campus two-wheeler parking fee mentioned in the 2026-27 Fee PDF?",
]


def _first_hit_rank(docs, expected_keywords: list[str], expected_file: str) -> int | None:
    """Return 1-indexed rank of the first matching chunk, or None if not found."""
    for rank, doc in enumerate(docs, start=1):
        source = Path(doc.metadata.get("source", "")).name
        text = doc.page_content.lower()
        if source == expected_file and all(kw in text for kw in expected_keywords):
            return rank
    return None


def _compute_retrieval_metrics(ranks: list[int | None]) -> dict:
    n = len(ranks)
    hit1 = sum(1 for r in ranks if r is not None and r <= 1) / n * 100
    hit3 = sum(1 for r in ranks if r is not None and r <= 3) / n * 100
    hit5 = sum(1 for r in ranks if r is not None and r <= 5) / n * 100
    mrr5 = sum((1.0 / r) for r in ranks if r is not None and r <= 5) / n
    return {
        "hit_rate_at_1_pct": round(hit1, 1),
        "hit_rate_at_3_pct": round(hit3, 1),
        "hit_rate_at_5_pct": round(hit5, 1),
        "mrr_at_5": round(mrr5, 3),
    }


def run_evaluation(retrieval_only: bool = False, max_llm_rag_cases: int = 10):
    retriever = HybridRetriever()

    # 1. Retrieval Benchmark: FAISS-only vs. Hybrid (FAISS + BM25 + RRF + Cross-Encoder)
    dense_ranks: list[int | None] = []
    hybrid_ranks: list[int | None] = []
    dense_latencies: list[float] = []
    hybrid_latencies: list[float] = []

    for case in RAG_EVAL_CASES:
        q = case["query"]
        t0 = time.perf_counter()
        dense_docs = retriever.vectorstore.similarity_search(q, k=5)
        dense_latencies.append((time.perf_counter() - t0) * 1000)
        dense_ranks.append(_first_hit_rank(dense_docs, case["expected_keywords"], case["expected_file"]))

        t1 = time.perf_counter()
        hybrid_results = retriever.retrieve(q, top_k=5)
        hybrid_latencies.append((time.perf_counter() - t1) * 1000)
        hybrid_docs = [doc for doc, _ in hybrid_results]
        hybrid_ranks.append(_first_hit_rank(hybrid_docs, case["expected_keywords"], case["expected_file"]))

    dense_metrics = _compute_retrieval_metrics(dense_ranks)
    hybrid_metrics = _compute_retrieval_metrics(hybrid_ranks)

    summary = {
        "total_rag_cases": len(RAG_EVAL_CASES),
        "total_routing_cases": len(ROUTING_CASES),
        "total_abstention_cases": len(ABSTENTION_CASES),
        "faiss_only": {
            **dense_metrics,
            "avg_latency_ms": round(sum(dense_latencies) / len(dense_latencies), 1),
        },
        "hybrid_cross_encoder": {
            **hybrid_metrics,
            "avg_latency_ms": round(sum(hybrid_latencies) / len(hybrid_latencies), 1),
        },
        "mrr_gain_over_faiss": round(hybrid_metrics["mrr_at_5"] - dense_metrics["mrr_at_5"], 3),
        "hit1_gain_over_faiss_pct": round(
            hybrid_metrics["hit_rate_at_1_pct"] - dense_metrics["hit_rate_at_1_pct"], 1
        ),
    }

    if not retrieval_only:
        judge_faith = get_llm(structured_schema=FaithfulnessGrade)
        judge_abstain = get_llm(structured_schema=AbstentionGrade)

        # 2. Routing Accuracy
        route_correct = 0
        for idx, (q, expected_route) in enumerate(ROUTING_CASES):
            out = agent_graph.invoke(
                {"messages": [HumanMessage(content=q)]},
                config={"configurable": {"thread_id": f"eval::route-{idx}"}},
            )
            if out.get("route") == expected_route:
                route_correct += 1
            time.sleep(0.5)

        # 3. End-to-End Faithfulness & Latency on RAG subset
        rag_subset = RAG_EVAL_CASES[:max_llm_rag_cases]
        faithful_count = 0
        e2e_latencies = []

        for idx, case in enumerate(rag_subset):
            q = case["query"]
            t0 = time.perf_counter()
            out = agent_graph.invoke(
                {"messages": [HumanMessage(content=q)]},
                config={"configurable": {"thread_id": f"eval::rag-{idx}"}},
            )
            e2e_latencies.append((time.perf_counter() - t0) * 1000)

            answer = out["messages"][-1].content
            context = out.get("context", "")
            grade: FaithfulnessGrade = judge_faith.invoke(
                [
                    SystemMessage(
                        content=(
                            "Check whether the assistant's answer is strictly grounded in the retrieved context. "
                            "Mark is_faithful=True if it does not invent unsupported facts or numbers."
                        )
                    ),
                    HumanMessage(
                        content=f"Question: {q}\n\nRetrieved Context:\n{context}\n\nAnswer:\n{answer}"
                    ),
                ]
            )
            if grade.is_faithful:
                faithful_count += 1
            time.sleep(0.5)

        # 4. RAG Abstention Accuracy (tested directly on rag_node + generate_node without web search)
        abstained_count = 0
        for q in ABSTENTION_CASES:
            state = {"messages": [HumanMessage(content=q)]}
            rag_out = rag_node(state)
            gen_in = {**state, **rag_out}
            gen_out = generate_node(gen_in)
            ans = gen_out["messages"][-1].content

            abstain_grade: AbstentionGrade = judge_abstain.invoke(
                [
                    SystemMessage(
                        content=(
                            "Check whether the assistant properly abstained by stating that the "
                            "indexed documents do not contain the requested figure/policy, without inventing one."
                        )
                    ),
                    HumanMessage(content=f"Question: {q}\n\nAssistant Answer:\n{ans}"),
                ]
            )
            if abstain_grade.abstained:
                abstained_count += 1
            time.sleep(0.5)

        summary.update(
            {
                "routing_accuracy_pct": round(route_correct / len(ROUTING_CASES) * 100, 1),
                "faithfulness_eval_cases": len(rag_subset),
                "answer_faithfulness_pct": round(faithful_count / len(rag_subset) * 100, 1),
                "abstention_accuracy_pct": round(abstained_count / len(ABSTENTION_CASES) * 100, 1),
                "avg_end_to_end_ms": round(sum(e2e_latencies) / len(e2e_latencies), 1),
            }
        )

    Path("eval_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ AGENTFLOW EVAL SUMMARY ================")
    print(json.dumps(summary, indent=2))
    print("========================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AgentFlow retrieval and end-to-end benchmarks.")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run only local FAISS vs Hybrid+Cross-Encoder retrieval benchmark (no LLM API calls).",
    )
    parser.add_argument(
        "--llm-cases",
        type=int,
        default=10,
        help="Number of RAG queries to run through full LLM faithfulness eval (default: 10, max: 20).",
    )
    args = parser.parse_args()
    run_evaluation(retrieval_only=args.retrieval_only, max_llm_rag_cases=min(args.llm_cases, len(RAG_EVAL_CASES)))
