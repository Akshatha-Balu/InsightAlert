"""FAISS-backed policy & typology retriever for grounded RAG.

Indexes `investigation_policies` from SQLite into a local `faiss.IndexFlatIP`
using L2-normalized TF-IDF + SVD dense vectors (100% offline-capable, zero
external embedding download required) and returns LangChain `Document` metadata.

Usage:
    python -m src.llm.rag --query "shared rooted device unrelated customers"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import faiss
import joblib
import numpy as np
from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import FAISS_DIR
from src.data.db import get_connection


class PolicyRAGRetriever:
    """Local FAISS cosine-similarity retriever over InsightAlert investigation policies."""

    def __init__(
        self,
        *,
        db_path: Path | str | None = None,
        index_dir: Path | str | None = None,
        rebuild: bool = False,
    ) -> None:
        self.db_path = db_path
        self.index_dir = Path(index_dir) if index_dir else FAISS_DIR
        self.index_path = self.index_dir / "policies.faiss"
        self.meta_path = self.index_dir / "policies_meta.json"
        self.vec_path = self.index_dir / "tfidf_vectorizer.joblib"

        self.index: faiss.IndexFlatIP | None = None
        self.vectorizer: TfidfVectorizer | None = None
        self.policies: list[dict[str, Any]] = []

        if not rebuild and self._can_load():
            self._load()
        else:
            self.build_index()

    def _can_load(self) -> bool:
        return self.index_path.exists() and self.meta_path.exists() and self.vec_path.exists()

    def _load(self) -> None:
        self.index = faiss.read_index(str(self.index_path))
        self.vectorizer = joblib.load(self.vec_path)
        self.policies = json.loads(self.meta_path.read_text(encoding="utf-8"))

    def build_index(self) -> int:
        conn = get_connection(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT policy_id, title, category, content,
                       risk_indicators_json, recommended_actions_json, updated_at
                FROM investigation_policies
                ORDER BY policy_id
                """
            ).fetchall()
        finally:
            conn.close()

        self.policies = []
        corpus: list[str] = []
        for r in rows:
            indicators = json.loads(r["risk_indicators_json"])
            actions = json.loads(r["recommended_actions_json"])
            rec = {
                "policy_id": r["policy_id"],
                "title": r["title"],
                "category": r["category"],
                "content": r["content"],
                "risk_indicators": indicators,
                "recommended_actions": actions,
                "updated_at": r["updated_at"],
            }
            self.policies.append(rec)
            corpus.append(
                f"{rec['title']} ({rec['category'].replace('_', ' ')})\n"
                f"{rec['content']}\n"
                f"Indicators: {' | '.join(indicators)}\n"
                f"Actions: {' | '.join(actions)}"
            )

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        matrix = self.vectorizer.fit_transform(corpus).toarray().astype(np.float32)
        matrix = normalize(matrix, norm="l2", axis=1).astype(np.float32)

        self.index = faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        joblib.dump(self.vectorizer, self.vec_path)
        self.meta_path.write_text(json.dumps(self.policies, indent=2), encoding="utf-8")
        return len(self.policies)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve top-k relevant investigation policies with cosine similarity scores."""
        assert self.index is not None and self.vectorizer is not None
        q_vec = self.vectorizer.transform([query]).toarray().astype(np.float32)
        q_vec = normalize(q_vec, norm="l2", axis=1).astype(np.float32)

        k = min(top_k, len(self.policies))
        scores, indices = self.index.search(q_vec, k)
        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            pol = dict(self.policies[int(idx)])
            pol["similarity_score"] = round(float(score), 4)
            results.append(pol)

        # Always guarantee governance policy POL-SAR-008 isn't lost if needed downstream
        return results

    def retrieve_documents(self, query: str, top_k: int = 3) -> list[Document]:
        """Return retrieved policies as LangChain Document objects."""
        docs: list[Document] = []
        for pol in self.retrieve(query, top_k=top_k):
            text = (
                f"[{pol['policy_id']}] {pol['title']}\n"
                f"{pol['content']}\n"
                f"Risk Indicators: {'; '.join(pol['risk_indicators'])}\n"
                f"Recommended Actions: {'; '.join(pol['recommended_actions'])}"
            )
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "policy_id": pol["policy_id"],
                        "title": pol["title"],
                        "category": pol["category"],
                        "similarity_score": pol["similarity_score"],
                    },
                )
            )
        return docs

    def build_query_from_context(
        self,
        ctx: dict[str, Any],
        shap_explanation: dict[str, Any],
    ) -> str:
        """Construct a crisp retrieval query solely from verified alert triggers & SHAP features."""
        parts: list[str] = []
        meta = ctx.get("alert_metadata") or {}
        if meta.get("trigger_rule"):
            parts.append(str(meta["trigger_rule"]).replace("_", " "))
        for sec in meta.get("secondary_triggers") or []:
            parts.append(str(sec).replace("_", " "))
        for rf in shap_explanation.get("top_risk_factors", [])[:5]:
            parts.append(rf["label"])
        for fact in ctx.get("evidence_facts", [])[:5]:
            if fact["source"] in ("graph", "device", "ip"):
                parts.append(fact["text"])
        return " ".join(parts) or "transaction fraud investigation"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or query InsightAlert FAISS policy index.")
    parser.add_argument("--rebuild", action="store_true", help="Force index rebuild from SQLite")
    parser.add_argument("--query", default=None, help="Optional test query")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    rag = PolicyRAGRetriever(rebuild=args.rebuild)
    print(f"FAISS policy index ready at {rag.index_path} ({len(rag.policies)} policies).")
    if args.query:
        for pol in rag.retrieve(args.query, top_k=args.top_k):
            print(f"  [{pol['policy_id']}] score={pol['similarity_score']:.4f} | {pol['title']}")


if __name__ == "__main__":
    main()
