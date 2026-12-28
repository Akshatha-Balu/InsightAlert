"""Phase 4: Controlled FAISS RAG, strict prompting, JSON output, and faithfulness checks."""

from src.llm.faithfulness import verify_faithfulness
from src.llm.rag import PolicyRAGRetriever
from src.llm.schemas import CitedEvidenceItem, FaithfulnessReport, InvestigationSummary, PolicyCitation
from src.llm.summarizer import generate_investigation_summary

__all__ = [
    "CitedEvidenceItem",
    "FaithfulnessReport",
    "InvestigationSummary",
    "PolicyCitation",
    "PolicyRAGRetriever",
    "generate_investigation_summary",
    "verify_faithfulness",
]
