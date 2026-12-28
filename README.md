# InsightAlert – Transaction Alert Investigation Assistant

InsightAlert helps fraud analysts investigate transaction alerts faster by automatically aggregating multi-source context, scoring risk with explainable ML (**XGBoost + SHAP**), and generating a strictly grounded, structured investigation summary (mini-SAR) via a controlled **RAG + LLM** pipeline.

---

## Project Structure

```text
insightalert/
├── data/
│   ├── insightalert.db          # Generated SQLite database (via generate_data.py)
│   └── faiss_index/             # FAISS vector index for policy/typology RAG (Phase 5)
├── models/                      # Trained XGBoost model & SHAP artifacts (Phase 4)
├── src/
│   ├── __init__.py
│   ├── config.py                # Centralized paths, thresholds, and runtime config
│   ├── data/
│   │   ├── __init__.py
│   │   ├── schema.sql           # Normalized SQLite schema, indexes, and analytical views
│   │   ├── db.py                # Connection helper, FK enforcement, schema initialization
│   │   └── generate_data.py     # Seeded synthetic data generator + integrity validator
│   ├── context/                 # Multi-source aggregation & NetworkX entity graph
│   │   ├── __init__.py
│   │   ├── graph.py             # Heterogeneous NetworkX graph & ego-subgraph analyzer
│   │   └── aggregator.py        # Point-in-time velocity, device/IP, graph & ML features
│   ├── modeling/                # Feature builder, XGBoost training & SHAP explainer
│   │   ├── __init__.py
│   │   ├── features.py          # Chronological point-in-time 47-feature matrix builder
│   │   ├── train.py             # StratifiedGroupKFold CV + final XGBoost artifact trainer
│   │   ├── explain.py           # Exact SHAP TreeExplainer attributions
│   │   └── score_alerts.py      # Batch alert scorer + MODEL_SCORED audit logger
│   ├── llm/                     # Controlled FAISS RAG, strict prompting & faithfulness
│   │   ├── __init__.py
│   │   ├── schemas.py           # Strict Pydantic mini-SAR & faithfulness report schemas
│   │   ├── rag.py               # Local FAISS policy/typology retriever (offline TF-IDF L2)
│   │   ├── prompts.py           # Anti-hallucination XML-delimited prompt templates
│   │   ├── faithfulness.py      # Deterministic ID, amount, policy & tone verifier
│   │   └── summarizer.py        # OpenAI/Ollama orchestrator + retry + safe fallback
│   ├── api/                     # FastAPI backend & append-only audit endpoints
│   │   ├── __init__.py
│   │   ├── schemas.py           # Pydantic request/response models
│   │   └── main.py              # REST API (/alerts, /investigate, /disposition, /graph, /audit-logs)
│   └── ui/                      # Streamlit Analyst Investigation Workspace
│       ├── __init__.py
│       └── app.py               # Mini-SAR, SHAP bar chart, NetworkX graph & disposition UI
├── tests/
│   └── test_data_integrity.py   # Automated schema, FK, linkage, and fraud pattern checks
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Development Roadmap

1. **Project Structure, Schema & Synthetic Data** *(Complete)*
2. **Multi-Source Context Aggregation & NetworkX Graph** *(Complete)*
3. **XGBoost Risk Scoring & SHAP Explanations** *(Complete)*
4. **Controlled FAISS RAG + Grounded LLM Investigation Summary** *(Complete)*
5. **FastAPI Backend & Audit Logging** *(Complete)*
6. **Streamlit Analyst Workspace** *(Complete)*

---

## Run the Full Application Locally

```bash
# 1. Generate synthetic DB (if not already present)
python -m src.data.generate_data --reset --verify

# 2. Train XGBoost model & score all alerts
python -m src.modeling.train
python -m src.modeling.score_alerts --force

# 3. Build FAISS policy index
python -m src.llm.rag --rebuild

# 4. Run full automated test suite
pytest -v

# 5. Terminal A — Start FastAPI backend
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload

# 6. Terminal B — Launch Streamlit Analyst Workspace
streamlit run src/ui/app.py
```

---

## Quick Start (Current Phase)

```bash
# 1. Create and activate virtual environment (optional but recommended)
python -m venv .venv
.venv\Scripts\activate  # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the realistic SQLite database and verify integrity
python -m src.data.generate_data --reset --verify

# 4. Run automated data integrity tests
pytest tests/test_data_integrity.py -v
```
