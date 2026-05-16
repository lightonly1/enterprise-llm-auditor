# Enterprise Financial LLM Auditor Platform

A fully local, privacy-preserving Agentic RAG system engineered to parse, analyze and mathematically audit financial compliance documentation using open-source models.

## Architecture Overview
- **Data Ingestion:** Recursive Character Text Splitting with contextual chunk-overlap boundaries.
- **Vector Storage:** ChromaDB running high-density local embeddings via BAAI/bge-small-en-v1.5.
- **Orchestration:** LangGraph-driven deterministic state machine for dynamic query intent routing.
- **LLM Engine:** Mistral-7B orchestrated locally via Ollama to guarantee zero data leakage.
- **LLMOps Evaluation:** Automated quality gates tracking Faithfulness and Answer Relevancy via the Ragas framework.
- **Frontend Dashboard:** Interactive browser UI built using Streamlit.

## Repository Structure

```text
enterprise-llm-auditor/
├── config/
│   └── llm_config.yaml      # Centralized system configurations
├── data/
│   └── documents/           # Target PDF storage
├── src/
│   ├── __init__.py          # Package initializer
│   ├── agent.py             # LangGraph routing state machine
│   ├── evaluation.py        # Ragas evaluation automation suite
│   ├── generator.py         # Standard RAG prompt & generation loop
│   ├── ingestion.py         # PDF parsing and token parsing
│   └── vector_store.py      # ChromaDB connection & storage manager
├── app.py                   # Streamlit Frontend Web App
├── main.py                  # Module Management Console entrypoint
└── requirements.txt         # Pinned python dependencies

## How to Run Locally
1. Ensure Ollama is running in the background with the command: ollama run mistral
2. Install the required dependencies: pip install -r requirements.txt
3. Launch the browser dashboard: streamlit run app.py
