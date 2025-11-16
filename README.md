Weather AI Assistant — LangGraph + LangChain + RAG

Small, local-first agent that routes user queries between real-time weather (OpenWeatherMap) and RAG over a PDF (Qdrant + sentence-transformers), using LangGraph for orchestration and a local LLM (Ollama) for synthesis. LangSmith integration is optional for tracing & evaluation.

Key features

Router node (LLM) — decides weather vs rag vs general

Weather node — fetches live OpenWeatherMap data and formats context

RAG node — loads PDF, chunks, embeds (sentence-transformers), stores in Qdrant, retrieves top-k snippets with page citations

Synthesis node — local LLM (Ollama) composes final answer from context

Streamlit chat UI to demo flows

Unit + integration tests; LangSmith hooks for run tracing & evaluation (optional)

Quick setup (minimal)

Clone & venv:

git clone <repo>
cd ai-weather-rag
python -m venv .venv
source .venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env        # edit keys


Services

# start Qdrant (docker recommended)
docker compose up -d
# install & run Ollama separately and pull a model:
# ollama pull llama3:8b


Ingest PDF

# put your PDF at data/source.pdf
python -m src.app.rag.ingest data/source.pdf


Run UI

streamlit run src/ui/streamlit_app.py
# open http://localhost:8501


Tests

pytest -q

Important env vars (in .env)

OPENWEATHER_API_KEY — required

OLLAMA_MODEL — e.g. llama3:8b

EMBEDDING_MODEL — e.g. sentence-transformers/all-MiniLM-L6-v2

QDRANT_URL — default http://localhost:6333

LANGSMITH_API_KEY — optional for tracing (see LANGSMITH_INTEGRATION.md for setup)

LangSmith Integration (Optional)

For tracing and evaluation:

1. Sign up at https://smith.langchain.com
2. Get your API key from Settings → API Keys
3. Add to .env: LANGSMITH_API_KEY=lsv2_pt_xxx
4. Run diagnostic: python scripts/test_langsmith.py
5. View traces in the LangSmith dashboard

See docs/LANGSMITH_INTEGRATION.md for full setup and troubleshooting.

Project layout (short)
src/
 ├─ app/
 │  ├─ graph.py       # LangGraph wiring
 │  ├─ nodes.py       # router, weather, rag, synthesis
 │  ├─ tools/         # weather client, qdrant wrapper
 │  └─ rag/           # loaders + ingest
 ├─ ui/               # streamlit_app.py
 └─ cfg/              # settings.py
tests/                 # unit + integration tests
data/source.pdf        # knowledge base

Notes & tips

Designed to run on a 16 GB machine (use smaller Ollama models if needed).

For deterministic tests, stub the router LLM or monkeypatch external calls.

LangSmith is optional but recommended for run traces, route-accuracy metrics, and groundedness checks — see docs/LANGSMITH_INTEGRATION.md for setup and troubleshooting.

Troubleshooting

If LangSmith shows as disabled: Run python scripts/troubleshoot_langsmith.py

If Streamlit app fails to start: Check python scripts/test_langsmith.py output

For detailed LangSmith setup: See docs/LANGSMITH_INTEGRATION.md