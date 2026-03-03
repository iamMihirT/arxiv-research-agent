# ArXiv Research Agent

A multi-agent research assistant that automatically discovers, ranks, and summarises academic papers from ArXiv. Built with LangChain, Ollama, and ChromaDB — runs entirely on your local machine with no API keys or cloud dependencies.

## How It Works

```
User adds topics via Streamlit UI
        |
        v
ArxivFetcher queries the ArXiv API (AND-joined keywords for precision)
        |
        v
PaperSummarizer asks the LLM: "Is this paper actually about {topic}?"
        |  (strict relevance check — rejects tangentially related papers)
        v
Relevant papers get a detailed AI-generated summary (4-5 paragraphs)
        |
        v
Papers stored in TinyDB (metadata) + ChromaDB (vector embeddings)
        |
        v
User can browse, search semantically, or run daily automation
```

The system fetches ~15 candidate papers per topic, validates each one through an LLM relevance gate, and only keeps the top 3 that are genuinely on-topic. This two-stage filtering (keyword search + LLM validation) significantly reduces noise compared to raw API results.

## Architecture

| Layer | Component | Technology | Purpose |
|-------|-----------|-----------|---------|
| Orchestration | `orchestrator.py` | LangChain AgentExecutor | Coordinates discovery, storage, and ranking tools |
| Discovery | `paper_client.py` | ArXiv API | Fetches papers with AND-joined query construction |
| Analysis | `llm_analyzer.py` | Ollama (Llama 3.1 8B) | Relevance checking, summarisation, glossary extraction |
| Vector Store | `vector_store.py` | ChromaDB | Semantic similarity search with cosine distance |
| Metadata Store | `metadata_store.py` | TinyDB | Paper records, summaries, topic statistics |
| Data Models | `models.py` | Pydantic v2 | Typed models for Paper, Config, SearchResult |
| Interface | `dashboard.py` | Streamlit | Three-tab UI with sidebar topic management |

## Design Decisions

- **Pydantic v2 models everywhere** — every function accepts and returns typed models (`Paper`, `AppConfig`, `SearchResult`) instead of raw dicts. Gives validation, autocomplete, and catches bugs at the boundary.
- **ChromaDB over FAISS** — ChromaDB handles embedding generation, persistence, and querying in one package. FAISS requires manual pickle serialization and a separate embedding model.
- **TinyDB over SQLite** — for a local tool storing hundreds of papers (not millions), a JSON-backed store is simpler to debug and inspect than a binary database file.
- **Two-stage relevance filtering** — ArXiv keyword search is noisy (searching "LLM in Finance" returns generic LLM papers). Adding an LLM relevance gate with strict prompting eliminates off-topic results.
- **LangChain agent with custom tools** — three specialized tools (`PaperDiscoveryTool`, `DatabaseStorageTool`, `RelevanceRankingTool`) composed into an `AgentExecutor` for the automated pipeline.

## Tech Stack

**LangChain** / **Ollama** (Llama 3.1 8B) / **ChromaDB** / **TinyDB** / **Pydantic v2** / **Streamlit** / **ArXiv API**

## Quick Start

```bash
git clone <your-repo-url>
cd arxiv-research-agent

python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

ollama pull llama3.1:8b
python scripts/bootstrap.py

streamlit run dashboard.py
```

Opens at **http://localhost:8501**. Add topics in the sidebar, click Discover.

## Usage

**Discover tab** — fetches, validates, and summarises papers for your topics.
**Search tab** — semantic search across your stored library using ChromaDB embeddings.
**Library tab** — browse all saved papers with summaries.
**Sidebar** — add or remove research topics. Changes persist to config and take effect immediately.

### Daily Automation

```bash
python scripts/run_pipeline.py
```

Schedule with cron for hands-free daily updates:

```
0 8 * * * cd /path/to/arxiv-research-agent && venv/bin/python scripts/run_pipeline.py
```

## Project Structure

```
arxiv-research-agent/
├── dashboard.py                    # Streamlit web interface
├── config/
│   └── defaults.json               # Topics, model settings, DB paths
├── src/
│   ├── models.py                   # Pydantic data models (Paper, AppConfig, etc.)
│   ├── agents/
│   │   └── orchestrator.py         # LangChain agent with 3 custom tools
│   ├── database/
│   │   ├── metadata_store.py       # TinyDB paper storage
│   │   └── vector_store.py         # ChromaDB vector embeddings
│   ├── discovery/
│   │   └── paper_client.py         # ArXiv API client with query optimization
│   └── processing/
│       └── llm_analyzer.py         # LLM summarisation, relevance checks, glossaries
├── scripts/
│   ├── bootstrap.py                # One-time setup and dependency verification
│   └── run_pipeline.py             # Cron-friendly daily discovery pipeline
├── requirements.txt
└── .gitignore
```

## Requirements

- Python 3.10+
- [Ollama](https://ollama.ai) with `llama3.1:8b` pulled
- 8 GB RAM, ~5 GB disk
