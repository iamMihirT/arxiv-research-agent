"""
ArXiv Research Agent — Streamlit dashboard.
All heavy lifting is delegated to the src/ modules.
"""

import json
from pathlib import Path

import streamlit as st

from src.models import AppConfig, Paper
from src.discovery.paper_client import ArxivFetcher
from src.database.metadata_store import PaperDatabase
from src.database.vector_store import VectorDatabase
from src.processing.llm_analyzer import PaperSummarizer

CONFIG_PATH = "config/defaults.json"


def load_config() -> AppConfig:
    return AppConfig.model_validate_json(Path(CONFIG_PATH).read_text())


def save_topics(topics: list[str]) -> None:
    config = load_config()
    config.research_topics = topics
    Path(CONFIG_PATH).write_text(config.model_dump_json(indent=2))


# ---------------------------------------------------------------------------
# Sidebar — topic management
# ---------------------------------------------------------------------------

def render_sidebar() -> list[str]:
    """Draw the sidebar and return the current list of active topics."""
    config = load_config()
    topics = config.research_topics

    st.sidebar.header("Research Topics")
    st.sidebar.caption("Add or remove topics to customise your feed.")

    updated_topics: list[str] = []
    for i, topic in enumerate(topics):
        col1, col2 = st.sidebar.columns([4, 1])
        col1.text(topic)
        if not col2.button("X", key=f"del_{i}"):
            updated_topics.append(topic)

    new_topic = st.sidebar.text_input("Add a topic", key="new_topic")
    if st.sidebar.button("Add") and new_topic.strip():
        updated_topics.append(new_topic.strip())
        save_topics(updated_topics)
        st.rerun()

    if len(updated_topics) != len(topics):
        save_topics(updated_topics)
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.subheader("Settings")
    st.sidebar.text(f"LLM: {config.llm_model}")
    st.sidebar.text(f"Papers/topic: {config.papers_per_topic}")

    return updated_topics


# ---------------------------------------------------------------------------
# Discovery flow
# ---------------------------------------------------------------------------

def discover_papers(topics: list[str]) -> list[Paper]:
    """Fetch, validate, summarise, and store papers for each topic."""
    config = load_config()
    fetcher = ArxivFetcher(CONFIG_PATH)
    summarizer = PaperSummarizer(CONFIG_PATH)
    db = PaperDatabase(config.database_config.tinydb_path)
    vector_db = VectorDatabase(CONFIG_PATH)

    all_papers: list[Paper] = []

    for topic in topics:
        st.write(f"**Searching:** {topic}...")

        with st.spinner(f"Fetching & processing papers for {topic}..."):
            raw_papers = fetcher.fetch_papers_for_topic(topic, max_results=15)

            relevant: list[Paper] = []
            for paper in raw_papers:
                if len(relevant) >= 3:
                    break
                if summarizer.check_relevance(paper, topic):
                    paper.ai_summary = summarizer.generate_detailed_summary(paper, topic)
                    relevant.append(paper)

            for paper in relevant:
                db.insert_paper(paper)
                vector_db.add_paper_embedding(paper)

        if relevant:
            st.success(f"{len(relevant)} relevant papers found for {topic}")
            all_papers.extend(relevant)
        else:
            st.warning(f"No relevant papers found for {topic}")

    return all_papers


# ---------------------------------------------------------------------------
# Search flow
# ---------------------------------------------------------------------------

def search_papers(query: str) -> list[Paper]:
    """Semantic search across stored papers."""
    config = load_config()
    vector_db = VectorDatabase(CONFIG_PATH)
    db = PaperDatabase(config.database_config.tinydb_path)

    results = vector_db.search_similar_papers(query, top_k=10)
    if not results:
        return []

    all_stored = db.get_all_papers(limit=200)
    id_to_paper = {p.id: p for p in all_stored}

    papers: list[Paper] = []
    for result in results:
        if result.paper_id in id_to_paper:
            paper = id_to_paper[result.paper_id]
            paper.similarity = round(result.score, 3)
            papers.append(paper)
    return papers


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def render_paper_card(paper: Paper, index: int) -> None:
    with st.expander(f"{index}. {paper.title[:80]}"):
        st.markdown(f"**Authors:** {', '.join(paper.authors[:4])}")
        st.markdown(f"**Topic:** {', '.join(paper.topics)}")
        st.markdown(f"**Published:** {paper.published_date[:10]}")

        if paper.ai_summary:
            st.markdown("**AI Summary**")
            st.info(paper.ai_summary)
        elif paper.summary:
            st.markdown("**Summary**")
            st.info(paper.summary)

        if paper.similarity is not None:
            st.markdown(f"**Similarity score:** {paper.similarity}")

        if paper.abstract and len(paper.abstract) > 20:
            with st.expander("Full abstract"):
                st.write(paper.abstract)

        if paper.url:
            st.link_button("Read on ArXiv", paper.url)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="ArXiv Research Agent", page_icon="📚", layout="wide")

    topics = render_sidebar()

    st.title("ArXiv Research Agent")
    st.caption("Automated paper discovery, ranking, and AI-powered summarisation.")

    tab_discover, tab_search, tab_library = st.tabs(["Discover", "Search", "Library"])

    with tab_discover:
        if not topics:
            st.info("Add at least one topic in the sidebar to get started.")
        elif st.button("Discover Papers", type="primary"):
            papers = discover_papers(topics)
            if papers:
                st.header(f"Found {len(papers)} papers")
                for i, p in enumerate(papers, 1):
                    render_paper_card(p, i)

    with tab_search:
        query = st.text_input("Semantic search across stored papers")
        if st.button("Search") and query.strip():
            results = search_papers(query.strip())
            if results:
                st.header(f"{len(results)} results")
                for i, p in enumerate(results, 1):
                    render_paper_card(p, i)
            else:
                st.info("No matching papers found. Discover some papers first.")

    with tab_library:
        config = load_config()
        db = PaperDatabase(config.database_config.tinydb_path)
        stored = db.get_all_papers(limit=50)
        if stored:
            st.header(f"{len(stored)} papers in library")
            for i, p in enumerate(stored, 1):
                render_paper_card(p, i)
        else:
            st.info("Your library is empty. Use the Discover tab to add papers.")


if __name__ == "__main__":
    main()
