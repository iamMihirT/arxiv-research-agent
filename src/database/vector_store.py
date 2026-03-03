"""
ChromaDB-backed vector database for semantic similarity search.
Handles paper embeddings, similarity scoring, and relevance ranking.
"""

from pathlib import Path

import chromadb
from loguru import logger

from ..models import AppConfig, Paper, SearchResult


class VectorDatabase:
    def __init__(self, config_path: str = "config/defaults.json"):
        self.config = AppConfig.model_validate_json(Path(config_path).read_text())

        chroma_path = self.config.database_config.chroma_path
        Path(chroma_path).mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.client.get_or_create_collection(
            name="research_papers",
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB initialized at {chroma_path} "
            f"({self.collection.count()} vectors)"
        )

    def add_paper_embedding(self, paper: Paper) -> bool:
        """Add a single paper to the vector index."""
        try:
            self.collection.upsert(
                ids=[paper.id],
                documents=[f"{paper.title} {paper.abstract}"],
                metadatas=[{"title": paper.title}],
            )
            return True
        except Exception as e:
            logger.error(f"Error adding embedding for {paper.id}: {e}")
            return False

    def batch_add_papers(self, papers: list[Paper]) -> int:
        """Add multiple papers to the index in one call."""
        if not papers:
            return 0

        ids = [p.id for p in papers]
        documents = [f"{p.title} {p.abstract}" for p in papers]
        metadatas = [{"title": p.title} for p in papers]

        try:
            self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
            logger.info(f"Upserted {len(ids)} paper embeddings")
            return len(ids)
        except Exception as e:
            logger.error(f"Batch upsert failed: {e}")
            return 0

    def search_similar_papers(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """Return search results ranked by similarity."""
        if self.collection.count() == 0:
            return []

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=min(top_k, self.collection.count()),
            )
            return [
                SearchResult(paper_id=pid, score=1.0 - dist)
                for pid, dist in zip(results["ids"][0], results["distances"][0])
            ]
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            return []

    def calculate_relevance_score(self, paper: Paper, user_interests: list[str]) -> float:
        """Score a single paper against the user's interest list (0-100)."""
        try:
            interest_query = " ".join(user_interests)

            self.collection.upsert(
                ids=[paper.id],
                documents=[f"{paper.title} {paper.abstract}"],
                metadatas=[{"title": paper.title}],
            )

            results = self.collection.query(query_texts=[interest_query], n_results=1)
            if results["distances"] and results["distances"][0]:
                cosine_dist = results["distances"][0][0]
                similarity = 1.0 - cosine_dist
                return max(0.0, min(100.0, (similarity + 1) * 50))
            return 0.0
        except Exception as e:
            logger.error(f"Relevance scoring failed: {e}")
            return 0.0

    def batch_calculate_relevance(
        self, papers: list[Paper], user_interests: list[str]
    ) -> list[Paper]:
        """Score and sort multiple papers by relevance."""
        for paper in papers:
            paper.relevance_score = self.calculate_relevance_score(paper, user_interests)

        papers.sort(key=lambda p: p.relevance_score, reverse=True)
        return papers

    def get_index_stats(self) -> dict:
        """Return summary statistics about the vector collection."""
        return {
            "total_papers": self.collection.count(),
            "collection_name": self.collection.name,
            "chroma_path": self.config.database_config.chroma_path,
        }
