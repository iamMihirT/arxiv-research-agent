"""
Pydantic models used across the entire application.
"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class DatabaseConfig(BaseModel):
    chroma_path: str = "data/chroma_db"
    tinydb_path: str = "data/papers.json"


class AppConfig(BaseModel):
    research_topics: list[str] = []
    papers_per_topic: int = 5
    update_frequency: str = "daily"
    relevance_threshold: float = 0.7
    max_storage_days: int = 30
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_model: str = "llama3.1:8b"
    database_config: DatabaseConfig = DatabaseConfig()


class Paper(BaseModel):
    id: str
    title: str
    authors: list[str] = []
    abstract: str = ""
    url: str = ""
    published_date: str = ""
    topics: list[str] = []
    pdf_url: Optional[str] = None
    categories: list[str] = []
    relevance_score: float = 0.0
    summary: str = ""
    glossary: str = ""
    ai_summary: str = ""
    similarity: Optional[float] = None
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())


class TopicStats(BaseModel):
    topic: str
    papers_count: int = 0
    last_update: str = Field(default_factory=lambda: datetime.now().isoformat())
    avg_relevance: float = 0.0


class SearchResult(BaseModel):
    paper_id: str
    score: float
