"""
TinyDB-backed paper metadata storage.
Stores paper records, summaries, relevance scores, and topic statistics.
"""

from datetime import datetime, timedelta
from pathlib import Path

from loguru import logger
from tinydb import TinyDB, Query, where

from ..models import Paper, TopicStats


class PaperDatabase:
    def __init__(self, db_path: str = "data/papers.json"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = TinyDB(db_path, indent=2)
        self.papers = self.db.table("papers")
        self.topic_stats = self.db.table("topic_stats")
        logger.info(f"TinyDB initialized at {db_path}")

    def insert_paper(self, paper: Paper) -> bool:
        """Insert or update a paper record."""
        try:
            now = datetime.now().isoformat()
            record = paper.model_dump()
            record["updated_at"] = now

            PaperQ = Query()
            existing = self.papers.search(PaperQ.id == paper.id)
            if existing:
                record["created_at"] = existing[0].get("created_at", now)
                self.papers.update(record, PaperQ.id == paper.id)
            else:
                record["created_at"] = now
                self.papers.insert(record)

            return True

        except Exception as e:
            logger.error(f"Error inserting paper {paper.id}: {e}")
            return False

    def get_papers_by_topic(self, topic: str, limit: int = 10) -> list[Paper]:
        """Return papers matching a topic, sorted by relevance then date."""
        PaperQ = Query()
        rows = self.papers.search(PaperQ.topics.test(lambda topics: topic in topics))
        rows.sort(
            key=lambda p: (p.get("relevance_score", 0), p.get("published_date", "")),
            reverse=True,
        )
        return [Paper(**r) for r in rows[:limit]]

    def get_recent_papers(self, days: int = 7, limit: int = 25) -> list[Paper]:
        """Return papers created within the last *days* days."""
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        rows = self.papers.search(where("created_at") >= cutoff)
        rows.sort(
            key=lambda p: (p.get("relevance_score", 0), p.get("published_date", "")),
            reverse=True,
        )
        return [Paper(**r) for r in rows[:limit]]

    def get_all_papers(self, limit: int = 100) -> list[Paper]:
        """Return all papers, sorted by date descending."""
        rows = self.papers.all()
        rows.sort(key=lambda p: p.get("published_date", ""), reverse=True)
        return [Paper(**r) for r in rows[:limit]]

    def update_topic_stats(self, stats: TopicStats) -> None:
        """Upsert aggregate statistics for a topic."""
        TopicQ = Query()
        record = stats.model_dump()

        if self.topic_stats.search(TopicQ.topic == stats.topic):
            self.topic_stats.update(record, TopicQ.topic == stats.topic)
        else:
            self.topic_stats.insert(record)

    def cleanup_old_papers(self, days: int = 30) -> int:
        """Remove papers older than *days* days. Returns count deleted."""
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        removed = self.papers.remove(where("created_at") < cutoff)
        count = len(removed)
        logger.info(f"Cleaned up {count} old papers")
        return count
