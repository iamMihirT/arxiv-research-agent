"""
ArXiv paper discovery using the arxiv Python client.
Fetches papers by topic and filters for relevance.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import arxiv
from loguru import logger

from ..models import AppConfig, Paper

DEFAULT_CONFIG_PATH = "config/defaults.json"


class ArxivFetcher:
    """Searches ArXiv for papers matching configured or ad-hoc topics."""

    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        self.config = AppConfig.model_validate_json(Path(config_path).read_text())

    @staticmethod
    def _build_query(topic: str) -> str:
        """Turn a natural-language topic into a tighter ArXiv query.

        Joins every word with AND so ArXiv requires all terms to be present
        instead of matching any single word.
        """
        words = topic.strip().split()
        if len(words) <= 1:
            return topic
        return " AND ".join(f'"{w}"' if len(w) > 2 else w for w in words)

    def fetch_papers_for_topic(self, topic: str, max_results: int = 5) -> list[Paper]:
        """Fetch the latest papers for a single topic."""
        papers: list[Paper] = []
        query = self._build_query(topic)

        try:
            search = arxiv.Search(
                query=query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.SubmittedDate,
                sort_order=arxiv.SortOrder.Descending,
            )

            for result in search.results():
                papers.append(self._to_paper(result, topic))
                logger.debug(f"Fetched: {result.title[:60]}...")

        except arxiv.ArxivError as e:
            logger.error(f"ArXiv API error for topic '{topic}': {e}")
        except ConnectionError as e:
            logger.error(f"Network error fetching '{topic}': {e}")

        return papers

    def fetch_daily_papers(self, topics: Optional[list[str]] = None) -> list[Paper]:
        """Fetch papers for every topic (defaults to config topics)."""
        topics = topics or self.config.research_topics
        all_papers: list[Paper] = []

        logger.info(f"Daily fetch for {len(topics)} topics")

        for topic in topics:
            logger.info(f"Fetching papers for: {topic}")
            all_papers.extend(self.fetch_papers_for_topic(topic, self.config.papers_per_topic))

        logger.info(f"Total papers fetched: {len(all_papers)}")
        return all_papers

    def fetch_recent_papers(
        self, days_back: int = 7, topics: Optional[list[str]] = None
    ) -> list[Paper]:
        """Fetch papers published within the last *days_back* days."""
        topics = topics or self.config.research_topics
        cutoff = datetime.now() - timedelta(days=days_back)
        all_papers: list[Paper] = []

        for topic in topics:
            try:
                search = arxiv.Search(
                    query=self._build_query(topic),
                    max_results=self.config.papers_per_topic * 2,
                    sort_by=arxiv.SortCriterion.SubmittedDate,
                    sort_order=arxiv.SortOrder.Descending,
                )

                count = 0
                for result in search.results():
                    if result.published.replace(tzinfo=None) < cutoff:
                        continue
                    all_papers.append(self._to_paper(result, topic))
                    count += 1
                    if count >= self.config.papers_per_topic:
                        break

                logger.info(f"Fetched {count} recent papers for '{topic}'")

            except arxiv.ArxivError as e:
                logger.error(f"ArXiv API error for '{topic}': {e}")
            except ConnectionError as e:
                logger.error(f"Network error for '{topic}': {e}")

        return all_papers

    @staticmethod
    def _to_paper(result: arxiv.Result, topic: str) -> Paper:
        return Paper(
            id=result.entry_id.split("/")[-1],
            title=result.title.strip(),
            authors=[a.name for a in result.authors],
            abstract=result.summary.strip().replace("\n", " "),
            url=result.entry_id,
            published_date=result.published.isoformat(),
            topics=[topic],
            pdf_url=result.pdf_url,
            categories=list(result.categories),
        )


class TopicFilter:
    """Lightweight keyword-based relevance filter."""

    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        self.config = AppConfig.model_validate_json(Path(config_path).read_text())

    def is_relevant(self, paper: Paper, topic: str) -> bool:
        text = f"{paper.title} {paper.abstract}".lower()
        keywords = topic.lower().split()
        matches = sum(1 for kw in keywords if kw in text)
        return matches >= max(1, len(keywords) // 2)

    def filter_papers(self, papers: list[Paper]) -> list[Paper]:
        filtered: list[Paper] = []

        for paper in papers:
            relevant_topics = [t for t in self.config.research_topics if self.is_relevant(paper, t)]
            if relevant_topics:
                paper.topics = relevant_topics
                filtered.append(paper)

        logger.info(f"Filtered {len(papers)} papers to {len(filtered)} relevant")
        return filtered
