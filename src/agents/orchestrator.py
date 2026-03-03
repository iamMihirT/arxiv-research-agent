"""
LangChain-based agent that orchestrates the full
paper-discovery -> storage -> ranking workflow.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain_core.tools import BaseTool
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.llms import Ollama
from langchain_core.callbacks import CallbackManagerForToolRun
from langchain.memory import ConversationBufferMemory
from loguru import logger

from ..models import AppConfig, Paper
from ..discovery.paper_client import ArxivFetcher, TopicFilter
from ..database.metadata_store import PaperDatabase
from ..database.vector_store import VectorDatabase

DEFAULT_CONFIG_PATH = "config/defaults.json"


class PaperDiscoveryTool(BaseTool):
    """LangChain tool — fetches papers from ArXiv."""

    name: str = "paper_discovery"
    description: str = "Discover new research papers from ArXiv based on topics"

    arxiv_fetcher: Any = None
    topic_filter: Any = None

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.arxiv_fetcher = ArxivFetcher()
        self.topic_filter = TopicFilter()

    def _run(self, query: str = "daily", run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            if query == "daily":
                papers = self.arxiv_fetcher.fetch_daily_papers()
            else:
                papers = self.arxiv_fetcher.fetch_papers_for_topic(query, max_results=10)

            filtered = self.topic_filter.filter_papers(papers)
            return json.dumps({
                "status": "success",
                "papers_found": len(filtered),
                "papers": [
                    {"id": p.id, "title": p.title, "topics": p.topics}
                    for p in filtered[:5]
                ],
            })
        except Exception as e:
            logger.error(f"Discovery tool error: {e}")
            return json.dumps({"status": "error", "message": str(e)})


class DatabaseStorageTool(BaseTool):
    """LangChain tool — persists papers to TinyDB + ChromaDB."""

    name: str = "database_storage"
    description: str = "Store discovered papers in TinyDB and ChromaDB"

    db: Any = None
    vector_db: Any = None

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.db = PaperDatabase()
        self.vector_db = VectorDatabase()

    def _run(self, papers_json: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            raw_papers = json.loads(papers_json)
            papers = [Paper(**p) for p in raw_papers]
            stored = sum(1 for p in papers if self.db.insert_paper(p))
            vectors = self.vector_db.batch_add_papers(papers)
            return json.dumps({
                "status": "success",
                "papers_stored": stored,
                "vectors_added": vectors,
            })
        except Exception as e:
            logger.error(f"Storage tool error: {e}")
            return json.dumps({"status": "error", "message": str(e)})


class RelevanceRankingTool(BaseTool):
    """LangChain tool — ranks papers by semantic relevance."""

    name: str = "relevance_ranking"
    description: str = "Calculate relevance scores for papers based on user interests"

    vector_db: Any = None
    config: Any = None

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.vector_db = VectorDatabase()
        self.config = AppConfig.model_validate_json(Path(DEFAULT_CONFIG_PATH).read_text())

    def _run(self, papers_json: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        try:
            raw_papers = json.loads(papers_json)
            papers = [Paper(**p) for p in raw_papers]
            ranked = self.vector_db.batch_calculate_relevance(papers, self.config.research_topics)

            threshold = self.config.relevance_threshold * 100
            relevant = [p for p in ranked if p.relevance_score >= threshold]

            return json.dumps({
                "status": "success",
                "total_papers": len(papers),
                "relevant_papers": len(relevant),
                "top_papers": [
                    {"id": p.id, "title": p.title, "relevance_score": p.relevance_score}
                    for p in relevant[:10]
                ],
            })
        except Exception as e:
            logger.error(f"Ranking tool error: {e}")
            return json.dumps({"status": "error", "message": str(e)})


class DiscoveryAgent:
    """Orchestrates the multi-step discovery workflow via LangChain."""

    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        self.config = AppConfig.model_validate_json(Path(config_path).read_text())

        self.llm = Ollama(
            model=self.config.llm_model,
            temperature=0.1,
        )

        self.tools = [
            PaperDiscoveryTool(),
            DatabaseStorageTool(),
            RelevanceRankingTool(),
        ]

        self.prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a research paper discovery agent. Execute tasks in order: "
             "discovery -> storage -> ranking. Provide clear status updates."),
            ("human", "{input}"),
            ("assistant", "{agent_scratchpad}"),
        ])

        self.memory = ConversationBufferMemory(
            memory_key="chat_history", return_messages=True
        )

        self.agent = create_openai_functions_agent(
            llm=self.llm, tools=self.tools, prompt=self.prompt
        )

        self.executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            memory=self.memory,
            verbose=True,
            max_iterations=5,
        )

    def run_daily_discovery(self, topics: Optional[list[str]] = None) -> dict:
        """Run the full discovery pipeline for the given (or default) topics."""
        topics = topics or self.config.research_topics
        logger.info(f"Starting daily discovery for {topics}")

        try:
            result = self.executor.invoke({
                "input": (
                    f"Execute daily paper discovery for topics: {', '.join(topics)}.\n"
                    "1. Use paper_discovery to find new papers\n"
                    "2. Use database_storage to store them\n"
                    "3. Use relevance_ranking to rank by relevance\n"
                    "Provide a summary of papers discovered and stored."
                )
            })
            return {"status": "success", "result": result, "timestamp": datetime.now().isoformat()}
        except Exception as e:
            logger.error(f"Daily discovery failed: {e}")
            return {"status": "error", "message": str(e), "timestamp": datetime.now().isoformat()}

    def search_papers(self, query: str) -> dict:
        """On-demand search for a specific query."""
        logger.info(f"Searching for: {query}")
        try:
            result = self.executor.invoke({
                "input": (
                    f'Search for research papers on: "{query}".\n'
                    "1. Use paper_discovery with this query\n"
                    "2. Use relevance_ranking to score the results"
                )
            })
            return {"status": "success", "query": query, "result": result, "timestamp": datetime.now().isoformat()}
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return {"status": "error", "message": str(e), "timestamp": datetime.now().isoformat()}

    def get_agent_status(self) -> dict:
        db = PaperDatabase()
        vector_db = VectorDatabase()
        return {
            "agent_type": "LangChain Discovery Agent",
            "recent_papers": len(db.get_recent_papers(days=1)),
            "vector_stats": vector_db.get_index_stats(),
            "topics": self.config.research_topics,
            "llm_model": self.config.llm_model,
            "status": "active",
        }
