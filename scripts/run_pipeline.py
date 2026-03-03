"""
Automated daily paper discovery.
Run via cron or manually: python scripts/run_pipeline.py
"""

import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from loguru import logger

from src.agents.orchestrator import DiscoveryAgent
from src.processing.llm_analyzer import PaperSummarizer
from src.database.metadata_store import PaperDatabase
from src.database.vector_store import VectorDatabase

logger.add(
    "data/logs/pipeline_{time}.log",
    rotation="1 day",
    retention="30 days",
    level="INFO",
)


def main() -> bool:
    logger.info("=" * 50)
    logger.info("Pipeline Started")
    logger.info(f"Timestamp: {datetime.now().isoformat()}")
    logger.info("=" * 50)

    try:
        agent = DiscoveryAgent()
        summarizer = PaperSummarizer()
        db = PaperDatabase()
        vector_db = VectorDatabase()

        logger.info("Running discovery agent...")
        result = agent.run_daily_discovery()

        if result["status"] != "success":
            logger.error(f"Discovery failed: {result.get('message', 'unknown')}")
            return False

        logger.info("Retrieving papers for LLM processing...")
        recent = db.get_recent_papers(days=1, limit=25)

        if not recent:
            logger.info("No new papers to process")
            return True

        logger.info(f"Processing {len(recent)} papers")

        batch_size = 5
        for i in range(0, len(recent), batch_size):
            batch = recent[i : i + batch_size]
            logger.info(f"Batch {i // batch_size + 1}")
            processed = summarizer.process_papers_batch(batch)
            for paper in processed:
                db.insert_paper(paper)

        logger.info("Updating vector embeddings...")
        vector_db.batch_add_papers(recent)

        logger.info("Cleaning up old papers...")
        cleaned = db.cleanup_old_papers(days=30)

        stats = vector_db.get_index_stats()
        logger.info("=" * 50)
        logger.info(f"Papers processed : {len(recent)}")
        logger.info(f"Papers cleaned up: {cleaned}")
        logger.info(f"Vector index size: {stats['total_papers']}")
        logger.info("=" * 50)

        return True

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
