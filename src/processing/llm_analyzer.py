"""
LLM-powered paper summarization and glossary extraction via Ollama.
"""

from pathlib import Path

from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from loguru import logger

from ..models import AppConfig, Paper

DEFAULT_CONFIG_PATH = "config/defaults.json"

SUMMARY_TEMPLATE = PromptTemplate(
    input_variables=["title", "abstract"],
    template=(
        "You are a research assistant. Summarize this paper in 3-5 concise sentences, "
        "covering the problem, approach, and key findings.\n\n"
        "Title: {title}\n"
        "Abstract: {abstract}\n\n"
        "Summary:"
    ),
)

GLOSSARY_TEMPLATE = PromptTemplate(
    input_variables=["title", "abstract"],
    template=(
        "Extract 5-10 key technical terms from this research paper and provide "
        "a one-sentence definition for each. Return the result as a JSON object "
        "where keys are terms and values are definitions.\n\n"
        "Title: {title}\n"
        "Abstract: {abstract}\n\n"
        "Technical Glossary (JSON):"
    ),
)

DETAILED_SUMMARY_TEMPLATE = PromptTemplate(
    input_variables=["title", "abstract", "topic"],
    template=(
        "You are a research expert in {topic}. Analyze this paper and write a "
        "detailed 4-5 paragraph summary covering:\n"
        "1. Main research problem and motivation\n"
        "2. Key methodology or approach\n"
        "3. Important theoretical concepts\n"
        "4. Main findings and contributions\n"
        "5. Significance to the {topic} field\n\n"
        "Title: {title}\n"
        "Abstract: {abstract}\n\n"
        "Detailed Summary:"
    ),
)

RELEVANCE_CHECK_TEMPLATE = PromptTemplate(
    input_variables=["title", "abstract_snippet", "topic"],
    template=(
        'Is this paper specifically about "{topic}"?\n\n'
        "Title: {title}\n"
        "Abstract: {abstract_snippet}\n\n"
        "The paper must directly focus on {topic} as a core subject. "
        "A paper that only mentions related keywords but is really about "
        "a different subject does NOT count.\n\n"
        "Answer YES or NO only:"
    ),
)


class PaperSummarizer:
    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        config = AppConfig.model_validate_json(Path(config_path).read_text())

        self.llm = Ollama(
            model=config.llm_model,
            temperature=0.3,
        )

    def generate_summary(self, paper: Paper) -> str:
        """Generate a short 3-5 sentence summary."""
        try:
            prompt = SUMMARY_TEMPLATE.format(title=paper.title, abstract=paper.abstract)
            return self.llm.invoke(prompt).strip()
        except Exception as e:
            logger.error(f"Summary generation failed for {paper.id}: {e}")
            return ""

    def generate_detailed_summary(self, paper: Paper, topic: str) -> str:
        """Generate a longer, topic-contextualised summary."""
        try:
            prompt = DETAILED_SUMMARY_TEMPLATE.format(
                title=paper.title, abstract=paper.abstract, topic=topic,
            )
            return self.llm.invoke(prompt).strip()
        except Exception as e:
            logger.error(f"Detailed summary failed: {e}")
            return "Summary unavailable."

    def generate_glossary(self, paper: Paper) -> str:
        """Extract key technical terms with definitions."""
        try:
            prompt = GLOSSARY_TEMPLATE.format(title=paper.title, abstract=paper.abstract)
            return self.llm.invoke(prompt).strip()
        except Exception as e:
            logger.error(f"Glossary generation failed: {e}")
            return ""

    def check_relevance(self, paper: Paper, topic: str) -> bool:
        """Ask the LLM whether a paper is relevant to a topic."""
        try:
            prompt = RELEVANCE_CHECK_TEMPLATE.format(
                title=paper.title,
                abstract_snippet=paper.abstract[:300],
                topic=topic,
            )
            response = self.llm.invoke(prompt).strip().upper()
            return "YES" in response
        except Exception as e:
            logger.error(f"Relevance check failed: {e}")
            return False

    def process_papers_batch(self, papers: list[Paper]) -> list[Paper]:
        """Enrich a list of papers with summaries and glossaries."""
        for paper in papers:
            logger.info(f"Processing: {paper.title[:60]}...")
            paper.summary = self.generate_summary(paper)
            paper.glossary = self.generate_glossary(paper)
        logger.info(f"Processed {len(papers)} papers")
        return papers
