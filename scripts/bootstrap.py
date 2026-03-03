"""
One-time setup: create directories, verify dependencies, and initialise databases.
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def create_directories() -> None:
    for d in ("data", "data/logs"):
        path = PROJECT_ROOT / d
        path.mkdir(parents=True, exist_ok=True)
        print(f"  [ok] {d}/")


def check_dependencies() -> bool:
    packages = [
        "langchain",
        "streamlit",
        "arxiv",
        "chromadb",
        "tinydb",
        "ollama",
        "loguru",
        "pydantic",
    ]
    missing = []
    for pkg in packages:
        try:
            __import__(pkg)
            print(f"  [ok] {pkg}")
        except ImportError:
            missing.append(pkg)
            print(f"  [missing] {pkg}")

    if missing:
        print(f"\n  Install missing packages: pip install {' '.join(missing)}")
        return False
    return True


def check_ollama() -> bool:
    try:
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
        if result.returncode != 0:
            print("  [error] Ollama not running — install from https://ollama.ai")
            return False

        print("  [ok] Ollama is installed")

        if "llama3.1:8b" in result.stdout:
            print("  [ok] llama3.1:8b model available")
            return True

        print("  [missing] Run: ollama pull llama3.1:8b")
        return False

    except FileNotFoundError:
        print("  [error] Ollama not in PATH — install from https://ollama.ai")
        return False


def init_databases() -> bool:
    try:
        from src.database.metadata_store import PaperDatabase
        from src.database.vector_store import VectorDatabase

        PaperDatabase()
        print("  [ok] TinyDB")
        VectorDatabase()
        print("  [ok] ChromaDB")
        return True
    except Exception as e:
        print(f"  [error] {e}")
        return False


def main() -> None:
    print("ArXiv Research Agent — Setup\n" + "=" * 40)

    print("\n1. Directories")
    create_directories()

    print("\n2. Python dependencies")
    deps_ok = check_dependencies()

    print("\n3. Ollama")
    ollama_ok = check_ollama()

    print("\n4. Databases")
    db_ok = init_databases()

    print("\n" + "=" * 40)
    if deps_ok and ollama_ok and db_ok:
        print("Setup complete.\n")
        print("  streamlit run dashboard.py     # start the dashboard")
        print("  python scripts/run_pipeline.py # run daily discovery")
    else:
        print("Setup finished with warnings — resolve the issues above.")


if __name__ == "__main__":
    main()
