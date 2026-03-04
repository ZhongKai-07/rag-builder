"""
Vertex AI + Gemini RAG knowledge-base PoC entrypoint.
"""
from __future__ import annotations

import argparse

import vertexai
from rich.console import Console
from vertexai import rag

from src.config import AppConfig
from src.corpus_manager import CorpusManager
from src.query_engine import QueryEngine

console = Console()


def run_full_pipeline(config: AppConfig, cleanup: bool = False) -> None:
    """Run the full RAG pipeline."""

    console.rule("[bold blue] Vertex AI RAG PoC start ")

    console.print("\n[bold]Step 1/5: Initialize Vertex AI[/]")
    vertexai.init(project=config.gcp.project_id, location=config.gcp.region)
    console.print(
        f"[green]Connected to project {config.gcp.project_id} "
        f"(region: {config.gcp.region})[/]"
    )

    console.print("\n[bold]Step 2/5: Create RAG corpus[/]")
    corpus_mgr = CorpusManager(config)
    corpus = corpus_mgr.create_corpus()

    console.print("\n[bold]Step 3/5: Import documents[/]")
    corpus_mgr.import_documents()

    console.print("\n[bold]Step 4/5: Run RAG checks[/]")
    engine = QueryEngine(config, corpus.name)
    engine.retrieve("Which audio formats are supported?")
    engine.generate("Summarize the system architecture and core capabilities.")

    console.print("\n[bold]Step 5/5: Start interactive session[/]")
    console.print("[dim]Type /quit to exit interactive mode[/]\n")
    engine.interactive_session()

    if cleanup:
        console.rule("[bold red] Cleanup ")
        corpus_mgr.delete_corpus()
        console.print("[green]All resources have been cleaned up[/]")
    else:
        console.print(
            f"\n[yellow]Corpus was kept: {corpus.name}[/]\n"
            f"[dim]Manual cleanup: python main.py --cleanup-only --corpus-name {corpus.name}[/]"
        )

    console.rule("[bold blue] PoC finished ")


def cleanup_only(corpus_name: str, config: AppConfig) -> None:
    """Delete a corpus only."""

    vertexai.init(project=config.gcp.project_id, location=config.gcp.region)
    console.print(f"[bold red]Deleting corpus: {corpus_name}[/]")
    rag.delete_corpus(corpus_name)
    console.print("[green]Corpus deleted[/]")


def build_config(args: argparse.Namespace) -> AppConfig:
    """Load YAML settings first, then overlay CLI arguments."""

    config = AppConfig.from_sources(
        gcp_overrides={
            "project_id": args.project_id,
            "region": args.region,
        },
        storage_overrides={
            "bucket_name": args.bucket,
        },
    )

    missing = []
    if not config.gcp.project_id or config.gcp.project_id == "your-gcp-project-id":
        missing.append("--project-id or gcp.project_id")
    if not config.storage.bucket_name or config.storage.bucket_name == "your-bucket-name":
        missing.append("--bucket or storage.bucket_name")

    if missing:
        raise ValueError(f"Missing required configuration: {', '.join(missing)}")

    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Vertex AI RAG PoC")
    parser.add_argument("--project-id", help="GCP project ID")
    parser.add_argument("--bucket", help="GCS bucket name")
    parser.add_argument("--region", help="GCP region")
    parser.add_argument("--cleanup", action="store_true", help="Clean up after the run")
    parser.add_argument("--cleanup-only", action="store_true", help="Delete resources only")
    parser.add_argument("--corpus-name", help="Corpus name for cleanup-only mode")

    args = parser.parse_args()

    try:
        config = build_config(args)
    except ValueError as exc:
        console.print(f"[red]Configuration error: {exc}[/]")
        return

    if args.cleanup_only:
        if not args.corpus_name:
            console.print("[red]Error: --cleanup-only requires --corpus-name[/]")
            return
        cleanup_only(args.corpus_name, config)
        return

    run_full_pipeline(config, cleanup=args.cleanup)


if __name__ == "__main__":
    main()
