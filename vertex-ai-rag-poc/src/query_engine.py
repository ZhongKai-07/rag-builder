"""
Vertex AI RAG PoC query engine.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from vertexai import rag
from vertexai.generative_models import GenerativeModel, Tool

from src.config import AppConfig

console = Console()


class QueryEngine:
    """RAG query engine."""

    def __init__(self, config: AppConfig, corpus_name: str):
        self.config = config
        self.corpus_name = corpus_name
        
        # 1. 组装 Ranking 配置
        ranking_config = None
        if getattr(self.config.rag, "enable_ranking", False):
            ranking_config = rag.Ranking(
                rank_service=rag.RankService(model_name=self.config.rag.ranking_model)
            )

        # 2. 将 Ranking 注入全局检索配置
        self.retrieval_config = rag.RagRetrievalConfig(
            top_k=self.config.rag.top_k,
            filter=rag.Filter(
                vector_distance_threshold=self.config.rag.vector_distance_threshold
            ),
            ranking=ranking_config,  # 原生集成 Vertex AI Reranker
        )
        self.rag_model = self._build_rag_model()

    def _build_rag_model(self) -> GenerativeModel:
        """Build a Gemini model with RAG retrieval and system instructions."""

        prompt_path = Path(self.config.resolve_path(self.config.rag.system_prompt_path))
        system_instruction = self._load_system_instruction(prompt_path)

        return GenerativeModel(
            model_name=self.config.rag.generation_model,
            system_instruction=system_instruction,
            tools=[
                Tool.from_retrieval(
                    retrieval=rag.Retrieval(
                        source=rag.VertexRagStore(
                            rag_resources=[rag.RagResource(rag_corpus=self.corpus_name)],
                            # 3. 此处原为新建的 config，现改为复用全局配置，让大模型 RAG 生成时也具备重排能力
                            rag_retrieval_config=self.retrieval_config, 
                        )
                    )
                )
            ],
        )

    def _load_system_instruction(self, prompt_path: Path) -> list[str]:
        try:
            if prompt_path.exists():
                with prompt_path.open("r", encoding="utf-8") as handle:
                    system_prompt = handle.read().strip()
                console.print(
                    f"[dim green]Loaded system prompt: {escape(str(prompt_path))}[/]"
                )
                return [system_prompt]

            console.print(
                f"[bold red]Warning: system prompt not found: {escape(str(prompt_path))}[/]"
            )
        except Exception as exc:
            console.print(
                f"[bold red]Failed to load system prompt: {escape(str(exc))}[/]"
            )

        return [
            "You are an internal knowledge-base assistant.",
            "Answer strictly from retrieved context and do not invent facts.",
        ]

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        """Retrieval-only mode."""

        console.print(f'\n[bold blue]>>> Retrieval query: "{query}"[/]')

        response = rag.retrieval_query(
            rag_resources=[rag.RagResource(rag_corpus=self.corpus_name)],
            text=query,
            rag_retrieval_config=self.retrieval_config,
        )

        table = Table(title="Retrieval results", show_lines=True)
        table.add_column("#", style="cyan", width=3)
        table.add_column("Chunk", style="white", max_width=80)
        table.add_column("Distance", style="green", width=12)

        results = []
        if response.contexts and response.contexts.contexts:
            for index, ctx in enumerate(response.contexts.contexts, start=1):
                text_preview = ctx.text[:200] + "..." if len(ctx.text) > 200 else ctx.text
                distance = self._first_defined(
                    getattr(ctx, "distance", None),
                    getattr(ctx, "score", None),
                    getattr(ctx, "similarity_score", None),
                )
                distance_str = f"{distance:.4f}" if distance is not None else "N/A"

                table.add_row(str(index), text_preview, distance_str)
                results.append(
                    {
                        "text": ctx.text,
                        "distance": distance,
                        "source": getattr(ctx, "source_uri", "unknown"),
                    }
                )

        console.print(table)
        return results

    def generate(self, query: str) -> str:
        """Retrieval + generation mode."""

        console.print(f'\n[bold blue]>>> RAG generation query: "{query}"[/]')

        response = self.rag_model.generate_content(query)
        answer = response.text

        try:
            if response.candidates and response.candidates[0].grounding_metadata:
                metadata = response.candidates[0].grounding_metadata

                if getattr(metadata, "grounding_supports", None):
                    for support in metadata.grounding_supports:
                        segment = getattr(support, "segment", None)
                        if not segment or not getattr(segment, "text", None):
                            continue

                        indices = [
                            str(chunk_index + 1)
                            for chunk_index in support.grounding_chunk_indices
                        ]
                        if indices:
                            marker = f" [cyan]\\[{','.join(indices)}][/cyan]"
                            answer = answer.replace(segment.text, segment.text + marker)

                console.print(
                    Panel(
                        answer,
                        title="[bold green]Gemini RAG answer[/]",
                        border_style="green",
                        padding=(1, 2),
                    )
                )

                if getattr(metadata, "grounding_chunks", None):
                    console.print("\n[bold yellow]Grounding sources:[/]")
                    for index, chunk in enumerate(metadata.grounding_chunks, start=1):
                        ctx = getattr(chunk, "retrieved_context", None)
                        if not ctx:
                            continue

                        uri = getattr(ctx, "uri", "unknown")
                        title = getattr(ctx, "title", "untitled chunk")
                        chunk_text = getattr(ctx, "text", "")

                        console.print(f"  [cyan][{index}][/cyan] Document: {title}")
                        console.print(f"      [dim]URI: {uri}[/dim]")

                        if chunk_text:
                            preview_text = chunk_text.replace("\n", " ").strip()
                            if len(preview_text) > 150:
                                preview_text = preview_text[:150] + "..."
                            console.print(f"      [green]Snippet:[/] {preview_text}\n")
            else:
                console.print(
                    Panel(
                        answer,
                        title="[bold green]Gemini RAG answer[/]",
                        border_style="green",
                    )
                )
        except Exception as exc:
            console.print(f"\n[dim red]Failed to render citations: {str(exc)}[/dim]")
            console.print(Panel(answer, title="[bold green]Gemini RAG answer[/]"))

        return answer

    def interactive_session(self) -> None:
        """Interactive query loop."""

        console.print(
            Panel(
                "[bold]Vertex AI RAG PoC interactive session[/]\n\n"
                "Commands:\n"
                "  /retrieve <query>  - retrieval only\n"
                "  /generate <query>  - retrieval plus generation\n"
                "  /quit              - exit\n\n"
                "Plain text input defaults to generation mode.",
                title="Usage",
                border_style="blue",
            )
        )

        while True:
            try:
                user_input = console.input("\n[bold yellow]You > [/]").strip()
                if not user_input:
                    continue
                if user_input.lower() == "/quit":
                    console.print("[dim]Session ended[/]")
                    break
                if user_input.startswith("/retrieve "):
                    self.retrieve(user_input[10:])
                elif user_input.startswith("/generate "):
                    self.generate(user_input[10:])
                else:
                    self.generate(user_input)
            except KeyboardInterrupt:
                console.print("\n[dim]Session ended[/]")
                break

    @staticmethod
    def _first_defined(*values: Optional[Any]) -> Optional[Any]:
        for value in values:
            if value is not None:
                return value
        return None
