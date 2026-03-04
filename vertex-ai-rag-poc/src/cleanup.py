"""
资源清理工具 - 批量删除语料库和 GCS 数据
"""
import vertexai
from vertexai import rag
from rich.console import Console
from rich.prompt import Confirm

console = Console()


def cleanup_all_corpora(project_id: str, region: str = "us-central1"):
    """删除项目下所有 RAG 语料库（谨慎使用）"""
    vertexai.init(project=project_id, location=region)

    corpora = list(rag.list_corpora())
    if not corpora:
        console.print("[green]项目中没有语料库需要清理[/]")
        return

    console.print(f"[yellow]发现 {len(corpora)} 个语料库:[/]")
    for c in corpora:
        console.print(f"  - {c.display_name} ({c.name})")

    if Confirm.ask("\n[bold red]确认删除以上所有语料库？"):
        for c in corpora:
            rag.delete_corpus(c.name)
            console.print(f"[red]✗ 已删除: {c.display_name}[/]")
        console.print("[green]✓ 全部清理完成[/]")