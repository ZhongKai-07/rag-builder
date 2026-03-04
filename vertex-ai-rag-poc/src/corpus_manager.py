"""
Vertex AI RAG PoC - 语料库 (Corpus) 管理模块
负责创建、导入、查询和清理 RAG 语料库
"""
from typing import Optional
from rich.console import Console
from vertexai import rag

from src.config import AppConfig

console = Console()


class CorpusManager:
    """RAG 语料库生命周期管理"""

    def __init__(self, config: AppConfig):
        self.config = config
        self.corpus = None

    def create_corpus(self) -> rag.RagCorpus:
        """
        Step 1: 创建 RAG 语料库
        - 配置 Embedding 模型 (text-embedding-005)
        - 创建带向量索引的语料库
        """
        console.print("[bold blue]>>> 创建 Embedding 模型配置...[/]")

        embedding_model_config = rag.RagEmbeddingModelConfig(
            vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
                publisher_model=self.config.rag.embedding_model
            )
        )

        backend_config = rag.RagVectorDbConfig(
            rag_embedding_model_config=embedding_model_config
        )

        console.print("[bold blue]>>> 创建 RAG 语料库...[/]")
        self.corpus = rag.create_corpus(
            display_name=self.config.corpus_display_name,
            backend_config=backend_config
        )

        console.print(f"[bold green]✓ 语料库创建成功: {self.corpus.name}[/]")
        return self.corpus

    def import_documents(self, file_paths: Optional[list] = None):
        """
        Step 2: 将 GCS 文档导入语料库
        - 按配置的分块策略切分文档
        - 向量化后存入语料库
        """
        if not self.corpus:
            raise RuntimeError("语料库未创建，请先调用 create_corpus()")

        paths = file_paths or self.config.gcs_document_paths

        console.print(f"[bold blue]>>> 导入文档到语料库...[/]")
        console.print(f"    文件路径: {paths}")
        console.print(
            f"    分块配置: chunk_size={self.config.rag.chunk_size}, "
            f"overlap={self.config.rag.chunk_overlap}"
        )

        rag.import_files(
            self.corpus.name,
            paths,
            transformation_config=rag.TransformationConfig(
                chunking_config=rag.ChunkingConfig(
                    chunk_size=self.config.rag.chunk_size,
                    chunk_overlap=self.config.rag.chunk_overlap
                )
            )
        )

        # 验证导入结果
        files = list(rag.list_files(self.corpus.name))
        console.print(f"[bold green]✓ 导入完成，语料库中共 {len(files)} 个文件[/]")
        for f in files:
            console.print(f"    - {f.display_name}")

        return files

    def list_corpora(self):
        """列出当前项目下所有语料库"""
        corpora = list(rag.list_corpora())
        console.print(f"[bold]当前项目共有 {len(corpora)} 个语料库:[/]")
        for c in corpora:
            console.print(f"    - {c.display_name} ({c.name})")
        return corpora

    def delete_corpus(self):
        """清理语料库资源"""
        if self.corpus:
            console.print(f"[bold red]>>> 删除语料库: {self.corpus.name}[/]")
            rag.delete_corpus(self.corpus.name)
            console.print("[bold green]✓ 语料库已删除[/]")
            self.corpus = None