# Vertex AI + Gemini RAG 知识库 PoC 自动化构建指南

> **目标**: 使用 Google Cloud Vertex AI RAG Engine + Gemini 2.5 Flash 搭建一套端到端的 RAG 知识库概念验证系统
> **执行环境**: Claude Code / 本地终端 (需要 Python 3.8+, gcloud CLI)
> **预计耗时**: 30-60 分钟

---

## 0. 前置条件检查

在开始之前，请确认以下环境已就绪：

```bash
# 检查 Python 版本 (需要 3.8+)
python3 --version

# 检查 gcloud CLI 是否安装
gcloud --version

# 检查当前认证状态
gcloud auth list
```

如果 gcloud 未安装，参考: https://cloud.google.com/sdk/docs/install

---

## 1. 项目初始化

### Task 1.1: 创建项目目录结构

```bash
mkdir -p vertex-ai-rag-poc/{src,data,configs,tests,docs}
cd vertex-ai-rag-poc

# 创建核心文件
touch src/__init__.py
touch src/config.py
touch src/corpus_manager.py
touch src/rag_pipeline.py
touch src/query_engine.py
touch src/cleanup.py
touch tests/test_rag.py
touch configs/settings.yaml
touch requirements.txt
touch main.py
touch .env.example
```

### Task 1.2: 编写 requirements.txt

```txt
google-cloud-aiplatform>=1.60.0
google-cloud-storage>=2.14.0
python-dotenv>=1.0.0
pyyaml>=6.0
rich>=13.0.0
```

### Task 1.3: 安装依赖

```bash
pip install -r requirements.txt
pip install --upgrade google-cloud-aiplatform
```

---

## 2. 认证与服务启用

### Task 2.1: Google Cloud 认证

```bash
# 登录 Google Cloud（会打开浏览器进行 OAuth 授权）
gcloud auth login

# 设置应用默认凭证（Python SDK 会使用这个凭证）
gcloud auth application-default login
```

### Task 2.2: 启用必要的 API

```bash
# 替换为你的实际项目 ID
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"

# 启用 Vertex AI API
gcloud services enable aiplatform.googleapis.com --project=$PROJECT_ID

# 启用 Cloud Storage API
gcloud services enable storage.googleapis.com --project=$PROJECT_ID

# 验证 API 已启用
gcloud services list --enabled --project=$PROJECT_ID | grep -E "(aiplatform|storage)"
```

### Task 2.3: 配置 IAM 权限

```bash
export USER_EMAIL="your-email@domain.com"

# Vertex AI 用户角色
gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="user:$USER_EMAIL" \
  --role="roles/aiplatform.user"

# Cloud Storage 管理角色
gcloud projects add-iam-policy-binding $PROJECT_ID \
  --member="user:$USER_EMAIL" \
  --role="roles/storage.objectAdmin"
```

---

## 3. 数据准备

### Task 3.1: 创建 GCS Bucket 并上传文档

```bash
export BUCKET_NAME="${PROJECT_ID}-rag-poc-data"

# 创建存储桶
gsutil mb -l $REGION gs://$BUCKET_NAME

# 上传测试文档（将你的 PDF/TXT 文件放在 data/ 目录下）
gsutil cp data/*.pdf gs://$BUCKET_NAME/documents/

# 验证上传
gsutil ls gs://$BUCKET_NAME/documents/
```

### Task 3.2: (可选) 准备测试用的示例文档

如果没有现成文档，可以创建一个示例文本用于测试：

```bash
cat > data/sample_knowledge.txt << 'EOF'
# 企业知识库示例文档

## 产品概述
我们的智能合规审查系统是一款面向私人财富管理领域的AI驱动解决方案。
该系统集成了ASR语音识别、LLM语义分析和规则引擎验证等核心技术模块。

## 核心功能
1. 自动化客户确认通话审核：替代人工逐条审听，通过ASR将音频转为文本
2. 语义合规检测：利用LLM理解通话内容语义，判断是否符合监管要求
3. 多维度报告生成：自动生成审核报告，标记风险点和违规项

## 技术架构
- 语音识别层：FunASR (Paraformer + VAD + 标点恢复 + 说话人分离)
- 语义分析层：大语言模型进行意图理解和合规判断
- 规则引擎层：基于业务规则的结构化校验
- 数据存储层：向量数据库 + 关系型数据库混合存储

## 常见问题
Q: 系统支持哪些音频格式？
A: 支持 WAV, MP3, FLAC, OGG 等主流格式，采样率建议 16kHz 以上。

Q: 处理一通30分钟的通话需要多长时间？
A: 在标准配置下，端到端处理时间约2-3分钟，包含转写、分析和报告生成。
EOF

gsutil cp data/sample_knowledge.txt gs://$BUCKET_NAME/documents/
```

---

## 4. 核心代码实现

### Task 4.1: 编写配置模块 `src/config.py`

```python
"""
Vertex AI RAG PoC - 配置管理模块
"""
import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class GCPConfig:
    """Google Cloud Platform 配置"""
    project_id: str = os.getenv("GCP_PROJECT_ID", "your-gcp-project-id")
    region: str = os.getenv("GCP_REGION", "us-central1")


@dataclass
class RAGConfig:
    """RAG 管道配置"""
    # Embedding 模型
    embedding_model: str = "publishers/google/models/text-embedding-005"

    # 分块策略
    chunk_size: int = 512        # 每个文本块的 token 数
    chunk_overlap: int = 100     # 块之间的重叠 token 数

    # 检索配置
    top_k: int = 3                           # 返回最相关的 top-k 个结果
    vector_distance_threshold: float = 0.5   # 向量相似度阈值 (0-1)

    # 生成模型
    generation_model: str = "gemini-2.5-flash"


@dataclass
class StorageConfig:
    """GCS 存储配置"""
    bucket_name: str = os.getenv("GCS_BUCKET_NAME", "")
    document_prefix: str = "documents/"


@dataclass
class AppConfig:
    """应用总配置"""
    gcp: GCPConfig = field(default_factory=GCPConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)

    @property
    def corpus_display_name(self) -> str:
        return f"{self.gcp.project_id}_rag_poc_corpus"

    @property
    def gcs_document_paths(self) -> List[str]:
        return [f"gs://{self.storage.bucket_name}/{self.storage.document_prefix}"]
```

### Task 4.2: 编写语料库管理模块 `src/corpus_manager.py`

```python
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
```

### Task 4.3: 编写 RAG 查询引擎 `src/query_engine.py`

```python
"""
Vertex AI RAG PoC - RAG 查询引擎
支持两种查询模式：
1. 纯检索模式 (Retrieval Only) - 仅返回相关文档片段
2. RAG 生成模式 (Retrieval + Generation) - 检索后由 Gemini 生成回答
"""
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from vertexai import rag
from vertexai.generative_models import GenerativeModel, Tool

from src.config import AppConfig

console = Console()


class QueryEngine:
    """RAG 查询引擎"""

    def __init__(self, config: AppConfig, corpus_name: str):
        self.config = config
        self.corpus_name = corpus_name

        # 检索配置
        self.retrieval_config = rag.RagRetrievalConfig(
            top_k=self.config.rag.top_k,
            filter=rag.Filter(
                vector_distance_threshold=self.config.rag.vector_distance_threshold
            )
        )

        # 初始化 Gemini 模型 (集成 RAG 工具)
        self.rag_model = self._build_rag_model()

    def _build_rag_model(self) -> GenerativeModel:
        """构建集成了 RAG 检索能力的 Gemini 模型"""
        return GenerativeModel(
            model_name=self.config.rag.generation_model,
            tools=[
                Tool.from_retrieval(
                    retrieval=rag.Retrieval(
                        source=rag.VertexRagStore(
                            rag_resources=[
                                rag.RagResource(rag_corpus=self.corpus_name)
                            ],
                            rag_retrieval_config=rag.RagRetrievalConfig(
                                top_k=self.config.rag.top_k
                            )
                        )
                    )
                )
            ]
        )

    def retrieve(self, query: str) -> list:
        """
        纯检索模式：从语料库中检索最相关的文档片段
        返回 top_k 个结果，每个包含文本内容和相似度得分
        """
        console.print(f"\n[bold blue]>>> 检索查询: \"{query}\"[/]")

        response = rag.retrieval_query(
            rag_resources=[
                rag.RagResource(rag_corpus=self.corpus_name)
            ],
            text=query,
            rag_retrieval_config=self.retrieval_config,
        )

        # 格式化输出检索结果
        table = Table(title="检索结果", show_lines=True)
        table.add_column("#", style="cyan", width=3)
        table.add_column("内容片段", style="white", max_width=80)
        table.add_column("相似度", style="green", width=10)

        results = []
        if response.contexts and response.contexts.contexts:
            for i, ctx in enumerate(response.contexts.contexts):
                text_preview = ctx.text[:200] + "..." if len(ctx.text) > 200 else ctx.text
                distance = getattr(ctx, 'distance', 'N/A')
                table.add_row(str(i + 1), text_preview, str(distance))
                results.append({
                    "text": ctx.text,
                    "distance": distance,
                    "source": getattr(ctx, 'source_uri', 'unknown')
                })

        console.print(table)
        return results

    def generate(self, query: str) -> str:
        """
        RAG 生成模式：检索相关上下文 + Gemini 生成回答
        这是完整的 RAG 流程
        """
        console.print(f"\n[bold blue]>>> RAG 生成查询: \"{query}\"[/]")

        response = self.rag_model.generate_content(query)
        answer = response.text

        console.print(Panel(
            answer,
            title="[bold green]Gemini RAG 回答[/]",
            border_style="green",
            padding=(1, 2)
        ))

        return answer

    def interactive_session(self):
        """
        交互式查询会话 - 用于 PoC 演示
        支持命令:
          /retrieve <query>  - 纯检索模式
          /generate <query>  - RAG 生成模式
          /quit              - 退出
        """
        console.print(Panel(
            "[bold]Vertex AI RAG PoC 交互式查询[/]\n\n"
            "命令:\n"
            "  /retrieve <query>  - 纯检索，返回相关文档片段\n"
            "  /generate <query>  - RAG 生成，Gemini 基于检索结果回答\n"
            "  /quit              - 退出会话\n\n"
            "直接输入文本默认使用 RAG 生成模式",
            title="使用说明",
            border_style="blue"
        ))

        while True:
            try:
                user_input = console.input("\n[bold yellow]You > [/]").strip()

                if not user_input:
                    continue
                if user_input.lower() == "/quit":
                    console.print("[dim]会话结束[/]")
                    break
                elif user_input.startswith("/retrieve "):
                    query = user_input[10:]
                    self.retrieve(query)
                elif user_input.startswith("/generate "):
                    query = user_input[10:]
                    self.generate(query)
                else:
                    # 默认 RAG 生成模式
                    self.generate(user_input)

            except KeyboardInterrupt:
                console.print("\n[dim]会话结束[/]")
                break
```

### Task 4.4: 编写主入口 `main.py`

```python
"""
Vertex AI + Gemini RAG 知识库 PoC - 主入口
===================================================
执行完整的 RAG 工作流:
  1. 初始化 Vertex AI
  2. 创建语料库 + Embedding 配置
  3. 导入 GCS 文档
  4. 执行检索与生成查询
  5. (可选) 清理资源
"""
import argparse
import vertexai
from rich.console import Console

from src.config import AppConfig, GCPConfig, StorageConfig
from src.corpus_manager import CorpusManager
from src.query_engine import QueryEngine

console = Console()


def run_full_pipeline(config: AppConfig, cleanup: bool = False):
    """执行完整的 RAG PoC 流程"""

    console.rule("[bold blue] Vertex AI RAG PoC 启动 ")

    # ========== Step 1: 初始化 Vertex AI ==========
    console.print("\n[bold]Step 1/5: 初始化 Vertex AI[/]")
    vertexai.init(
        project=config.gcp.project_id,
        location=config.gcp.region
    )
    console.print(
        f"[green]✓ 已连接到项目 {config.gcp.project_id} "
        f"(Region: {config.gcp.region})[/]"
    )

    # ========== Step 2: 创建语料库 ==========
    console.print("\n[bold]Step 2/5: 创建 RAG 语料库[/]")
    corpus_mgr = CorpusManager(config)
    corpus = corpus_mgr.create_corpus()

    # ========== Step 3: 导入文档 ==========
    console.print("\n[bold]Step 3/5: 导入文档到语料库[/]")
    corpus_mgr.import_documents()

    # ========== Step 4: 执行查询测试 ==========
    console.print("\n[bold]Step 4/5: 执行 RAG 查询测试[/]")
    engine = QueryEngine(config, corpus.name)

    # 测试查询 1: 纯检索
    engine.retrieve("系统支持哪些音频格式？")

    # 测试查询 2: RAG 生成
    engine.generate("请介绍一下智能合规审查系统的核心功能和技术架构")

    # 测试查询 3: 交互式会话 (可选)
    console.print("\n[bold]Step 5/5: 进入交互式查询模式[/]")
    console.print("[dim]输入 /quit 退出交互模式[/]\n")
    engine.interactive_session()

    # ========== 清理资源 ==========
    if cleanup:
        console.rule("[bold red] 清理资源 ")
        corpus_mgr.delete_corpus()
        console.print("[green]✓ 所有资源已清理[/]")
    else:
        console.print(
            f"\n[yellow]⚠ 语料库未删除，资源名称: {corpus.name}[/]\n"
            f"[dim]手动删除命令: python main.py --cleanup-only --corpus-name {corpus.name}[/]"
        )

    console.rule("[bold blue] PoC 执行完成 ")


def cleanup_only(corpus_name: str, config: AppConfig):
    """仅执行资源清理"""
    vertexai.init(project=config.gcp.project_id, location=config.gcp.region)
    console.print(f"[bold red]正在删除语料库: {corpus_name}[/]")
    rag.delete_corpus(corpus_name)
    console.print("[green]✓ 语料库已删除[/]")


def main():
    parser = argparse.ArgumentParser(description="Vertex AI RAG PoC")
    parser.add_argument("--project-id", required=True, help="GCP 项目 ID")
    parser.add_argument("--bucket", required=True, help="GCS 存储桶名称")
    parser.add_argument("--region", default="us-central1", help="GCP 区域")
    parser.add_argument("--cleanup", action="store_true", help="执行完成后清理资源")
    parser.add_argument("--cleanup-only", action="store_true", help="仅清理资源")
    parser.add_argument("--corpus-name", help="语料库名称 (用于 cleanup-only)")

    args = parser.parse_args()

    config = AppConfig(
        gcp=GCPConfig(project_id=args.project_id, region=args.region),
        storage=StorageConfig(bucket_name=args.bucket)
    )

    if args.cleanup_only:
        if not args.corpus_name:
            console.print("[red]错误: --cleanup-only 需要配合 --corpus-name 使用[/]")
            return
        cleanup_only(args.corpus_name, config)
    else:
        run_full_pipeline(config, cleanup=args.cleanup)


if __name__ == "__main__":
    main()
```

### Task 4.5: 编写清理脚本 `src/cleanup.py`

```python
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
```

---

## 5. 测试验证

### Task 5.1: 编写测试脚本 `tests/test_rag.py`

```python
"""
RAG PoC 端到端测试
验证完整流程：创建语料库 → 导入文档 → 检索 → 生成 → 清理
"""
import vertexai
from vertexai import rag
from vertexai.generative_models import GenerativeModel, Tool

from src.config import AppConfig, GCPConfig, StorageConfig


def test_e2e_rag_pipeline():
    """端到端 RAG 流程测试"""

    # --- 配置 (替换为实际值) ---
    config = AppConfig(
        gcp=GCPConfig(project_id="YOUR_PROJECT_ID", region="us-central1"),
        storage=StorageConfig(bucket_name="YOUR_BUCKET_NAME")
    )

    # 1. 初始化
    vertexai.init(project=config.gcp.project_id, location=config.gcp.region)

    # 2. 创建语料库
    embedding_config = rag.RagEmbeddingModelConfig(
        vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
            publisher_model=config.rag.embedding_model
        )
    )
    backend_config = rag.RagVectorDbConfig(
        rag_embedding_model_config=embedding_config
    )
    corpus = rag.create_corpus(
        display_name="test_rag_corpus",
        backend_config=backend_config
    )
    print(f"✓ 语料库创建: {corpus.name}")

    try:
        # 3. 导入文档
        rag.import_files(
            corpus.name,
            config.gcs_document_paths,
            transformation_config=rag.TransformationConfig(
                chunking_config=rag.ChunkingConfig(
                    chunk_size=config.rag.chunk_size,
                    chunk_overlap=config.rag.chunk_overlap
                )
            )
        )
        files = list(rag.list_files(corpus.name))
        assert len(files) > 0, "文档导入失败，语料库为空"
        print(f"✓ 文档导入: {len(files)} 个文件")

        # 4. 纯检索测试
        response = rag.retrieval_query(
            rag_resources=[rag.RagResource(rag_corpus=corpus.name)],
            text="测试查询",
            rag_retrieval_config=rag.RagRetrievalConfig(top_k=3),
        )
        assert response.contexts is not None, "检索未返回结果"
        print(f"✓ 检索测试通过")

        # 5. RAG 生成测试
        rag_model = GenerativeModel(
            model_name=config.rag.generation_model,
            tools=[Tool.from_retrieval(
                retrieval=rag.Retrieval(
                    source=rag.VertexRagStore(
                        rag_resources=[rag.RagResource(rag_corpus=corpus.name)],
                        rag_retrieval_config=rag.RagRetrievalConfig(top_k=3)
                    )
                )
            )]
        )
        gen_response = rag_model.generate_content("总结文档的主要内容")
        assert gen_response.text, "生成模型未返回回答"
        print(f"✓ RAG 生成测试通过")
        print(f"  回答预览: {gen_response.text[:100]}...")

    finally:
        # 6. 清理
        rag.delete_corpus(corpus.name)
        print(f"✓ 语料库已清理")

    print("\n=== 所有测试通过 ===")


if __name__ == "__main__":
    test_e2e_rag_pipeline()
```

---

## 6. 执行流程

### 一键执行 PoC

```bash
# 完整流程 (含交互式查询)
python main.py \
  --project-id YOUR_PROJECT_ID \
  --bucket YOUR_BUCKET_NAME \
  --region us-central1

# 完整流程 + 自动清理
python main.py \
  --project-id YOUR_PROJECT_ID \
  --bucket YOUR_BUCKET_NAME \
  --cleanup

# 仅清理已有语料库
python main.py \
  --project-id YOUR_PROJECT_ID \
  --bucket YOUR_BUCKET_NAME \
  --cleanup-only \
  --corpus-name "projects/xxx/locations/us-central1/ragCorpora/xxx"
```

### 运行测试

```bash
python -m tests.test_rag
```

---

## 7. 最终项目结构

```
vertex-ai-rag-poc/
├── main.py                    # 主入口：完整 RAG 流程编排
├── requirements.txt           # Python 依赖
├── .env.example               # 环境变量模板
├── configs/
│   └── settings.yaml          # (可选) YAML 格式配置
├── src/
│   ├── __init__.py
│   ├── config.py              # 配置管理 (dataclass)
│   ├── corpus_manager.py      # 语料库 CRUD
│   ├── query_engine.py        # 检索 + RAG 生成引擎
│   └── cleanup.py             # 资源清理工具
├── tests/
│   └── test_rag.py            # 端到端测试
├── data/
│   └── sample_knowledge.txt   # 示例文档
└── docs/
    └── architecture.md        # 架构说明
```

---

## 8. 关键参数调优建议

| 参数 | 默认值 | 说明 | 调优方向 |
|------|--------|------|----------|
| `chunk_size` | 512 | 文本块大小 (tokens) | 长文档增大到 1024，短文档可降到 256 |
| `chunk_overlap` | 100 | 块间重叠 | 通常为 chunk_size 的 15-25% |
| `top_k` | 3 | 检索返回数量 | 知识库大时增到 5-10 |
| `vector_distance_threshold` | 0.5 | 相似度阈值 | 精度要求高时提高到 0.7 |
| `generation_model` | gemini-2.5-flash | 生成模型 | 复杂场景可切换到 gemini-2.5-pro |

---

## 9. Claude Code 自动化执行检查清单

> Claude Code 在执行此文档时，应按顺序完成以下 checklist：

- [ ] 确认 Python 3.8+ 和 gcloud CLI 已安装
- [ ] 创建项目目录结构 (Task 1.1)
- [ ] 写入 requirements.txt 并安装依赖 (Task 1.2, 1.3)
- [ ] 完成 Google Cloud 认证 (Task 2.1) — **需要用户手动授权**
- [ ] 启用 Vertex AI 和 GCS API (Task 2.2)
- [ ] 配置 IAM 权限 (Task 2.3)
- [ ] 创建 GCS Bucket 并上传测试文档 (Task 3.1, 3.2)
- [ ] 写入所有 Python 源码文件 (Task 4.1 - 4.5)
- [ ] 写入测试文件 (Task 5.1)
- [ ] 执行端到端测试验证 (Section 6)
- [ ] 确认查询结果符合预期
- [ ] 根据需要执行资源清理

> **注意**: Task 2.1 (gcloud auth) 需要浏览器交互，Claude Code 应提示用户手动完成此步骤后再继续后续任务。
