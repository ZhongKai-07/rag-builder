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