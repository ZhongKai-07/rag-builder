"""
Vertex AI RAG PoC configuration helpers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Type, TypeVar

import yaml

T = TypeVar("T")


@dataclass
class GCPConfig:
    """Google Cloud Platform settings."""

    project_id: str = os.getenv("GCP_PROJECT_ID", "your-gcp-project-id")
    region: str = os.getenv("GCP_REGION", "us-central1")


@dataclass
class RAGConfig:
    """RAG pipeline settings."""

    embedding_model: str = "publishers/google/models/text-embedding-005"
    chunk_size: int = 1024
    chunk_overlap: int = 256
    top_k: int = 10
    vector_distance_threshold: float = 0.4
    generation_model: str = "gemini-2.5-pro"
    system_prompt_path: str = "prompt/system_prompt/rag_version2.txt"

    # --- 新增 Reranking 配置 ---
    enable_ranking: bool = True
    ranking_model: str = "semantic-ranker-512@latest"  # 默认支持最大输入 token 为 512 的语义重排模型


@dataclass
class StorageConfig:
    """GCS storage settings."""

    bucket_name: str = os.getenv("GCS_BUCKET_NAME", "")
    document_prefix: str = "learning-material-test/"


@dataclass
class AppConfig:
    """Application settings loaded from YAML, env vars, and code overrides."""

    gcp: Optional[GCPConfig] = None
    rag: Optional[RAGConfig] = None
    storage: Optional[StorageConfig] = None
    project_root: Optional[str] = None
    config_path: Optional[str] = None
    load_from_yaml: bool = True

    def __post_init__(self) -> None:
        config_path = self._resolve_config_path(self.config_path)
        self.config_path = str(config_path)

        yaml_config = self._load_yaml(config_path) if self.load_from_yaml else {}
        self.project_root = str(self._resolve_project_root(config_path, yaml_config))

        self.gcp = self._build_section(GCPConfig, yaml_config.get("gcp"), self.gcp)
        self.rag = self._build_section(RAGConfig, yaml_config.get("rag"), self.rag)
        self.storage = self._build_section(
            StorageConfig, yaml_config.get("storage"), self.storage
        )
        self.rag.system_prompt_path = self.resolve_path(self.rag.system_prompt_path)

    @classmethod
    def from_sources(
        cls,
        *,
        config_path: Optional[str] = None,
        project_root: Optional[str] = None,
        gcp_overrides: Optional[Mapping[str, Any]] = None,
        rag_overrides: Optional[Mapping[str, Any]] = None,
        storage_overrides: Optional[Mapping[str, Any]] = None,
    ) -> "AppConfig":
        """Load YAML first, then apply explicit field-level overrides."""

        config = cls(config_path=config_path, project_root=project_root)
        config._apply_overrides(config.gcp, gcp_overrides)
        config._apply_overrides(config.rag, rag_overrides)
        config._apply_overrides(config.storage, storage_overrides)
        config.rag.system_prompt_path = config.resolve_path(config.rag.system_prompt_path)
        return config

    @property
    def corpus_display_name(self) -> str:
        return f"{self.gcp.project_id}_rag_poc_corpus"

    @property
    def gcs_document_paths(self) -> List[str]:
        return [f"gs://{self.storage.bucket_name}/{self.storage.document_prefix}"]

    def resolve_path(self, path_value: str) -> str:
        """Resolve relative paths against the configured project root."""

        path = Path(path_value).expanduser()
        if not path.is_absolute():
            path = Path(self.project_root) / path
        return str(path.resolve())

    def _resolve_config_path(self, config_path: Optional[str]) -> Path:
        if config_path:
            candidate = Path(config_path).expanduser()
            if candidate.is_absolute():
                return candidate.resolve()
            return (self._configured_root_hint() / candidate).resolve()

        return (self._configured_root_hint() / "configs" / "settings.yaml").resolve()

    def _resolve_project_root(
        self, config_path: Path, yaml_config: Mapping[str, Any]
    ) -> Path:
        if os.getenv("PROJECT_ROOT"):
            return Path(os.getenv("PROJECT_ROOT", "")).expanduser().resolve()

        if self.project_root:
            return Path(self.project_root).expanduser().resolve()

        configured_root = yaml_config.get("project_root")
        if configured_root:
            candidate = Path(configured_root).expanduser()
            if not candidate.is_absolute():
                candidate = config_path.parent / candidate
            return candidate.resolve()

        return self._default_project_root()

    @staticmethod
    def _default_project_root() -> Path:
        return Path(__file__).resolve().parents[1]

    def _configured_root_hint(self) -> Path:
        if os.getenv("PROJECT_ROOT"):
            return Path(os.getenv("PROJECT_ROOT", "")).expanduser().resolve()
        if self.project_root:
            return Path(self.project_root).expanduser().resolve()
        return self._default_project_root()

    @staticmethod
    def _load_yaml(config_path: Path) -> Dict[str, Any]:
        if not config_path.exists():
            return {}

        with config_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}

        if not isinstance(data, dict):
            raise ValueError(f"Config file must contain a mapping: {config_path}")

        return data

    @staticmethod
    def _build_section(
        section_cls: Type[T],
        yaml_values: Optional[Mapping[str, Any]],
        override: Optional[T],
    ) -> T:
        defaults = section_cls()
        AppConfig._apply_overrides(defaults, yaml_values)

        if override is None:
            return defaults

        if not isinstance(override, section_cls):
            raise TypeError(f"Expected {section_cls.__name__}, got {type(override).__name__}")

        # Only override fields whose values differ from class defaults. This keeps
        # YAML values effective when callers instantiate a section with partial args.
        class_defaults = section_cls()
        for field in fields(section_cls):
            value = getattr(override, field.name)
            if value != getattr(class_defaults, field.name):
                setattr(defaults, field.name, value)

        return defaults

    @staticmethod
    def _apply_overrides(target: Any, overrides: Optional[Mapping[str, Any]]) -> None:
        if not overrides:
            return

        allowed_fields = {field.name for field in fields(type(target))}
        for key, value in overrides.items():
            if key in allowed_fields and value is not None:
                setattr(target, key, value)
