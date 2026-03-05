# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Vertex AI + Gemini RAG (Retrieval-Augmented Generation) knowledge base Proof of Concept (PoC). The system uses Google Cloud Vertex AI RAG Engine with Gemini 2.5 Pro to build an end-to-end RAG knowledge base for document retrieval and AI-powered question answering.

**Current Status (2026-03-04):**
- Core RAG pipeline implemented and functional
- Supports semantic ranking/reranking (semantic-ranker-512@latest)
- Configuration management via YAML + environment variables + CLI overrides
- Interactive query session with both retrieval-only and RAG generation modes
- Sample knowledge base ready at `vertex-ai-rag-poc/data/sample_knowledge.txt`

**To Run:**
```bash
cd vertex-ai-rag-poc
python main.py --project-id YOUR_PROJECT_ID --bucket YOUR_BUCKET_NAME
```

## Key Dependencies

- `google-cloud-aiplatform>=1.60.0` - Vertex AI SDK
- `google-cloud-storage>=2.14.0` - Cloud Storage SDK
- `python-dotenv>=1.0.0` - Environment variable management
- `pyyaml>=6.0` - YAML configuration
- `rich>=13.0.0` - Terminal UI

## Common Commands

```bash
# Install dependencies
pip install -r requirements.txt
pip install --upgrade google-cloud-aiplatform

# Run the main RAG pipeline
python main.py \
  --project-id YOUR_PROJECT_ID \
  --bucket YOUR_BUCKET_NAME \
  --region us-central1

# Run with auto cleanup after execution
python main.py \
  --project-id YOUR_PROJECT_ID \
  --bucket YOUR_BUCKET_NAME \
  --cleanup

# Cleanup only (delete existing corpus)
python main.py \
  --project-id YOUR_PROJECT_ID \
  --bucket YOUR_BUCKET_NAME \
  --cleanup-only \
  --corpus-name "projects/xxx/locations/us-central1/ragCorpora/xxx"

# Run tests
python -m tests.test_rag
```

## Environment Setup

1. Copy `.env.example` to `.env` and configure:
   - `GCP_PROJECT_ID` - Your GCP project ID
   - `GCS_BUCKET_NAME` - GCS bucket for document storage
   - `GCP_REGION` - GCP region (default: us-central1)
   - `USER_EMAIL` - Your Google account email

2. Authenticate with Google Cloud:
   ```bash
   gcloud auth login
   gcloud auth application-default login
   ```

3. Enable required APIs:
   ```bash
   gcloud services enable aiplatform.googleapis.com --project=$PROJECT_ID
   gcloud services enable storage.googleapis.com --project=$PROJECT_ID
   ```

## Architecture

The project follows a modular architecture under `vertex-ai-rag-poc/`:

- **main.py** - Entry point that orchestrates the full RAG pipeline
- **src/config.py** - Configuration management using dataclasses, loads from YAML first, then applies env var and CLI overrides
- **src/corpus_manager.py** - RAG corpus lifecycle management (create, import, list, delete)
- **src/query_engine.py** - Query engine supporting retrieval-only and RAG generation modes, with semantic ranking integration
- **src/cleanup.py** - Resource cleanup utilities
- **configs/settings.yaml** - Main configuration file (YAML-based)
- **data/** - Sample knowledge documents
- **prompt/system_prompt/** - System prompts for RAG generation (rag_version1.txt, rag_version2.txt)
- **tests/test_rag.py** - Unit tests

## RAG Configuration

Key settings in `configs/settings.yaml`:
- `embedding_model`: text-embedding-005
- `generation_model`: gemini-2.5-pro
- `chunk_size`: 512 (configurable)
- `chunk_overlap`: 120 (configurable)
- `enable_ranking`: true (semantic-reranking enabled)
- `ranking_model`: semantic-ranker-512@latest

## Important Notes

- The PoC is designed to work with Google Cloud Vertex AI RAG Engine
- Corpus creation and document import may take several minutes
- Use `--cleanup` flag to automatically delete resources after testing to avoid incurring charges
- The guide file `vertex-ai-rag-poc-claude-code-guide.md` contains detailed step-by-step instructions for setting up the complete system