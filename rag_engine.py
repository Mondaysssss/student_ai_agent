"""Local course knowledge-base storage and provider-backed RAG operations."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import chromadb
import pdfplumber
from google import genai
from google.genai import types

from config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LOCAL_EMBEDDING_MODEL,
    MAX_CHUNK_SIZE,
    NO_RELEVANT_CONTENT,
)

logger = logging.getLogger(__name__)
CHROMA_WRITE_BATCH_SIZE = 500
LOCAL_EMBEDDING_BATCH_SIZE = 16


class CourseRAGEngine:
    """Manage per-course PDF data, local vectors, retrieval, and remote answers."""

    REGISTRY_NAME = "knowledge_bases.json"

    def __init__(
        self,
        data_dir: Path,
        upload_dir: Path,
        vector_dir: Path,
        api_key: str | None = None,
        *,
        base_url: str = "https://api.lk888.ai",
        model: str = DEFAULT_GEMINI_MODEL,
        embedding_model: str = DEFAULT_LOCAL_EMBEDDING_MODEL,
        model_cache_dir: Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.upload_dir = Path(upload_dir)
        self.vector_dir = Path(vector_dir)
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embedding_model = embedding_model
        self.model_cache_dir = Path(model_cache_dir) if model_cache_dir else self.data_dir.parent / "model_cache"
        self.registry_path = self.data_dir / self.REGISTRY_NAME
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        self._chroma: chromadb.PersistentClient | None = None
        self._genai: genai.Client | None = None
        self._embedding_model: Any | None = None

    @property
    def chroma(self) -> chromadb.PersistentClient:
        if self._chroma is None:
            self._chroma = chromadb.PersistentClient(path=str(self.vector_dir))
        return self._chroma

    @property
    def genai_client(self) -> genai.Client:
        if not self.api_key:
            raise ValueError(
                "请先在项目根目录的 .env 中配置 GEMINI_API_KEY：自用填服务商密钥，试用填网关 token。"
            )
        if self._genai is None:
            self._genai = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(base_url=self.base_url, api_version="v1beta"),
            )
        return self._genai

    @property
    def local_embedding_model(self) -> Any:
        """Load and cache the multilingual embedding model on this computer."""
        if self._embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self.model_cache_dir.mkdir(parents=True, exist_ok=True)
                self._embedding_model = SentenceTransformer(
                    self.embedding_model,
                    cache_folder=str(self.model_cache_dir),
                )
            except Exception as exc:
                logger.error("Local embedding model load failed (%s)", type(exc).__name__)
                raise RuntimeError(
                    "本地向量模型加载失败。首次使用需要联网下载模型，请检查网络、磁盘空间和依赖安装。"
                ) from exc
        return self._embedding_model

    def _read_registry(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {"knowledge_bases": []}
        try:
            registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("课程数据文件无法读取，请检查 data/knowledge_bases.json。") from exc
        if not isinstance(registry, dict) or not isinstance(registry.get("knowledge_bases"), list):
            raise RuntimeError("课程数据文件格式无效，请备份后修复 data/knowledge_bases.json。")
        return registry

    def _write_registry(self, registry: dict[str, Any]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.data_dir,
                prefix="registry-",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(registry, temporary_file, ensure_ascii=False, indent=2)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, self.registry_path)
        except OSError as exc:
            if temporary_path:
                temporary_path.unlink(missing_ok=True)
            raise RuntimeError("保存课程信息失败，请检查项目目录权限和磁盘空间。") from exc

    @staticmethod
    def _collection_name(kb_id: str) -> str:
        return f"course_{uuid.UUID(kb_id).hex}"

    def _find_kb(self, kb_id: str, registry: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            normalized_id = str(uuid.UUID(kb_id))
        except (ValueError, AttributeError, TypeError) as exc:
            raise ValueError("课程标识无效。") from exc
        registry = registry or self._read_registry()
        for kb in registry["knowledge_bases"]:
            if kb.get("id") == normalized_id:
                return kb
        raise ValueError("找不到该课程知识库，可能已被删除。")

    def _course_upload_dir(self, kb_id: str) -> Path:
        return self.upload_dir / uuid.UUID(kb_id).hex

    @staticmethod
    def _is_missing_collection_error(error: Exception) -> bool:
        if error.__class__.__name__ in {"NotFoundError", "InvalidCollectionException"}:
            return True
        return isinstance(error, ValueError) and "does not exist" in str(error).lower()

    def create_kb(self, kb_name: str) -> dict[str, Any]:
        name = kb_name.strip()
        if not name:
            raise ValueError("课程名称不能为空。")
        registry = self._read_registry()
        if any(kb.get("name", "").casefold() == name.casefold() for kb in registry["knowledge_bases"]):
            raise ValueError("已存在同名课程知识库。")

        kb = {
            "id": str(uuid.uuid4()),
            "name": name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "documents": [],
        }
        course_dir = self._course_upload_dir(kb["id"])
        course_dir.mkdir(parents=True, exist_ok=False)
        registry["knowledge_bases"].append(kb)
        try:
            self._write_registry(registry)
        except Exception:
            shutil.rmtree(course_dir, ignore_errors=True)
            raise
        logger.info("Created course knowledge base id=%s", kb["id"])
        return kb.copy()

    def list_all_kb(self) -> list[dict[str, Any]]:
        return [kb.copy() for kb in self._read_registry()["knowledge_bases"]]

    def list_documents(self, kb_id: str) -> list[dict[str, Any]]:
        kb = self._find_kb(kb_id)
        return [document.copy() for document in kb.get("documents", [])]

    def delete_kb(self, kb_id: str) -> None:
        registry = self._read_registry()
        kb = self._find_kb(kb_id, registry)
        course_dir = self._course_upload_dir(kb["id"])

        try:
            try:
                self.chroma.delete_collection(name=self._collection_name(kb["id"]))
            except Exception as exc:
                if not self._is_missing_collection_error(exc):
                    raise
            if course_dir.exists():
                shutil.rmtree(course_dir)
            registry["knowledge_bases"] = [item for item in registry["knowledge_bases"] if item["id"] != kb["id"]]
            self._write_registry(registry)
        except Exception as exc:
            logger.exception("Could not fully delete course id=%s", kb["id"])
            raise RuntimeError("课程删除未能完全完成，请重试；课程记录会保留以便恢复清理。") from exc
        logger.info("Deleted course knowledge base id=%s", kb["id"])

    def delete_document(self, kb_id: str, doc_id: str) -> None:
        registry = self._read_registry()
        kb = self._find_kb(kb_id, registry)
        document = next((item for item in kb.get("documents", []) if item.get("id") == doc_id), None)
        if document is None:
            raise ValueError("找不到该 PDF 文档，可能已被删除。")

        try:
            try:
                collection = self.chroma.get_collection(name=self._collection_name(kb["id"]))
                collection.delete(where={"doc_id": doc_id})
            except Exception as exc:
                if not self._is_missing_collection_error(exc):
                    raise
            pdf_path = self._course_upload_dir(kb["id"]) / f"{uuid.UUID(doc_id).hex}.pdf"
            pdf_path.unlink(missing_ok=True)
            kb["documents"] = [item for item in kb["documents"] if item.get("id") != doc_id]
            self._write_registry(registry)
        except Exception as exc:
            logger.exception("Could not fully delete document id=%s from course id=%s", doc_id, kb["id"])
            raise RuntimeError("文档删除未能完全完成，请重试。") from exc
        logger.info("Deleted document id=%s from course id=%s", doc_id, kb["id"])

    @staticmethod
    def split_page_text(text: str, chunk_size: int, overlap: int) -> list[str]:
        """Split one page into deterministic overlapping character windows."""
        if chunk_size <= 0:
            raise ValueError("分块大小必须大于 0。")
        if chunk_size > MAX_CHUNK_SIZE:
            raise ValueError(f"分块大小不能超过 {MAX_CHUNK_SIZE} 个字符。")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("分块重叠必须大于或等于 0，且小于分块大小。")

        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        stride = chunk_size - overlap
        chunks: list[str] = []
        start = 0
        while start < len(cleaned):
            end = min(start + chunk_size, len(cleaned))
            chunk = cleaned[start:end]
            if chunk:
                chunks.append(chunk)
            if end == len(cleaned):
                break
            start += stride
        return chunks

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized text vectors locally with one multilingual model."""
        if not texts:
            return []
        try:
            vectors = self.local_embedding_model.encode(
                texts,
                batch_size=LOCAL_EMBEDDING_BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return vectors.tolist()
        except Exception as exc:
            logger.error("Local embedding failed (%s) for %d item(s)", type(exc).__name__, len(texts))
            if isinstance(exc, RuntimeError) and "本地向量模型加载失败" in str(exc):
                raise
            raise RuntimeError("本地文本向量化失败，请检查本机内存、模型文件和依赖安装。") from exc

    def upload_and_ingest_pdf(
        self,
        kb_id: str,
        file_name: str,
        file_bytes: bytes,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> dict[str, Any]:
        """Extract, chunk, embed, and persist one text-based PDF."""
        kb = self._find_kb(kb_id)
        safe_name = Path(file_name.replace("\\", "/")).name.strip()
        if not safe_name.lower().endswith(".pdf"):
            raise ValueError("请上传 PDF 文件。")
        if not file_bytes:
            raise ValueError("上传的 PDF 文件为空。")
        # Validate parameters before parsing or making a billable API request.
        self.split_page_text("validation", chunk_size, overlap)

        try:
            with pdfplumber.open(BytesIO(file_bytes)) as pdf:
                page_chunks: list[tuple[str, int]] = []
                page_count = len(pdf.pages)
                for page_number, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    page_chunks.extend(
                        (chunk, page_number)
                        for chunk in self.split_page_text(text, chunk_size, overlap)
                    )
        except Exception as exc:
            logger.info("PDF parsing failed for course id=%s", kb["id"])
            raise ValueError("无法读取这个 PDF，请确认文件未损坏且格式有效。") from exc

        if not page_chunks:
            raise ValueError("这个 PDF 没有可提取的文本内容；扫描件 OCR 暂不支持。")

        doc_id = str(uuid.uuid4())
        doc_hex = uuid.UUID(doc_id).hex
        chunk_ids = [f"{doc_hex}_{index}" for index in range(len(page_chunks))]
        texts = [chunk for chunk, _ in page_chunks]
        metadatas = [
            {
                "kb_id": kb["id"],
                "doc_id": doc_id,
                "file_name": safe_name,
                "page_number": page_number,
            }
            for _, page_number in page_chunks
        ]
        course_dir = self._course_upload_dir(kb["id"])
        course_dir.mkdir(parents=True, exist_ok=True)
        final_pdf_path = course_dir / f"{doc_hex}.pdf"
        temporary_pdf_path: Path | None = None
        collection = None
        document = {
            "id": doc_id,
            "file_name": safe_name,
            "page_count": page_count,
            "chunk_count": len(texts),
            "ingested_at": datetime.now(timezone.utc).isoformat(),
            "chunk_size": chunk_size,
            "overlap": overlap,
            "status": "processing",
        }
        staged_registry: dict[str, Any] | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=course_dir, prefix=f".{doc_hex}-", suffix=".tmp", delete=False
            ) as temporary_file:
                temporary_pdf_path = Path(temporary_file.name)
                temporary_file.write(file_bytes)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            staged_registry = self._read_registry()
            staged_kb = self._find_kb(kb["id"], staged_registry)
            staged_kb.setdefault("documents", []).append(document.copy())
            self._write_registry(staged_registry)

            vectors = self._embed_texts(texts)
            collection = self.chroma.get_or_create_collection(
                name=self._collection_name(kb["id"]),
                metadata={"hnsw:space": "cosine", "kb_id": kb["id"]},
            )
            for start in range(0, len(chunk_ids), CHROMA_WRITE_BATCH_SIZE):
                end = start + CHROMA_WRITE_BATCH_SIZE
                collection.add(
                    ids=chunk_ids[start:end],
                    embeddings=vectors[start:end],
                    documents=texts[start:end],
                    metadatas=metadatas[start:end],
                )
            os.replace(temporary_pdf_path, final_pdf_path)
            temporary_pdf_path = None

            ready_registry = self._read_registry()
            ready_kb = self._find_kb(kb["id"], ready_registry)
            ready_document = next(item for item in ready_kb["documents"] if item["id"] == doc_id)
            ready_document["status"] = "ready"
            self._write_registry(ready_registry)
            document["status"] = "ready"
        except Exception as exc:
            rollback_succeeded = collection is None
            if collection is not None:
                try:
                    collection.delete(where={"doc_id": doc_id})
                    rollback_succeeded = True
                except Exception:
                    logger.exception("Could not roll back partial vectors for document id=%s", doc_id)
            if temporary_pdf_path is not None:
                temporary_pdf_path.unlink(missing_ok=True)
            final_pdf_path.unlink(missing_ok=True)
            if staged_registry is not None and rollback_succeeded:
                try:
                    cleanup_registry = self._read_registry()
                    cleanup_kb = self._find_kb(kb["id"], cleanup_registry)
                    cleanup_kb["documents"] = [
                        item for item in cleanup_kb.get("documents", []) if item.get("id") != doc_id
                    ]
                    self._write_registry(cleanup_registry)
                except Exception:
                    logger.exception("Could not remove failed ingestion record id=%s", doc_id)
            elif staged_registry is not None:
                try:
                    failed_registry = self._read_registry()
                    failed_kb = self._find_kb(kb["id"], failed_registry)
                    failed_document = next(
                        item for item in failed_kb["documents"] if item.get("id") == doc_id
                    )
                    failed_document["status"] = "cleanup_required"
                    self._write_registry(failed_registry)
                except Exception:
                    logger.exception("Could not persist failed cleanup record id=%s", doc_id)
            if isinstance(exc, (ValueError, RuntimeError)):
                raise
            logger.exception("PDF ingestion failed for course id=%s", kb["id"])
            raise RuntimeError("PDF 处理失败，请确认依赖已安装且本机磁盘可写。") from exc

        logger.info("Ingested document id=%s into course id=%s with %d chunks", doc_id, kb["id"], len(texts))
        return document.copy()

    def retrieve_context(self, kb_id: str, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Retrieve relevant chunks only from the selected course collection."""
        kb = self._find_kb(kb_id)
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("请输入问题后再查询。")
        if top_k <= 0:
            raise ValueError("检索数量必须大于 0。")
        try:
            collection = self.chroma.get_collection(name=self._collection_name(kb["id"]))
        except Exception as exc:
            if self._is_missing_collection_error(exc):
                return []
            logger.error("Could not open Chroma collection (%s) for course id=%s", type(exc).__name__, kb["id"])
            raise RuntimeError("无法打开当前课程的本地向量库。") from exc
        ready_document_ids = [
            item["id"]
            for item in kb.get("documents", [])
            if item.get("status", "ready") == "ready"
        ]
        if not ready_document_ids:
            return []
        eligible_filter = {"doc_id": {"$in": ready_document_ids}}
        # ChromaDB 1.5.x Collection.count() does not accept a `where` filter.
        # Count the collection, then apply the document filter in query() below.
        count = collection.count()
        if count == 0:
            return []

        query_vector = self._embed_texts([cleaned_query])[0]
        try:
            result = collection.query(
                query_embeddings=[query_vector],
                n_results=min(top_k, count),
                where=eligible_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.exception("Chroma retrieval failed for course id=%s", kb["id"])
            raise RuntimeError("本地向量检索失败，请检查课程向量库。") from exc

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        contexts: list[dict[str, Any]] = []
        for text, metadata in zip(documents, metadatas):
            if not text or not metadata or metadata.get("kb_id") != kb["id"]:
                continue
            contexts.append(
                {
                    "text": text,
                    "file_name": metadata.get("file_name", "未知文件"),
                    "page_number": int(metadata.get("page_number", 0)),
                }
            )
        return contexts

    def answer_question(
        self,
        kb_id: str,
        query: str,
        top_k: int = 4,
        *,
        use_model_knowledge: bool = False,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Answer from lecture passages, optionally supplementing with model knowledge."""
        answered_history = [item for item in (history or []) if item.get("status") == "answered"]
        retrieval_query = " ".join(
            [item["question"] for item in answered_history[-3:]] + [query]
        )
        contexts = self.retrieve_context(kb_id, retrieval_query, top_k)
        if not contexts and not use_model_knowledge:
            return {
                "answer": NO_RELEVANT_CONTENT,
                "sources": [],
                "status": "refused",
                "use_model_knowledge": False,
            }

        source_set: set[tuple[str, int]] = set()
        sources: list[dict[str, Any]] = []
        context_parts: list[str] = []
        for item in contexts:
            source = (item["file_name"], item["page_number"])
            context_parts.append(
                f"[Document: {item['file_name']} | Page: {item['page_number']}]\n{item['text']}"
            )
            if source not in source_set:
                source_set.add(source)
                sources.append({"file_name": source[0], "page_number": source[1]})

        from prompt_template import (
            STRICT_SYSTEM_PROMPT,
            SUPPLEMENT_SYSTEM_PROMPT,
            format_user_prompt,
        )

        try:
            response = self.genai_client.models.generate_content(
                model=self.model,
                contents=format_user_prompt(
                    "\n\n".join(context_parts),
                    query,
                    answered_history[-8:],
                    use_model_knowledge=use_model_knowledge,
                ),
                config=types.GenerateContentConfig(
                    system_instruction=(
                        SUPPLEMENT_SYSTEM_PROMPT if use_model_knowledge else STRICT_SYSTEM_PROMPT
                    )
                ),
            )
            answer = (response.text or "").strip()
        except Exception as exc:
            logger.error("Chat provider request failed (%s) for course id=%s", type(exc).__name__, kb_id)
            raise RuntimeError("木子-Ai 回答服务暂时不可用，请检查网络、API Key 和模型配置。") from exc

        if not answer:
            raise RuntimeError("木子-Ai 没有返回回答，请稍后重试。")
        refused = "[[NOT_ANSWERED]]" in answer
        answer = answer.replace("[[NOT_ANSWERED]]", "").strip()
        if not answer:
            answer = NO_RELEVANT_CONTENT
            refused = True
        return {
            "answer": answer,
            "sources": sources,
            "status": "refused" if refused else "answered",
            "use_model_knowledge": use_model_knowledge,
        }
