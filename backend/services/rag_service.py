from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import hashlib
import math
from pathlib import Path
import re
from typing import Any
from uuid import UUID

from charset_normalizer import from_bytes
from docx import Document as DocxDocument
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.orm import Session

from ..config import settings
from ..exceptions import DocumentProcessingError, ExternalServiceError
from ..models import ChatMessage, HRDocument
from ..utils.logger import logger
from .hr_prompt import HR_SYSTEM_PROMPT
from .llm_service import generate_text
from .vector_store import delete_document_chunks, get_embeddings, get_vector_store, upsert_documents


@dataclass(slots=True)
class ChatResponsePlan:
    sources: list[str]
    prompt: str | None = None
    immediate_response: str | None = None


@dataclass(slots=True)
class RetrievedChunk:
    content: str
    source: str
    section_title: str
    section_path: str
    chunk_id: str
    score: float
    cosine_similarity: float
    section_kind: str
    policy_match: str | None


UNAVAILABLE_POLICY_MESSAGE = (
    "I could not find an exact policy reference in the available documents. "
    "Please contact HR or authorized management for clarification."
)
LLM_FAILURE_POLICY_MESSAGE = (
    "I am unable to verify the requested information against the current EquinoxSphere policy documentation "
    "right now because the local HR assistant model is temporarily unavailable."
)
HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
WORD_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a",
    "about",
    "am",
    "an",
    "and",
    "are",
    "can",
    "do",
    "for",
    "i",
    "if",
    "in",
    "is",
    "me",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "will",
    "with",
}
SECTION_KIND_BIAS = {
    "policy": 0.12,
    "general": 0.02,
    "instruction": -0.08,
    "reference": -0.12,
}
GENERIC_SECTION_TITLES = {
    "ai response",
    "chatbot explanation",
    "consequences",
    "example user questions",
    "key rules",
    "leave types",
    "professional tone",
    "question",
    "requirements",
    "response format",
    "the chatbot must always respond with",
    "violations include",
}
POLICY_PRIORITY_RULES = (
    {
        "name": "Remote Work Policy",
        "query_terms": ("remote", "remotely", "work from home", "telecommute", "wfh", "hybrid"),
        "section_terms": ("remote work",),
    },
    {
        "name": "Leave Policy",
        "query_terms": ("leave", "pto", "vacation", "holiday", "holidays", "sick leave"),
        "section_terms": ("leave policy", "leave & attendance", "leave"),
    },
    {
        "name": "Attendance Policy",
        "query_terms": ("attendance", "late", "lateness", "punctuality", "absent", "absence"),
        "section_terms": ("attendance policy", "leave & attendance", "attendance"),
    },
    {
        "name": "Social Media Policy",
        "query_terms": ("social media", "linkedin", "twitter", "facebook", "instagram", "online reputation"),
        "section_terms": ("social media",),
    },
)


def _format_grounded_response(
    *,
    policy_summary: str,
    relevant_rule: str,
    conditions_or_restrictions: str,
    recommended_action: str,
) -> str:
    return "\n".join(
        [
            f"Policy Summary: {policy_summary}",
            "",
            "Relevant Rule:",
            relevant_rule,
            "",
            f"Conditions or Restrictions: {conditions_or_restrictions}",
            "",
            f"Recommended Action: {recommended_action}",
        ]
    )


def _unavailable_policy_response() -> str:
    return _format_grounded_response(
        policy_summary=UNAVAILABLE_POLICY_MESSAGE,
        relevant_rule="Not specified in the retrieved policy context.",
        conditions_or_restrictions="Not specified in the retrieved policy context.",
        recommended_action="Please contact HR or authorized management for clarification.",
    )


def build_llm_failure_response() -> str:
    return _format_grounded_response(
        policy_summary=LLM_FAILURE_POLICY_MESSAGE,
        relevant_rule="Unable to verify from the available documents at this time.",
        conditions_or_restrictions="Not specified in the retrieved policy context.",
        recommended_action=(
            "Please try again in a few moments. If you need an immediate answer, "
            "contact HR or authorized management for clarification."
        ),
    )


def _trim_prompt_text(value: str, *, max_chars: int) -> str:
    normalized = " ".join(value.split())
    if len(normalized) <= max_chars:
        return normalized
    truncated = normalized[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{truncated}..." if truncated else normalized[:max_chars]


def _normalize_whitespace(value: str) -> str:
    return " ".join(value.split())


def _tokenize(text: str) -> set[str]:
    tokens = set()
    for token in WORD_PATTERN.findall(text.lower()):
        normalized = {
            "remotely": "remote",
            "holidays": "holiday",
            "lateness": "late",
        }.get(token, token)
        if len(normalized) <= 2 or normalized in STOPWORDS:
            continue
        tokens.add(normalized)
    if "social" in tokens and "media" in tokens:
        tokens.add("social media")
    if {"work", "from", "home"} <= tokens:
        tokens.add("work from home")
    return tokens


def _build_prompt_context(retrieved: list[RetrievedChunk]) -> str:
    remaining_chars = settings.prompt_context_max_chars
    prompt_chunks: list[str] = []

    for item in retrieved[: settings.prompt_context_max_chunks]:
        if remaining_chars <= 0:
            break

        raw_content = item.content
        if raw_content.lower().startswith("section:"):
            _, _, raw_content = raw_content.partition("\n")
        content = _trim_prompt_text(raw_content, max_chars=min(remaining_chars, 520))
        if not content:
            continue

        prompt_chunks.append(
            "\n".join(
                [
                    f"Source: {item.source}",
                    f"Section: {item.section_title}",
                    f"Content: {content}",
                ]
            )
        )
        remaining_chars -= len(content)

    return "\n\n".join(prompt_chunks)


def _load_docx(file_path: str) -> list[Document]:
    parsed_document = DocxDocument(file_path)
    paragraphs = [paragraph.text.strip() for paragraph in parsed_document.paragraphs if paragraph.text.strip()]
    content = "\n".join(paragraphs).strip()
    if not content:
        raise DocumentProcessingError("The DOCX file does not contain readable text")
    return [Document(page_content=content, metadata={})]


def _load_text(file_path: str) -> list[Document]:
    raw_bytes = Path(file_path).read_bytes()
    if not raw_bytes:
        raise DocumentProcessingError("The text file is empty")

    decoded_content: str | None = None
    for encoding in ("utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be"):
        try:
            decoded_content = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded_content is None:
        match = from_bytes(raw_bytes).best()
        if match is None or not match.encoding:
            raise DocumentProcessingError("The text file encoding could not be detected")
        decoded_content = str(match)

    content = decoded_content.strip()
    if not content:
        raise DocumentProcessingError("The text file does not contain readable text")

    return [Document(page_content=content, metadata={})]


def _load_documents(file_path: str, filename: str) -> list[Document]:
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        loader = PyPDFLoader(file_path)
        documents = loader.load()
    elif extension == ".docx":
        documents = _load_docx(file_path)
    elif extension == ".txt":
        documents = _load_text(file_path)
    else:
        raise DocumentProcessingError("Unsupported document type")

    if not documents:
        raise DocumentProcessingError("The uploaded document did not contain any readable content")

    return documents


def _classify_section(section_path: str, body: str) -> str:
    path_lower = section_path.lower()
    body_lower = body.lower()

    if any(
        hint in path_lower
        for hint in (
            "sample ai chatbot q&a",
            "example user questions",
            "future expansion capabilities",
            "deployment recommendation",
            "final objective",
            "internal usage notice",
        )
    ):
        return "reference"

    if any(
        hint in path_lower
        for hint in (
            "chatbot response style guidelines",
            "ai behavioral rules",
            "purpose",
            "core function",
            "interactive policy explanation framework",
        )
    ):
        return "instruction"

    if "policy knowledge categories" in path_lower:
        return "policy"

    if any(
        hint in path_lower
        for hint in (
            "policy",
            "code of conduct",
            "disciplinary action",
            "equal opportunity",
            "escalation protocol",
        )
    ):
        return "policy"

    if any(
        hint in body_lower
        for hint in (
            "employees must",
            "employees are required",
            "strictly prohibited",
            "is permitted",
            "are confidential",
            "leave types",
            "violations include",
            "consequences",
            "requirements",
        )
    ):
        return "policy"

    return "general"


def _derive_section_title(section_path_parts: list[str]) -> str:
    cleaned_parts = [part.strip() for part in section_path_parts if part.strip()]
    if not cleaned_parts:
        return "Document Section"

    leaf = cleaned_parts[-1]
    normalized_leaf = leaf.rstrip(":").strip().lower()
    if normalized_leaf in GENERIC_SECTION_TITLES and len(cleaned_parts) >= 2:
        return f"{cleaned_parts[-2]} - {leaf.rstrip(':').strip()}"
    return leaf


def _extract_section_documents(documents: list[Document], filename: str) -> list[Document]:
    extracted_sections: list[Document] = []
    default_title = Path(filename).stem

    for source_document in documents:
        lines = source_document.page_content.splitlines()
        if not lines:
            continue

        base_metadata = dict(source_document.metadata or {})
        heading_stack: list[tuple[int, str]] = []
        current_section_lines: list[str] = []
        current_section_path = [default_title]
        saw_heading = False

        def flush_section() -> None:
            body = "\n".join(current_section_lines).strip()
            if not body:
                return

            section_title = _derive_section_title(current_section_path)
            section_path = " > ".join(current_section_path)
            metadata = dict(base_metadata)
            metadata.update(
                {
                    "section_title": section_title,
                    "section_path": section_path,
                    "section_kind": _classify_section(section_path, body),
                }
            )
            extracted_sections.append(Document(page_content=body, metadata=metadata))

        for raw_line in lines:
            line = raw_line.rstrip()
            stripped = line.strip()
            heading_match = HEADING_PATTERN.match(stripped)

            if heading_match:
                flush_section()
                current_section_lines = []
                saw_heading = True

                level = len(heading_match.group(1))
                title = heading_match.group(2).strip().strip("*").strip()
                heading_stack = [item for item in heading_stack if item[0] < level]
                heading_stack.append((level, title))
                current_section_path = [item[1] for item in heading_stack]
                continue

            if not saw_heading and not heading_stack:
                heading_stack = [(1, default_title)]
                current_section_path = [default_title]

            if stripped == "---" and not current_section_lines:
                continue

            if stripped or current_section_lines:
                current_section_lines.append(line)

        flush_section()

    if not extracted_sections:
        raise DocumentProcessingError("The uploaded document did not contain any readable sections")

    return extracted_sections


def _prepare_document_chunks(
    file_path: str,
    filename: str,
    department: str,
    document_id: UUID,
) -> tuple[list[Document], list[str]]:
    source_documents = _load_documents(file_path, filename)
    section_documents = _extract_section_documents(source_documents, filename)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []
    chunk_ids: list[str] = []
    seen_content_hashes: set[str] = set()
    section_kind_counter = Counter(
        str(section.metadata.get("section_kind", "general"))
        for section in section_documents
    )

    for section in section_documents:
        section_title = str(section.metadata.get("section_title", Path(filename).stem))
        section_path = str(section.metadata.get("section_path", section_title))
        split_parts = text_splitter.split_text(section.page_content)

        for section_chunk_index, chunk_body in enumerate(split_parts):
            normalized_body = chunk_body.strip()
            if not normalized_body:
                continue

            chunk_content = f"Section: {section_title}\n{normalized_body}"
            content_hash = hashlib.sha1(_normalize_whitespace(chunk_content).encode("utf-8")).hexdigest()
            if content_hash in seen_content_hashes:
                logger.warning(
                    "Skipping duplicate chunk during preparation source=%s document_id=%s section=%s",
                    filename,
                    document_id,
                    section_path,
                )
                continue

            seen_content_hashes.add(content_hash)
            chunk_index = len(chunks)
            metadata = dict(section.metadata or {})
            metadata.update(
                {
                    "source": filename,
                    "department": department,
                    "document_id": str(document_id),
                    "chunk_index": chunk_index,
                    "section_chunk_index": section_chunk_index,
                    "content_hash": content_hash,
                    "chunk_chars": len(chunk_content),
                }
            )
            chunks.append(Document(page_content=chunk_content, metadata=metadata))
            chunk_ids.append(f"{document_id}:{chunk_index:04d}")

    if not chunks:
        raise DocumentProcessingError("The uploaded document could not be split into searchable chunks")

    logger.info(
        "Prepared searchable chunks source=%s document_id=%s sections=%s chunks=%s "
        "unique_chunk_ids=%s section_kinds=%s chunk_size=%s overlap=%s",
        filename,
        document_id,
        len(section_documents),
        len(chunks),
        len(set(chunk_ids)),
        dict(section_kind_counter),
        settings.rag_chunk_size,
        settings.rag_chunk_overlap,
    )

    return chunks, chunk_ids


def ingest_document(file_path: str, filename: str, department: str, document_id: UUID) -> int:
    try:
        chunks, chunk_ids = _prepare_document_chunks(file_path, filename, department, document_id)
        upsert_documents(chunks, chunk_ids)
        logger.info("Ingested %s chunks from %s", len(chunks), filename)
        return len(chunks)
    except DocumentProcessingError:
        raise
    except Exception as exc:
        logger.exception("Error ingesting document %s", filename, exc_info=exc)
        raise ExternalServiceError("Failed to generate document embeddings. Verify Ollama and Chroma are running.")


def synchronize_vector_store(db: Session) -> int:
    indexed_documents = (
        db.query(HRDocument)
        .filter(HRDocument.is_embedded.is_(True))
        .order_by(HRDocument.created_at.asc())
        .all()
    )
    if not indexed_documents:
        return 0

    synchronized = 0
    document_metadata_updated = False

    for indexed_document in indexed_documents:
        file_path = Path(indexed_document.file_path)
        if not file_path.exists():
            logger.warning("Indexed document file is missing and cannot be rehydrated: %s", indexed_document.file_path)
            indexed_document.is_embedded = False
            indexed_document.chunk_count = 0
            document_metadata_updated = True
            continue

        try:
            delete_document_chunks(indexed_document.id)
        except Exception:
            logger.debug("No existing chunks to clear for document %s before synchronization", indexed_document.id)

        try:
            chunks, chunk_ids = _prepare_document_chunks(
                str(file_path),
                indexed_document.filename,
                indexed_document.department or "General",
                indexed_document.id,
            )
            upsert_documents(chunks, chunk_ids)
            if indexed_document.chunk_count != len(chunks):
                indexed_document.chunk_count = len(chunks)
                document_metadata_updated = True
            synchronized += 1
        except DocumentProcessingError as exc:
            logger.warning("Skipping document %s during vector sync: %s", indexed_document.filename, str(exc))
        except Exception as exc:
            logger.exception("Failed to synchronize document %s", indexed_document.filename, exc_info=exc)
            raise ExternalServiceError("Failed to rebuild the HR knowledge base. Verify Ollama and Chroma are running.")

    if document_metadata_updated:
        db.commit()

    return synchronized


def _materialize_collection_field(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(float(a) * float(b) for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(value) * float(value) for value in left))
    right_norm = math.sqrt(sum(float(value) * float(value) for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _matched_policy_names(query: str) -> list[str]:
    normalized_query = query.lower()
    matches: list[str] = []
    for rule in POLICY_PRIORITY_RULES:
        if any(term in normalized_query for term in rule["query_terms"]):
            matches.append(str(rule["name"]))
    return matches


def _policy_match_boost(
    *,
    matched_policies: list[str],
    section_title: str,
    section_path: str,
    section_kind: str,
    content: str,
) -> tuple[float, str | None]:
    if not matched_policies:
        return 0.0, None

    section_haystack = f"{section_title} {section_path}".lower()
    content_lower = content.lower()
    fallback_boost = 0.0
    fallback_match: str | None = None

    for rule in POLICY_PRIORITY_RULES:
        if rule["name"] not in matched_policies:
            continue

        section_terms = tuple(str(term) for term in rule["section_terms"])
        if any(term in section_haystack for term in section_terms):
            return 0.22, str(rule["name"])

        if section_kind == "policy" and any(term in content_lower for term in section_terms):
            fallback_boost = max(fallback_boost, 0.08)
            fallback_match = str(rule["name"])

    return fallback_boost, fallback_match


def _query_overlap_bonus(query_terms: set[str], candidate_text: str) -> float:
    if not query_terms:
        return 0.0
    overlap = len(query_terms & _tokenize(candidate_text))
    return min(0.08, overlap * 0.04)


def _log_retrieval_results(
    *,
    query: str,
    matched_policies: list[str],
    vector_count: int,
    ranked_candidates: list[RetrievedChunk],
    selected_chunks: list[RetrievedChunk],
) -> None:
    logger.info(
        "RAG retrieval query=%r matched_policies=%s vector_count=%s candidates=%s selected=%s threshold=%.2f top_k=%s",
        query,
        matched_policies or ["<none>"],
        vector_count,
        len(ranked_candidates),
        len(selected_chunks),
        settings.retrieval_score_threshold,
        settings.retrieval_k,
    )

    for index, candidate in enumerate(ranked_candidates[: settings.retrieval_candidate_pool], start=1):
        logger.info(
            "RAG candidate rank=%s score=%.3f cosine=%.3f source=%s section=%s kind=%s policy_match=%s chunk_id=%s preview=%s",
            index,
            candidate.score,
            candidate.cosine_similarity,
            candidate.source,
            candidate.section_title,
            candidate.section_kind,
            candidate.policy_match or "<none>",
            candidate.chunk_id,
            _trim_prompt_text(candidate.content, max_chars=180),
        )

    if not selected_chunks:
        logger.info("RAG selected_context=<none>")
        return

    for index, candidate in enumerate(selected_chunks, start=1):
        logger.info(
            "RAG selected rank=%s score=%.3f source=%s section=%s chunk_id=%s preview=%s",
            index,
            candidate.score,
            candidate.source,
            candidate.section_title,
            candidate.chunk_id,
            _trim_prompt_text(candidate.content, max_chars=220),
        )


def retrieve_context(query: str) -> list[RetrievedChunk]:
    if not query.strip():
        return []

    try:
        vector_store = get_vector_store()
        collection = vector_store._collection
        payload = collection.get(include=["documents", "metadatas", "embeddings"])

        ids = _materialize_collection_field(payload.get("ids"))
        documents = _materialize_collection_field(payload.get("documents"))
        metadatas = _materialize_collection_field(payload.get("metadatas"))
        embeddings = _materialize_collection_field(payload.get("embeddings"))

        if not ids or not documents or not embeddings:
            _log_retrieval_results(
                query=query,
                matched_policies=[],
                vector_count=len(ids),
                ranked_candidates=[],
                selected_chunks=[],
            )
            return []

        query_embedding = get_embeddings().embed_query(query)
        matched_policies = _matched_policy_names(query)
        query_terms = _tokenize(query)
        ranked_candidates: list[RetrievedChunk] = []

        for chunk_id, content, metadata, embedding in zip(ids, documents, metadatas, embeddings, strict=False):
            if not content or embedding is None:
                continue

            metadata = metadata or {}
            section_title = str(metadata.get("section_title", "Document Section"))
            section_path = str(metadata.get("section_path", section_title))
            section_kind = str(metadata.get("section_kind", "general"))
            cosine_similarity = _cosine_similarity(query_embedding, list(embedding))
            policy_boost, policy_match = _policy_match_boost(
                matched_policies=matched_policies,
                section_title=section_title,
                section_path=section_path,
                section_kind=section_kind,
                content=str(content),
            )
            overlap_bonus = _query_overlap_bonus(query_terms, f"{section_title} {content}")
            score = max(
                0.0,
                min(
                    1.0,
                    cosine_similarity
                    + SECTION_KIND_BIAS.get(section_kind, 0.0)
                    + policy_boost
                    + overlap_bonus,
                ),
            )

            ranked_candidates.append(
                RetrievedChunk(
                    content=str(content),
                    source=str(metadata.get("source", "Unknown")),
                    section_title=section_title,
                    section_path=section_path,
                    chunk_id=str(chunk_id),
                    score=score,
                    cosine_similarity=cosine_similarity,
                    section_kind=section_kind,
                    policy_match=policy_match,
                )
            )

        ranked_candidates.sort(
            key=lambda item: (item.score, item.cosine_similarity, item.section_kind == "policy"),
            reverse=True,
        )

        selected_chunks: list[RetrievedChunk] = []
        seen_hashes: set[str] = set()
        for candidate in ranked_candidates:
            if candidate.score < settings.retrieval_score_threshold:
                continue

            content_hash = hashlib.sha1(_normalize_whitespace(candidate.content).encode("utf-8")).hexdigest()
            if content_hash in seen_hashes:
                continue

            seen_hashes.add(content_hash)
            selected_chunks.append(candidate)
            if len(selected_chunks) >= settings.retrieval_k:
                break

        _log_retrieval_results(
            query=query,
            matched_policies=matched_policies,
            vector_count=len(ids),
            ranked_candidates=ranked_candidates,
            selected_chunks=selected_chunks,
        )
        return selected_chunks
    except Exception as exc:
        logger.exception("Context retrieval failed", exc_info=exc)
        raise ExternalServiceError("The HR knowledge base is temporarily unavailable. Please try again in a moment.")


def build_chat_response_plan(
    user_message: str,
    session_id: UUID,
    employee_name: str,
    department: str,
    db: Session,
) -> ChatResponsePlan:
    embedded_document_count = (
        db.query(HRDocument)
        .filter(HRDocument.is_embedded.is_(True))
        .count()
    )
    if embedded_document_count == 0:
        logger.info("Chat request received before any HR documents were indexed")
        return ChatResponsePlan(
            immediate_response=_unavailable_policy_response(),
            sources=[],
        )

    history_message_limit = min(settings.chat_history_limit, settings.prompt_history_messages)
    chat_messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(history_message_limit)
        .all()
    )
    chat_messages.reverse()

    chat_history = "\n".join(
        f"{'User' if message.role == 'user' else 'ARIA'}: {_trim_prompt_text(message.content, max_chars=280)}"
        for message in chat_messages
    )

    retrieved = retrieve_context(user_message)
    sources = list(dict.fromkeys(item.source for item in retrieved))

    if not retrieved:
        return ChatResponsePlan(
            immediate_response=_unavailable_policy_response(),
            sources=[],
        )

    prompt_context = _build_prompt_context(retrieved)
    if not prompt_context:
        return ChatResponsePlan(
            immediate_response=_unavailable_policy_response(),
            sources=[],
        )

    logger.info(
        "RAG prompt context prepared query=%r selected_sources=%s context_chars=%s sections=%s",
        user_message,
        sources,
        len(prompt_context),
        [item.section_title for item in retrieved],
    )

    prompt = PromptTemplate(
        template=HR_SYSTEM_PROMPT,
        input_variables=[
            "company_name",
            "hr_email",
            "current_date",
            "employee_name",
            "department",
            "context",
            "chat_history",
            "user_message",
        ],
    )

    prompt_inputs = {
        "company_name": settings.company_name,
        "hr_email": settings.hr_email,
        "current_date": datetime.utcnow().strftime("%Y-%m-%d"),
        "employee_name": employee_name,
        "department": department,
        "context": prompt_context,
        "chat_history": chat_history,
        "user_message": _trim_prompt_text(user_message, max_chars=500),
    }

    prompt_text = prompt.format(**prompt_inputs)
    return ChatResponsePlan(
        prompt=prompt_text,
        sources=sources,
    )


async def generate_response(
    user_message: str,
    session_id: UUID,
    employee_name: str,
    department: str,
    db: Session,
) -> dict[str, Any]:
    plan = build_chat_response_plan(
        user_message=user_message,
        session_id=session_id,
        employee_name=employee_name,
        department=department,
        db=db,
    )
    if plan.immediate_response is not None:
        return {
            "response": plan.immediate_response,
            "sources": plan.sources,
        }
    if not plan.prompt:
        raise ExternalServiceError("Failed to prepare the LLM prompt.")

    response_text = await generate_text(plan.prompt)
    return {
        "response": response_text,
        "sources": plan.sources,
    }
