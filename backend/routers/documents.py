from pathlib import Path
from uuid import UUID
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from ..config import settings
from ..database import get_db
from ..exceptions import AppError
from ..models import HRDocument, User
from ..schemas import DeleteResponse, DocumentResponse, DocumentUploadResponse
from ..services.rag_service import ingest_document
from ..services.vector_store import delete_document_chunks
from ..utils.auth_utils import require_staff
from ..utils.helpers import build_storage_path, get_file_extension, normalize_department
from ..utils.logger import logger
router = APIRouter(prefix="/documents", tags=["documents"])
def _validate_upload_file(file: UploadFile) -> tuple[str, int]:
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file provided",
        )

    file_extension = get_file_extension(file.filename)
    allowed_extensions = {"pdf", "docx", "txt"}
    if file_extension not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type. Allowed: {allowed}",
        )

    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)
    max_size_bytes = settings.max_upload_size_mb * 1024 * 1024
    if file_size <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )
    if file_size > max_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File exceeds the {settings.max_upload_size_mb} MB upload limit",
        )

    return file_extension, file_size


def _cleanup_failed_upload(stored_path: Path | None, document: HRDocument | None, *, reason: str) -> None:
    if document is not None:
        try:
            delete_document_chunks(document.id)
        except Exception:
            logger.warning("Failed to clean vector store chunks for document %s after %s", document.id, reason)

    if stored_path and stored_path.exists():
        try:
            stored_path.unlink(missing_ok=True)
        except PermissionError:
            logger.warning("Failed to remove stored file %s after %s", stored_path, reason)


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
def upload_document(
    file: UploadFile = File(...),
    department: str = Form(...),
    current_user: User = Depends(require_staff),
    db: Session = Depends(get_db),
):
    stored_path: Path | None = None
    document: HRDocument | None = None

    try:
        _validate_upload_file(file)
        try:
            normalized_department = normalize_department(department)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        if normalized_department is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Department is required",
            )

        stored_path = build_storage_path(file.filename)
        stored_path.parent.mkdir(parents=True, exist_ok=True)

        document = HRDocument(
            filename=file.filename,
            file_path=str(stored_path),
            department=normalized_department,
            uploaded_by=current_user.id,
            chunk_count=0,
            is_embedded=False,
        )
        db.add(document)
        db.flush()

        with stored_path.open("wb") as buffer:
            buffer.write(file.file.read())

        chunk_count = ingest_document(
            file_path=str(stored_path),
            filename=file.filename,
            department=normalized_department,
            document_id=document.id,
        )

        document.chunk_count = chunk_count
        document.is_embedded = True
        db.commit()
        db.refresh(document)

        logger.info("Document %s uploaded by %s", file.filename, current_user.email)
        return DocumentUploadResponse(
            id=document.id,
            filename=document.filename,
            department=document.department,
            chunk_count=document.chunk_count,
            message="Document uploaded and embedded successfully",
        )
    except AppError:
        db.rollback()
        _cleanup_failed_upload(stored_path, document, reason="application rollback")
        raise
    except HTTPException:
        db.rollback()
        _cleanup_failed_upload(stored_path, None, reason="validation error")
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Document database error: %s", str(exc))
        _cleanup_failed_upload(stored_path, document, reason="database error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded document",
        )
    finally:
        file.file.close()


@router.get("/", response_model=list[DocumentResponse])
def get_documents(
    current_user: User = Depends(require_staff),
    db: Session = Depends(get_db),
):
    try:
        return db.query(HRDocument).order_by(HRDocument.created_at.desc()).all()
    except SQLAlchemyError as exc:
        logger.error("Documents retrieval error: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve documents",
        )


@router.delete("/{doc_id}", response_model=DeleteResponse)
def delete_document(
    doc_id: UUID,
    current_user: User = Depends(require_staff),
    db: Session = Depends(get_db),
):
    document = db.query(HRDocument).filter(HRDocument.id == doc_id).first()
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    file_path = Path(document.file_path)

    try:
        if document.is_embedded:
            delete_document_chunks(document.id)
        if file_path.exists():
            try:
                file_path.unlink()
            except PermissionError:
                logger.warning("Stored file %s could not be deleted immediately", file_path)
        db.delete(document)
        db.commit()

        logger.info("Document %s deleted by %s", document.filename, current_user.email)
        return DeleteResponse(message="Document deleted")
    except AppError:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        logger.error("Document deletion error: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete document",
        )
