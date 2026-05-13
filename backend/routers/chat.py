import json
from datetime import datetime, timezone
from time import perf_counter
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..database import get_db
from ..exceptions import AppError
from ..models import ChatMessage, ChatSession, User
from ..schemas import ChatResponse, DeleteResponse, MessageRequest, MessageResponse, SessionCreate, SessionResponse
from ..services.llm_service import generate_text, stream_text
from ..services.rag_service import ChatResponsePlan, build_chat_response_plan
from ..utils.auth_utils import get_current_user
from ..utils.logger import logger


router = APIRouter(prefix="/chat", tags=["chat"])
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _wants_event_stream(request: Request) -> bool:
    return "text/event-stream" in request.headers.get("accept", "").lower()


def _format_sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _chunk_text(text: str, *, chunk_size: int = 96):
    for index in range(0, len(text), chunk_size):
        yield text[index:index + chunk_size]


def _normalize_chat_error(exc: AppError) -> HTTPException:
    status_code = exc.status_code if exc.status_code in {400, 404} else status.HTTP_500_INTERNAL_SERVER_ERROR
    return HTTPException(status_code=status_code, detail=exc.detail)


def _persist_chat_messages(
    *,
    db: Session,
    session_id: UUID,
    user_id: UUID,
    user_message: str,
    assistant_message: str,
) -> None:
    current_session = (
        db.query(ChatSession)
        .filter(
            ChatSession.id == session_id,
            ChatSession.user_id == user_id,
        )
        .first()
    )
    if current_session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )

    try:
        db.add(
            ChatMessage(
                session_id=session_id,
                role="user",
                content=user_message,
            )
        )
        db.add(
            ChatMessage(
                session_id=session_id,
                role="assistant",
                content=assistant_message,
            )
        )
        current_session.updated_at = datetime.now(timezone.utc)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Message persistence error: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save chat messages",
        ) from exc


async def _resolve_response_text(plan: ChatResponsePlan) -> str:
    if plan.immediate_response is not None:
        return plan.immediate_response.strip()
    if not plan.prompt:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to prepare the LLM prompt",
        )
    try:
        return await generate_text(plan.prompt)
    except AppError as exc:
        raise _normalize_chat_error(exc) from exc


async def _read_first_token(token_stream) -> str:
    async for chunk in token_stream:
        if chunk:
            return chunk
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="LLM returned an empty response",
    )


@router.post("/session", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
def create_session(
    payload: SessionCreate | None = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    session_name = payload.session_name if payload and payload.session_name else None
    if not session_name:
        session_name = f"Chat {datetime.now().strftime('%Y-%m-%d %H:%M')}"

    new_session = ChatSession(user_id=current_user.id, session_name=session_name)

    try:
        db.add(new_session)
        db.commit()
        db.refresh(new_session)
        logger.info("New session created for user %s", current_user.email)
        return new_session
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Session creation error: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create session",
        )


@router.post("/message", response_model=ChatResponse)
async def send_message(
    request: Request,
    message_data: MessageRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    started_at = perf_counter()
    request_id = getattr(getattr(request, "state", None), "request_id", None)
    user_message = message_data.message.strip()
    if not user_message:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message cannot be empty",
        )

    logger.info(
        "Chat request started session_id=%s user_id=%s request_id=%s",
        message_data.session_id,
        current_user.id,
        request_id,
    )

    try:
        session = (
            db.query(ChatSession)
            .filter(
                ChatSession.id == message_data.session_id,
                ChatSession.user_id == current_user.id,
            )
            .first()
        )
    except SQLAlchemyError as exc:
        logger.error("Session lookup error: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load session",
        ) from exc

    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )

    try:
        plan = build_chat_response_plan(
            user_message=user_message,
            session_id=message_data.session_id,
            employee_name=current_user.username,
            department=current_user.department or "General",
            db=db,
        )
    except AppError as exc:
        raise _normalize_chat_error(exc) from exc
    except Exception as exc:
        logger.exception("Chat request preparation failed", exc_info=exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to prepare chat response",
        ) from exc

    if not _wants_event_stream(request):
        response_text = await _resolve_response_text(plan)
        _persist_chat_messages(
            db=db,
            session_id=message_data.session_id,
            user_id=current_user.id,
            user_message=user_message,
            assistant_message=response_text,
        )
        duration_ms = (perf_counter() - started_at) * 1000
        logger.info(
            "Chat request completed session_id=%s stream=false duration_ms=%.2f request_id=%s",
            message_data.session_id,
            duration_ms,
            request_id,
        )
        return ChatResponse(
            response=response_text,
            session_id=message_data.session_id,
            sources=plan.sources,
        )

    if plan.immediate_response is not None:
        response_text = plan.immediate_response.strip()

        async def static_event_stream():
            try:
                yield _format_sse(
                    "metadata",
                    {
                        "session_id": str(message_data.session_id),
                        "sources": plan.sources,
                    },
                )
                for chunk in _chunk_text(response_text):
                    yield _format_sse("token", {"token": chunk})

                _persist_chat_messages(
                    db=db,
                    session_id=message_data.session_id,
                    user_id=current_user.id,
                    user_message=user_message,
                    assistant_message=response_text,
                )
                duration_ms = (perf_counter() - started_at) * 1000
                logger.info(
                    "Chat request completed session_id=%s stream=true duration_ms=%.2f request_id=%s",
                    message_data.session_id,
                    duration_ms,
                    request_id,
                )
                yield _format_sse(
                    "done",
                    {
                        "response": response_text,
                        "session_id": str(message_data.session_id),
                        "sources": plan.sources,
                    },
                )
            except HTTPException as exc:
                yield _format_sse(
                    "error",
                    {
                        "detail": exc.detail,
                        "status_code": exc.status_code,
                        "request_id": request_id,
                    },
                )
            except Exception as exc:
                db.rollback()
                logger.exception("Streaming chat failed", exc_info=exc)
                yield _format_sse(
                    "error",
                    {
                        "detail": "Internal server error",
                        "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
                        "request_id": request_id,
                    },
                )

        return StreamingResponse(
            static_event_stream(),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    if not plan.prompt:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to prepare the LLM prompt",
        )

    token_stream = stream_text(plan.prompt)
    try:
        first_token = await _read_first_token(token_stream)
    except AppError as exc:
        raise _normalize_chat_error(exc) from exc

    async def event_stream():
        response_parts = [first_token]
        try:
            yield _format_sse(
                "metadata",
                {
                    "session_id": str(message_data.session_id),
                    "sources": plan.sources,
                },
            )
            yield _format_sse("token", {"token": first_token})

            async for chunk in token_stream:
                if not chunk:
                    continue
                response_parts.append(chunk)
                yield _format_sse("token", {"token": chunk})

            response_text = "".join(response_parts).strip()
            if not response_text:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="LLM returned an empty response",
                )

            _persist_chat_messages(
                db=db,
                session_id=message_data.session_id,
                user_id=current_user.id,
                user_message=user_message,
                assistant_message=response_text,
            )
            duration_ms = (perf_counter() - started_at) * 1000
            logger.info(
                "Chat request completed session_id=%s stream=true duration_ms=%.2f request_id=%s",
                message_data.session_id,
                duration_ms,
                request_id,
            )
            yield _format_sse(
                "done",
                {
                    "response": response_text,
                    "session_id": str(message_data.session_id),
                    "sources": plan.sources,
                },
            )
        except HTTPException as exc:
            yield _format_sse(
                "error",
                {
                    "detail": exc.detail,
                    "status_code": exc.status_code,
                    "request_id": request_id,
                },
            )
        except AppError as exc:
            normalized_error = _normalize_chat_error(exc)
            yield _format_sse(
                "error",
                {
                    "detail": normalized_error.detail,
                    "status_code": normalized_error.status_code,
                    "request_id": request_id,
                },
            )
        except Exception as exc:
            db.rollback()
            logger.exception("Streaming chat failed", exc_info=exc)
            yield _format_sse(
                "error",
                {
                    "detail": "Internal server error",
                    "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
                    "request_id": request_id,
                },
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@router.get("/sessions", response_model=list[SessionResponse])
def get_sessions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        return (
            db.query(ChatSession)
            .filter(ChatSession.user_id == current_user.id)
            .order_by(ChatSession.updated_at.desc())
            .all()
        )
    except SQLAlchemyError as exc:
        logger.error("Sessions retrieval error: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve sessions",
        )


@router.get("/history/{session_id}", response_model=list[MessageResponse])
def get_chat_history(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    session = (
        db.query(ChatSession)
        .filter(
            ChatSession.id == session_id,
            ChatSession.user_id == current_user.id,
        )
        .first()
    )
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )

    try:
        return (
            db.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.asc())
            .all()
        )
    except SQLAlchemyError as exc:
        logger.error("History retrieval error: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve history",
        )


@router.delete("/session/{session_id}", response_model=DeleteResponse)
def delete_session(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    session = (
        db.query(ChatSession)
        .filter(
            ChatSession.id == session_id,
            ChatSession.user_id == current_user.id,
        )
        .first()
    )
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )

    try:
        db.delete(session)
        db.commit()
        logger.info("Session %s deleted by user %s", session_id, current_user.email)
        return DeleteResponse(message="Session deleted")
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Session deletion error: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete session",
        )
