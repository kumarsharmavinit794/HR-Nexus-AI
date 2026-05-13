from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..models import User
from ..schemas import LoginRequest, Token, UserCreate, UserResponse
from ..utils.auth_utils import (
    create_access_token,
    get_current_user,
    hash_password,
    log_auth_failure,
    password_needs_rehash,
    verify_password,
)
from ..utils.logger import logger


router = APIRouter(prefix="/auth", tags=["auth"])
PUBLIC_SELF_REGISTRATION_ROLES = {"employee", "hr", "admin"}


def _http_error(status_code: int, detail: str, *, code: str, **extra) -> HTTPException:
    payload = {"message": detail, "code": code}
    if extra:
        payload.update(extra)
    return HTTPException(status_code=status_code, detail=payload)


def _has_duplicate_identity(db: Session, *, email: str, username: str) -> str | None:
    normalized_email = email.strip().lower()
    normalized_username = username.strip().lower()

    email_exists = (
        db.query(User.id)
        .filter(func.lower(User.email) == normalized_email)
        .first()
    )
    if email_exists:
        return "email"

    username_exists = (
        db.query(User.id)
        .filter(func.lower(User.username) == normalized_username)
        .first()
    )
    if username_exists:
        return "username"

    return None


def _is_unique_violation_error(exc: IntegrityError) -> bool:
    original_error = getattr(exc, "orig", None)
    pg_code = getattr(original_error, "pgcode", None)
    if pg_code == "23505":
        return True

    error_message = str(original_error or exc).lower()
    return "unique constraint" in error_message or "duplicate key" in error_message


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def register(
    user_data: UserCreate,
    request: Request,
    db: Session = Depends(get_db),
):
    duplicate_field = _has_duplicate_identity(
        db,
        email=str(user_data.email),
        username=user_data.username,
    )
    if duplicate_field:
        log_auth_failure(
            request,
            reason=f"duplicate_{duplicate_field}",
            status_code=status.HTTP_409_CONFLICT,
            email=str(user_data.email),
            username=user_data.username,
        )
        raise _http_error(
            status_code=status.HTTP_409_CONFLICT,
            detail="User already exists",
            code="user_already_exists",
            field=duplicate_field,
        )

    requested_role = user_data.role
    if requested_role not in PUBLIC_SELF_REGISTRATION_ROLES:
        log_auth_failure(
            request,
            reason="unsupported_registration_role",
            status_code=status.HTTP_400_BAD_REQUEST,
            email=str(user_data.email),
            username=user_data.username,
        )
        raise _http_error(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Registration request is invalid",
            code="bad_request",
            reason="Unsupported role",
        )
    final_role = requested_role

    new_user = User(
        username=user_data.username,
        email=str(user_data.email),
        hashed_password=hash_password(user_data.password),
        department=user_data.department,
        role=final_role,
    )

    try:
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
        logger.info("New user registered: %s", new_user.email)
        return new_user
    except IntegrityError as exc:
        db.rollback()
        if _is_unique_violation_error(exc):
            log_auth_failure(
                request,
                reason="database_unique_violation",
                status_code=status.HTTP_409_CONFLICT,
                email=str(user_data.email),
                username=user_data.username,
            )
            raise _http_error(
                status_code=status.HTTP_409_CONFLICT,
                detail="User already exists",
                code="user_already_exists",
            )
        logger.error("Registration integrity error: %s", str(exc))
        raise _http_error(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Registration request is invalid",
            code="bad_request",
        )
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Registration database error: %s", str(exc))
        raise _http_error(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Registration failed",
            code="internal_server_error",
        )


@router.post("/login", response_model=Token)
def login(
    login_data: LoginRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    try:
        user = (
            db.query(User)
            .filter(func.lower(User.email) == str(login_data.email).lower())
            .first()
        )
    except SQLAlchemyError as exc:
        logger.error("Login database error: %s", str(exc))
        raise _http_error(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Login failed",
            code="internal_server_error",
        )

    if not user or not verify_password(login_data.password, user.hashed_password):
        log_auth_failure(
            request,
            reason="invalid_credentials",
            status_code=status.HTTP_401_UNAUTHORIZED,
            email=str(login_data.email),
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"message": "Invalid email or password", "code": "invalid_credentials"},
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        log_auth_failure(
            request,
            reason="inactive_account",
            status_code=status.HTTP_403_FORBIDDEN,
            email=user.email,
            user_id=str(user.id),
        )
        raise _http_error(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Permission denied",
            code="inactive_account",
            reason="Account is inactive",
        )

    if password_needs_rehash(user.hashed_password):
        try:
            user.hashed_password = hash_password(login_data.password)
            db.commit()
        except SQLAlchemyError as exc:
            db.rollback()
            logger.warning("Failed to upgrade password hash for user %s: %s", user.email, str(exc))

    access_token = create_access_token(
        subject=str(user.id),
        extra_claims={"role": user.role},
    )

    logger.info("User logged in: %s", user.email)
    return Token(
        access_token=access_token,
        user_id=user.id,
        username=user.username,
        role=user.role,
        department=user.department,
        expires_in=60 * settings.access_token_expire_minutes,
    )


@router.get("/me", response_model=UserResponse)
def get_me(current_user: User = Depends(get_current_user)):
    return current_user
