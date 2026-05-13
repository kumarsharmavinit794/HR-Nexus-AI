from datetime import datetime, timedelta, timezone
from typing import Callable
from uuid import UUID

import bcrypt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import ExpiredSignatureError, JWTError, jwt
from passlib.hash import pbkdf2_sha256
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..models import User
from .logger import logger


security = HTTPBearer(auto_error=False)
PRIVILEGED_ROLES = {"admin", "hr"}


def _auth_exception(
    detail: str,
    *,
    code: str,
    status_code: int = status.HTTP_401_UNAUTHORIZED,
) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"message": detail, "code": code},
        headers={"WWW-Authenticate": "Bearer"},
    )


def log_auth_failure(
    request: Request | None,
    *,
    reason: str,
    status_code: int,
    email: str | None = None,
    username: str | None = None,
    user_id: str | None = None,
) -> None:
    request_id = getattr(getattr(request, "state", None), "request_id", None)
    client_host = request.client.host if request and request.client else "unknown"
    method = request.method if request else "UNKNOWN"
    path = request.url.path if request else "unknown"

    context_parts = []
    if email:
        context_parts.append(f"email={email}")
    if username:
        context_parts.append(f"username={username}")
    if user_id:
        context_parts.append(f"user_id={user_id}")
    if request_id:
        context_parts.append(f"request_id={request_id}")

    suffix = f" ({', '.join(context_parts)})" if context_parts else ""
    logger.warning(
        "Auth failure status=%s reason=%s method=%s path=%s client=%s%s",
        status_code,
        reason,
        method,
        path,
        client_host,
        suffix,
    )


def hash_password(password: str) -> str:
    return pbkdf2_sha256.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        if hashed_password.startswith("$pbkdf2-sha256$"):
            return pbkdf2_sha256.verify(plain_password, hashed_password)
        if hashed_password.startswith("$2"):
            return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))
        return False
    except (TypeError, ValueError):
        return False


def password_needs_rehash(hashed_password: str) -> bool:
    if hashed_password.startswith("$pbkdf2-sha256$"):
        return pbkdf2_sha256.needs_update(hashed_password)
    return True


def create_access_token(subject: str, extra_claims: dict | None = None) -> str:
    now = datetime.now(timezone.utc)
    expire = now + timedelta(minutes=settings.access_token_expire_minutes)

    payload = {
        "sub": subject,
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
        "type": "access",
    }
    if extra_claims:
        payload.update(extra_claims)

    return jwt.encode(payload, settings.secret_key, algorithm=settings.algorithm)


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None:
        log_auth_failure(
            request,
            reason="missing_authorization_header",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
        raise _auth_exception(
            "Missing Authorization header",
            code="missing_authorization_header",
        )
    if credentials.scheme.lower() != "bearer" or not credentials.credentials:
        log_auth_failure(
            request,
            reason="invalid_bearer_token",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
        raise _auth_exception("Invalid token", code="invalid_token")

    try:
        payload = jwt.decode(
            credentials.credentials,
            settings.secret_key,
            algorithms=[settings.algorithm],
        )
        user_id = payload.get("sub")
        token_type = payload.get("type")
        if not user_id or token_type != "access":
            log_auth_failure(
                request,
                reason="invalid_token_payload",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )
            raise _auth_exception("Invalid token", code="invalid_token")
        parsed_user_id = UUID(str(user_id))
    except ExpiredSignatureError:
        log_auth_failure(
            request,
            reason="token_expired",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
        raise _auth_exception("Token expired", code="token_expired")
    except (JWTError, ValueError):
        log_auth_failure(
            request,
            reason="invalid_token",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
        raise _auth_exception("Invalid token", code="invalid_token")

    user = db.query(User).filter(User.id == parsed_user_id).first()
    if user is None:
        log_auth_failure(
            request,
            reason="token_user_missing",
            status_code=status.HTTP_401_UNAUTHORIZED,
            user_id=str(parsed_user_id),
        )
        raise _auth_exception("Invalid token", code="invalid_token")

    if not user.is_active:
        log_auth_failure(
            request,
            reason="inactive_user",
            status_code=status.HTTP_403_FORBIDDEN,
            user_id=str(user.id),
            email=user.email,
        )
        raise _auth_exception(
            "Permission denied",
            code="inactive_user",
            status_code=status.HTTP_403_FORBIDDEN,
        )

    return user


def require_roles(*allowed_roles: str) -> Callable[..., User]:
    normalized_roles = {role.strip().lower() for role in allowed_roles if role and role.strip()}

    def dependency(
        request: Request,
        current_user: User = Depends(get_current_user),
    ) -> User:
        if current_user.role.lower() not in normalized_roles:
            log_auth_failure(
                request,
                reason="permission_denied",
                status_code=status.HTTP_403_FORBIDDEN,
                user_id=str(current_user.id),
                email=current_user.email,
            )
            raise _auth_exception(
                "Permission denied",
                code="permission_denied",
                status_code=status.HTTP_403_FORBIDDEN,
            )
        return current_user

    return dependency


require_staff = require_roles(*sorted(PRIVILEGED_ROLES))
require_admin = require_roles("admin")
