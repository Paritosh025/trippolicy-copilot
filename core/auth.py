"""JWT auth with three roles: employees request trips, managers approve, admins manage policy."""

import logging
import secrets
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Literal

import jwt
from fastapi import Depends, HTTPException, Request, status

from core.config import get_settings

logger = logging.getLogger(__name__)

Role = Literal["employee", "manager", "admin"]
ALGORITHM = "HS256"

DEMO_USERS: dict[str, dict] = {
    "employee": {"sub": "emp-anna", "name": "Anna Becker", "role": "employee", "department": "Sales"},
    "manager": {"sub": "mgr-markus", "name": "Markus Weber", "role": "manager", "department": "Sales"},
    "admin": {"sub": "adm-sara", "name": "Sara Okafor", "role": "admin", "department": "Finance"},
}


@dataclass(frozen=True)
class Principal:
    sub: str
    name: str
    role: Role
    department: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


_ephemeral_secret = secrets.token_urlsafe(32)


def _secret() -> str:
    settings = get_settings()
    if settings.jwt_secret:
        return settings.jwt_secret
    if settings.is_dev:
        return _ephemeral_secret
    raise RuntimeError("JWT_SECRET must be set outside development")


def issue_token(user: dict, ttl_minutes: int | None = None) -> str:
    ttl = ttl_minutes or get_settings().jwt_ttl_minutes
    now = int(time.time())
    claims = {**user, "iat": now, "exp": now + ttl * 60, "iss": "trippolicy-copilot"}
    return jwt.encode(claims, _secret(), algorithm=ALGORITHM)


def decode_token(token: str) -> Principal:
    try:
        claims = jwt.decode(token, _secret(), algorithms=[ALGORITHM], issuer="trippolicy-copilot")
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token expired") from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid token") from exc
    if claims.get("role") not in ("employee", "manager", "admin"):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid role claim")
    return Principal(
        sub=claims["sub"], name=claims.get("name", claims["sub"]), role=claims["role"],
        department=claims.get("department", ""),
    )


def current_user(request: Request) -> Principal:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token")
    return decode_token(token)


def require_role(*roles: Role):
    def dependency(user: Principal = Depends(current_user)) -> Principal:
        if user.role not in roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Requires role: {', '.join(roles)}")
        return user

    return dependency


class RateLimiter:
    """Sliding-window limiter per user. In-process; swap for Redis when running >1 replica."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            window = self._hits.setdefault(key, deque())
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= self.per_minute:
                raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Rate limit exceeded, retry in a minute")
            window.append(now)


_limiter: RateLimiter | None = None


def rate_limited(user: Principal = Depends(current_user)) -> Principal:
    global _limiter
    if _limiter is None:
        _limiter = RateLimiter(get_settings().rate_limit_per_minute)
    _limiter.check(user.sub)
    return user
