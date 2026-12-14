"""Who is calling? Identity-Aware Proxy (production) or a bearer token (local / simple setups)."""
import asyncio
import secrets
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from app.config import get_settings

IAP_CERTS_URL = "https://www.gstatic.com/iap/verify/public_key"


def _verify_iap(assertion: str, audience: str) -> str:
    from google.auth.transport import requests as google_requests
    from google.oauth2 import id_token

    claims = id_token.verify_token(
        assertion, google_requests.Request(), audience=audience, certs_url=IAP_CERTS_URL
    )
    return claims.get("email", "")


async def require_user(request: Request) -> str:
    settings = get_settings()
    if settings.trust_iap:
        assertion = request.headers.get("x-goog-iap-jwt-assertion", "")
        if not assertion or not settings.iap_audience:
            raise HTTPException(401, "Missing IAP assertion.")
        try:
            user = (await asyncio.to_thread(_verify_iap, assertion, settings.iap_audience)).lower()
        except Exception:
            raise HTTPException(401, "Invalid IAP assertion.") from None
    elif settings.app_api_token:
        supplied = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not secrets.compare_digest(supplied.encode(), settings.app_api_token.encode()):
            raise HTTPException(401, "Unauthorized.")
        user = "token-user"
    elif settings.allow_unauthenticated_local:
        user = "local-dev"
    else:
        raise HTTPException(503, "Auth not configured: set TRUST_IAP or APP_API_TOKEN.")

    if settings.allowed_users and user not in settings.allowed_users:
        raise HTTPException(403, "User is not allowed to use this agent.")
    return user


async def require_user_rate_limited(request: Request) -> str:
    """For endpoints that start agent turns: each one can cost many LLM calls."""
    user = await require_user(request)
    _rate_limit(user, get_settings().rate_limit_per_minute)
    return user


_calls: dict[str, deque] = defaultdict(deque)


def _rate_limit(user: str, per_minute: int) -> None:
    """Simple per-instance sliding window."""
    now = time.monotonic()
    window = _calls[user]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= per_minute:
        raise HTTPException(429, "Rate limit exceeded; try again in a minute.")
    window.append(now)
