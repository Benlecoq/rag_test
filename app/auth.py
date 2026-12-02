"""API key check and tenant id for one request.

An empty API key keeps the local demo open. A set key is required on chat,
ingest, documents, files, metrics, and cache stats. Health stays open for Docker.
"""

import hmac
import re

from fastapi import HTTPException, Request

from app.config import get_settings


_TENANT = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def api_key_ok(presented: str, expected: str) -> bool:
    if not expected:
        return True
    if not presented:
        return False
    return hmac.compare_digest(presented.encode(), expected.encode())


def presented_api_key(request: Request) -> str:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return ""


def require_api_key(request: Request) -> None:
    settings = get_settings()
    if api_key_ok(presented_api_key(request), settings.api_key):
        return
    raise HTTPException(status_code=401, detail="Missing or invalid API key.")


def tenant_from_request(request: Request, body_tenant: str = "") -> str:
    settings = get_settings()
    raw = request.headers.get("x-tenant-id", "") or body_tenant or settings.default_tenant
    raw = raw.strip() or settings.default_tenant
    if not _TENANT.match(raw):
        raise HTTPException(status_code=400, detail="Invalid tenant id.")
    return raw
