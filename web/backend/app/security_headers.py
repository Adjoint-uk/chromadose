"""Security response headers.

The UI makes no external requests and has no inline script or style, so a
strict Content-Security-Policy is safe. Every HTTP response carries these
headers: the UI page, static files, API JSON and errors (including those
produced by other middleware).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

_CSP = (
    b"default-src 'self'; img-src 'self' data: blob:; object-src 'none'; "
    b"frame-ancestors 'none'; base-uri 'none'"
)

# FastAPI's built-in /docs and /redoc pages load swagger-ui / redoc from
# cdn.jsdelivr.net (redoc also loads Google Fonts), use inline script and style,
# and show the FastAPI favicon. Only those exact paths get this relaxed policy.
_DOCS_CSP = (
    b"default-src 'self'; "
    b"script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    b"style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
    b"font-src https://fonts.gstatic.com; "
    b"img-src 'self' data: blob: https://fastapi.tiangolo.com; "
    b"worker-src blob:; "
    b"object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
)

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"content-security-policy", _CSP),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-frame-options", b"DENY"),
)


class SecurityHeadersMiddleware:
    """Pure ASGI middleware adding the security headers to every response."""

    def __init__(self, app: Any, docs_paths: Iterable[str] = ()) -> None:
        self.app = app
        self.docs_paths = frozenset(docs_paths)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        relaxed = scope.get("path") in self.docs_paths
        headers_to_add = (
            ((b"content-security-policy", _DOCS_CSP), *SECURITY_HEADERS[1:])
            if relaxed
            else SECURITY_HEADERS
        )

        async def send_with_headers(message: Any) -> None:
            if message["type"] == "http.response.start":
                ours = {name for name, _ in SECURITY_HEADERS}
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() not in ours]
                headers.extend(headers_to_add)
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
