"""Request body size cap.

The live site takes uploads from anyone, so every request body is capped.
CHROMADOSE_MAX_UPLOAD_MB sets the limit per request (default 100 MB, enough
for several 48-bit film scans at 150 dpi, and the most a Cloudflare free-plan
proxy passes anyway). The check uses the
Content-Length header when there is one and also counts the bytes as they
arrive, so a chunked upload cannot get past it.
"""

from __future__ import annotations

import json
import os
from typing import Any

DEFAULT_MAX_UPLOAD_MB = 100.0


def max_upload_bytes() -> int:
    raw = os.environ.get("CHROMADOSE_MAX_UPLOAD_MB", "")
    try:
        mb = float(raw) if raw.strip() else DEFAULT_MAX_UPLOAD_MB
    except ValueError:
        mb = DEFAULT_MAX_UPLOAD_MB
    return int(mb * 1_000_000)


class UploadLimitMiddleware:
    """Pure ASGI middleware returning 413 for request bodies over the cap."""

    def __init__(self, app: Any, max_bytes: int | None = None) -> None:
        self.app = app
        self.max_bytes = max_bytes if max_bytes is not None else max_upload_bytes()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = self.max_bytes
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    if int(value) > limit:
                        await self._reject(send)
                        return
                except ValueError:
                    pass

        received = 0
        over = False
        rejected = False

        async def counting_receive() -> Any:
            # Past the cap, stop reading and hand the app an empty final chunk.
            # The app may then fail to parse the body (FastAPI turns any parse
            # error into a 400), so its response is replaced in capped_send.
            nonlocal received, over
            if over:
                return {"type": "http.request", "body": b"", "more_body": False}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    over = True
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        async def capped_send(message: Any) -> None:
            nonlocal rejected
            if not over:
                await send(message)
            elif not rejected:
                rejected = True
                await self._reject(send)

        await self.app(scope, counting_receive, capped_send)

    async def _reject(self, send: Any) -> None:
        mb = self.max_bytes / 1_000_000
        body = json.dumps(
            {"detail": f"upload too large: the limit is {mb:g} MB per request"}
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
