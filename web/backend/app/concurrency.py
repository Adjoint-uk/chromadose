"""Process-wide concurrency limit for the CPU-heavy endpoints.

Solve, gamma, calibrate and report are CPU-bound, so a few concurrent requests
can exhaust a public server. CHROMADOSE_MAX_CONCURRENT (default 2) sets how
many run at once; a request that cannot get a slot within
CHROMADOSE_QUEUE_TIMEOUT_S (default 10) gets 503 with Retry-After. The work
runs in a worker thread so the event loop stays free (and /api/health is never
limited, because only the guarded endpoints use this).
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException, Request
from starlette.concurrency import run_in_threadpool

DEFAULT_MAX_CONCURRENT = 2
DEFAULT_QUEUE_TIMEOUT_S = 10.0


def _env_number(name: str, default: float, minimum: float) -> float:
    raw = os.environ.get(name, "")
    try:
        value = float(raw) if raw.strip() else default
    except ValueError:
        value = default
    return max(value, minimum)


class ConcurrencyLimiter:
    def __init__(self, max_concurrent: int | None = None, queue_timeout_s: float | None = None):
        self.max_concurrent = (
            max_concurrent
            if max_concurrent is not None
            else int(_env_number("CHROMADOSE_MAX_CONCURRENT", DEFAULT_MAX_CONCURRENT, 1))
        )
        self.queue_timeout_s = (
            queue_timeout_s
            if queue_timeout_s is not None
            else _env_number("CHROMADOSE_QUEUE_TIMEOUT_S", DEFAULT_QUEUE_TIMEOUT_S, 0)
        )
        # Created lazily: asyncio primitives should be made inside the running loop.
        self._semaphore: asyncio.Semaphore | None = None

    async def run(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_concurrent)
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=self.queue_timeout_s)
        except TimeoutError:
            retry_after = max(1, round(self.queue_timeout_s))
            raise HTTPException(
                status_code=503,
                detail="server busy: too many analyses running, try again shortly",
                headers={"Retry-After": str(retry_after)},
            ) from None
        try:
            return await run_in_threadpool(fn, *args, **kwargs)
        finally:
            self._semaphore.release()


async def run_limited(request: Request, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run a CPU-bound function under the app's concurrency limit, in a thread."""
    limiter: ConcurrencyLimiter = request.app.state.limiter
    return await limiter.run(fn, *args, **kwargs)
