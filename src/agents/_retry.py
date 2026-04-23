from __future__ import annotations

import time
from typing import Any, Optional

from anthropic import Anthropic, RateLimitError


def call_with_retry(client: Anthropic, *, max_attempts: int = 6, **kwargs) -> Any:
    delay = 5.0
    last: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            return client.messages.create(**kwargs)
        except RateLimitError as exc:
            last = exc
            wait = min(delay * (2 ** attempt), 90.0)
            print(f"[rate limit] waiting {wait:.0f}s (attempt {attempt + 1}/{max_attempts})")
            time.sleep(wait)
    raise last  # type: ignore[misc]
