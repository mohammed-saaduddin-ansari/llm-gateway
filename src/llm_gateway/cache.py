"""In-memory response cache for deterministic requests.

What counts as cacheable is decided by the gateway (see ``Gateway._cacheable``);
this module only stores entries with a TTL and an LRU bound. Keys are SHA-256
digests of a canonical JSON document, so prompts are never held as dict keys
and two equivalent requests (same fields, different key order) share an entry.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from llm_gateway.providers.base import ProviderResponse


@dataclass(frozen=True)
class CachedResponse:
    response: ProviderResponse
    provider: str
    stored_at: float


def cache_key(document: dict[str, Any]) -> str:
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(
        self, *, ttl_s: float, max_entries: int, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._clock = clock
        self._entries: OrderedDict[str, CachedResponse] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> CachedResponse | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if self._clock() - entry.stored_at > self.ttl_s:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return entry

    def put(self, key: str, response: ProviderResponse, provider: str) -> None:
        self._entries[key] = CachedResponse(response, provider, self._clock())
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
