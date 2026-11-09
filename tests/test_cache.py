from llm_gateway.cache import ResponseCache, cache_key
from llm_gateway.providers import ProviderResponse, Usage


class Clock:
    t = 0.0

    def __call__(self) -> float:
        return self.t


def resp(text: str) -> ProviderResponse:
    return ProviderResponse(text=text, finish_reason="stop", usage=Usage(1, 1), model="m")


def test_key_is_order_independent() -> None:
    assert cache_key({"a": 1, "b": [1, 2]}) == cache_key({"b": [1, 2], "a": 1})
    assert cache_key({"a": 1}) != cache_key({"a": 2})


def test_ttl_expiry() -> None:
    clock = Clock()
    c = ResponseCache(ttl_s=10, max_entries=5, clock=clock)
    c.put("k", resp("x"), "p")
    clock.t = 10
    assert c.get("k") is not None
    clock.t = 10.1
    assert c.get("k") is None
    assert len(c) == 0


def test_lru_eviction_keeps_recently_used() -> None:
    c = ResponseCache(ttl_s=100, max_entries=2, clock=Clock())
    c.put("a", resp("a"), "p")
    c.put("b", resp("b"), "p")
    assert c.get("a") is not None
    c.put("c", resp("c"), "p")
    assert c.get("b") is None
    assert c.get("a") is not None
    assert c.get("c") is not None
