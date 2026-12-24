from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.mark.asyncio
async def test_embed_query_reads_settings_dynamically(monkeypatch):
    import src.core.config as cfg
    import src.retrieval.embedder as emb

    captured = []

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [{"embedding": [0.1, 0.2]}]}

    class FakeClient:
        def __init__(self, timeout=60):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            captured.append((url, headers, json))
            return FakeResp()

    monkeypatch.setattr(emb.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(
        cfg,
        "get_settings",
        lambda: SimpleNamespace(
            embedding_base_url="https://dynamic.example/v1/",
            embedding_api_key="k-dynamic",
            embedding_model="custom-embed",
        ),
    )

    vec = await emb.embed_query("hello")
    assert vec == [0.1, 0.2]
    assert captured == [
        (
            "https://dynamic.example/v1/embeddings",
            {"Authorization": "Bearer k-dynamic"},
            {"model": "custom-embed", "input": ["hello"], "encoding_format": "float"},
        )
    ]


@pytest.mark.asyncio
async def test_long_term_search_handles_aware_timestamps_and_nonpositive_top_k():
    from src.memory.long_term import LongTermMemoryStore

    client = MagicMock()
    client.collection_exists.return_value = True
    valid_pt = MagicMock(
        id="mem-1",
        score=0.9,
        payload={
            "content": "remember this",
            "created_at": "2026-12-20T00:00:00+00:00",
            "valid_until": "2099-12-31T23:59:59+00:00",
            "memory_type": "semantic",
        },
    )
    expired_pt = MagicMock(
        id="mem-2",
        score=0.95,
        payload={
            "content": "stale fact",
            "created_at": "2020-01-01T00:00:00+00:00",
            "valid_until": "2020-01-02T00:00:00+00:00",
            "memory_type": "episodic",
        },
    )
    client.query_points.return_value = MagicMock(points=[valid_pt, expired_pt])

    async def fake_emb(_text: str) -> list[float]:
        return [0.0] * 1024

    store = LongTermMemoryStore(client=client, embedder=fake_emb)
    results = await store.search_with_scores("u1", "query", top_k=3)
    assert [item["id"] for item in results] == ["mem-1"]

    assert await store.search_with_scores("u1", "query", top_k=0) == []
