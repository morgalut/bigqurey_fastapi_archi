# backend/tests/test_oracle_vector_facade.py
from types import SimpleNamespace
import types

from app.db import oracle_vector as facade_mod

class FakeTables:
    def __init__(self, *args, **kwargs): pass
    def wait_for_table_ready(self, **kwargs): pass
    def ensure_table_schema(self): pass

class FakeEmb:
    def __init__(self, *a, **k): pass

class SpyRepo:
    def __init__(self, conn, settings, emb):
        self.calls = []
    def get_articles_by_ids(self, ids):
        self.calls.append(("get", ids))
        return [{"id": ids[0]}]
    def upsert_document(self, *args, **kwargs):
        self.calls.append(("upsert_one", args, kwargs))
    def upsert_documents_batch(self, docs):
        self.calls.append(("upsert_many", len(docs)))
    def search_by_multi_fields(self, query, top_k=5):
        self.calls.append(("search", top_k))
        return [{"id":"x"}]

def test_facade_delegates(monkeypatch):
    # stub get_db_session
    monkeypatch.setattr(facade_mod, "get_db_session", lambda: object())
    # stub components
    monkeypatch.setattr(facade_mod, "TableManager", FakeTables)
    monkeypatch.setattr(facade_mod, "HFEmbeddings", FakeEmb)
    monkeypatch.setattr(facade_mod, "VectorRepository", SpyRepo)

    settings = SimpleNamespace(
        db_dsn="dsn", table_name="DOCUMENTS_VECTORS",
        embedding_model="dummy", vector_dimension=4
    )
    client = facade_mod.OracleVectorClient(settings)

    out = client.get_articles_by_ids(["news/1"])
    assert out and out[0]["id"] == "news/1"

    client.upsert_document("id","t","s","p",[.1,.2,.3,.4],[.1,.2,.3,.4],[.1,.2,.3,.4])
    client.upsert_documents_batch([{"id":"a"}, {"id":"b"}])
    sr = client.search_by_multi_fields({"title":"t"}, top_k=3)
    assert sr and sr[0]["id"] == "x"
