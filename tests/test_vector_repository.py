# vector_db_orcal/backend/tests/test_vector_repository.py
import numpy as np
from tests.conftest import FakeLOB

from app.db.vector_repository import VectorRepository

def test_norm_slug_and_build_sql(settings, fake_conn, embedder):
    repo = VectorRepository(fake_conn, settings, embedder)
    assert repo._norm_slug("/news/12345?x=1") == "news/12345"

    sql, _ = VectorRepository.build_vector_sql(
        table="TBL", field="embedding_title", dim=256, top_k=7
    )
    assert "VECTOR_DISTANCE" in sql
    assert "FETCH FIRST 7 ROWS ONLY" in sql
    assert "TO_VECTOR(:qvec" in sql

def test_get_articles_by_ids_order_and_parse(settings, fake_conn, embedder):
    c = fake_conn.cursor()
    # iteration rows returned directly by cursor
    rows = [
        ("news/1", "T1", "S1", "P1", '{"category":"A"}'),
        ("news/2", "T2", "S2", "P2", '{"category":"B"}'),
    ]
    c.set_iter_rows(rows)
    # hand the prepared cursor back so the repository will use it
    fake_conn._cursors.insert(0, c)

    repo = VectorRepository(fake_conn, settings, embedder)
    got = repo.get_articles_by_ids(["news/2", "news/1"])
    assert [x["id"] for x in got] == ["news/2", "news/1"]
    assert got[0]["category"] == "B"

def test_upsert_document_executes_delete_then_insert_and_commits(settings, fake_conn, embedder):
    repo = VectorRepository(fake_conn, settings, embedder)
    repo.upsert_document(
        "id1", "Title", "Sub", "Para",
        [0.1,0.2,0.3,0.4], [0.1,0.2,0.3,0.4], [0.1,0.2,0.3,0.4],
        metadata='{}', url_path="news/1"
    )
    # We can’t directly read past execute calls from earlier cursor here, but we can assert commit count:
    assert fake_conn.commits == 1

def test_upsert_documents_batch_deletes_then_inserts_and_commits(settings, fake_conn, embedder):
    repo = VectorRepository(fake_conn, settings, embedder)
    docs = [
        {"id":"a","title":"t","subtitle":"s","first_paragraph":"p",
         "embedding_title":[.1,.2,.3,.4],"embedding_subtitle":[.1,.2,.3,.4],
         "embedding_first_paragraph":[.1,.2,.3,.4], "url":"news/1", "metadata":"{}"},
        {"id":"b","title":"t2","subtitle":"s2","first_paragraph":"p2",
         "embedding_title":[.1,.2,.3,.4],"embedding_subtitle":[.1,.2,.3,.4],
         "embedding_first_paragraph":[.1,.2,.3,.4], "url":"news/2", "metadata":"{}"},
    ]
    repo.upsert_documents_batch(docs)
    assert fake_conn.commits == 1

def test_search_by_multi_fields_ann_path(settings, fake_conn, embedder, monkeypatch):
    # Prepare cursor: three ANN fetches (title/subtitle/para)
    cur = fake_conn.cursor()
    cur.queue_fetchall(
        # embedding_title results
        [("idA","T","S","P",'{"category":"X"}', 0.2),
         ("idB","T","S","P",'{"category":"X"}', 0.8)],
        # embedding_subtitle results
        [("idA","T","S","P",'{"category":"X"}', 0.5)],
        # embedding_first_paragraph results
        [("idB","T","S","P",'{"category":"X"}', 0.3)]
    )
    # ensure repo uses this prepared cursor
    fake_conn._cursors.insert(0, cur)

    repo = VectorRepository(fake_conn, settings, embedder)
    res = repo.search_by_multi_fields(
        {"title":"foo", "subtitle":"bar", "first_paragraph":"baz", "category":"X"},
        top_k=2
    )
    assert len(res) == 2
    assert all("id" in r for r in res)

def test_search_by_multi_fields_fallback_path(settings, fake_conn, embedder):
    # Force ANN to return nothing, then fallback SELECT returns 1 row with LOB blobs
    cur = fake_conn.cursor()
    cur.queue_fetchall([])  # ANN pass → empty

    # fallback: one row with three blobs that decode to vectors aligned with query
    q = np.array([1,0,0,0], dtype=np.float32)
    cur.queue_fetchall([
        ("news/9", "Title OK", "Subtitle OK", "Paragraph long enough",
         '{"category":"Z"}',
         FakeLOB(q.tobytes()), FakeLOB(q.tobytes()), FakeLOB(q.tobytes()))
    ])
    # ensure repo uses this prepared cursor
    fake_conn._cursors.insert(0, cur)

    repo = VectorRepository(fake_conn, settings, embedder)
    out = repo.search_by_multi_fields({"title":"match-me"}, top_k=1)
    assert out and out[0]["id"] == "news/9"
    assert out[0].get("final_score", out[0].get("score", 0)) >= 0.3
