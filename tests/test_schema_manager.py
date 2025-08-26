# backend/tests/test_schema_manager.py
import types
import oracledb
from app.db.schema_manager import TableManager
from tests.conftest import FakeCursor, FakeConnection  # re-use fakes

def _cols_ok():
    # name, type, length, precision, scale
    return [
        ("ID","VARCHAR2",100,None,None),
        ("TITLE","CLOB",None,None,None),
        ("SUBTITLE","CLOB",None,None,None),
        ("FIRST_PARAGRAPH","CLOB",None,None,None),
        ("EMBEDDING_TITLE","BLOB",None,None,None),
        ("EMBEDDING_SUBTITLE","BLOB",None,None,None),
        ("EMBEDDING_FIRST_PARAGRAPH","BLOB",None,None,None),
        ("URL_PATH","VARCHAR2",1024,None,None),
        ("ARTICLE_ID","VARCHAR2",64,None,None),
        ("METADATA","CLOB",None,None,None),
        ("CREATED_AT","TIMESTAMP(6)",None,6,0),
    ]

def test_ensure_table_schema_ok():
    # cursor #1: table exists; then columns listing
    c = FakeCursor()
    c.queue_fetchone(("DOCUMENTS_VECTORS",))  # table exists
    c.queue_fetchall(_cols_ok())
    conn = FakeConnection([c])
    tm = TableManager(conn, "DOCUMENTS_VECTORS")
    tm.ensure_table_schema()  # should not raise

def test_ensure_table_schema_missing_col_raises():
    c = FakeCursor()
    c.queue_fetchone(("DOCUMENTS_VECTORS",))
    cols = _cols_ok()
    cols = [x for x in cols if x[0] != "URL_PATH"]  # remove a required column
    c.queue_fetchall(cols)
    conn = FakeConnection([c])
    tm = TableManager(conn, "DOCUMENTS_VECTORS")
    raised = False
    try:
        tm.ensure_table_schema()
    except Exception:
        raised = True
    assert raised, "expected schema mismatch to raise"

def test_create_table_minimal_creates_index_even_if_already_exists():
    c1 = FakeCursor()  # for the PL/SQL create block
    c2 = FakeCursor()  # for the CREATE INDEX (will raise)
    c2.raise_on_next_execute = oracledb.DatabaseError("already exists")  # swallowed
    conn = FakeConnection([c1, c2])
    tm = TableManager(conn, "DOCUMENTS_VECTORS")
    tm.create_table_minimal()
    assert conn.commits == 1

def test_wait_for_table_ready_loops_until_exists(monkeypatch):
    c = FakeCursor()
    # user/pdb
    c.queue_fetchone(("APP_USER","FREEPDB1"))
    # first pass: does not exist
    c.queue_fetchone((0,))
    # second pass user/pdb again
    c.queue_fetchone(("APP_USER","FREEPDB1"))
    # now exists
    c.queue_fetchone((1,))
    conn = FakeConnection([c])

    # make sleep/time fast
    monkeypatch.setattr("time.sleep", lambda *_: None, raising=False)
    tm = TableManager(conn, "DOCUMENTS_VECTORS")
    tm.wait_for_table_ready(max_seconds=1)  # should return quickly once exists
