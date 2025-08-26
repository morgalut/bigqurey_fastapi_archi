# vector_db_orcal/backend/tests/conftest.py
import sys
import types
import numpy as np
import pytest

# ---------- Early stub so annotations like `oracledb.Connection` don't explode ----------
class _FakeDatabaseError(Exception):
    pass

class _EarlyConnection:  # placeholder so type hints can resolve during import
    pass

# create a minimal fake oracledb module up-front
fake_oracledb = types.SimpleNamespace(
    DatabaseError=_FakeDatabaseError,
    Connection=_EarlyConnection,
    # we'll set .connect after we define FakeConnection below
)
sys.modules.setdefault("oracledb", fake_oracledb)

# ----------------------- Test doubles (DB) -------------------------------

class FakeLOB:
    def __init__(self, data: bytes):
        self._data = data
    def read(self):
        return self._data

class FakeCursor:
    def __init__(self):
        self.executed_sqls = []
        self.bind_params = []
        self._fetchone_queue = []
        self._fetchall_queue = []
        self._iter_rows = None
        self.raise_on_next_execute = None
    def queue_fetchone(self, *vals):
        self._fetchone_queue.extend(vals)
    def queue_fetchall(self, *lists_of_rows):
        self._fetchall_queue.extend(lists_of_rows)
    def set_iter_rows(self, rows):
        self._iter_rows = list(rows)
    def execute(self, sql, binds=None):
        if self.raise_on_next_execute is not None:
            ex = self.raise_on_next_execute
            self.raise_on_next_execute = None
            raise ex
        self.executed_sqls.append(" ".join(sql.split()))
        self.bind_params.append(binds)
    def fetchone(self):
        return self._fetchone_queue.pop(0) if self._fetchone_queue else None
    def fetchall(self):
        return self._fetchall_queue.pop(0) if self._fetchall_queue else []
    def __iter__(self):
        return iter(self._iter_rows or [])
    def __enter__(self):
        return self
    def __exit__(self, exc_type, *_):
        return False

class FakeConnection:
    def __init__(self, cursors=None):
        self._cursors = list(cursors or [])
        self.commits = 0
        self.rollbacks = 0
        self.ping_fail = False
        # attrs used by reconnect logic if it ever triggers
        self.db_user = "APP_USER"
        self.oracle_password = "secret"
        self.db_dsn = "localhost:1521/FREEPDB1"
    def cursor(self):
        if self._cursors:
            return self._cursors.pop(0)
        return FakeCursor()
    def commit(self):
        self.commits += 1
    def rollback(self):
        self.rollbacks += 1
    def ping(self):
        if self.ping_fail:
            raise RuntimeError("dead")

# now finish wiring the fake oracledb module
fake_oracledb.Connection = FakeConnection
fake_oracledb.connect = lambda *a, **k: FakeConnection()

# ----------------------- Misc helpers ------------------------------------

class DummySettings:
    def __init__(self, table_name="DOCUMENTS_VECTORS", dim=4):
        self.table_name = table_name
        self.vector_dimension = dim
        self.embedding_model = "dummy-model"
        self.db_user = "APP_USER"
        self.oracle_password = "secret"
        self.db_dsn = "dsn"

class DummyEmbedder:
    def __init__(self, dim=4):
        self.dim = dim
    def embed_text(self, text: str):
        base = (len(text) % 7) + 1  # stable, non-zero
        vec = np.zeros(self.dim, dtype=np.float32)
        vec[0] = float(base)
        return vec.tolist()

def f32_bytes(arr: np.ndarray) -> bytes:
    return np.asarray(arr, dtype=np.float32).tobytes()

@pytest.fixture
def fake_conn():
    return FakeConnection()

@pytest.fixture
def fake_cursor():
    return FakeCursor()

@pytest.fixture
def settings():
    return DummySettings()

@pytest.fixture
def embedder(settings):
    return DummyEmbedder(dim=settings.vector_dimension)
