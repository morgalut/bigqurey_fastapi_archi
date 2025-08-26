# backend/app/db/schema_manager.py
import logging
import oracledb

logger = logging.getLogger(__name__)

class TableManager:
    """
    Ensures the Oracle table exists with the expected shape.
    Accepts both:
      - minimal BLOB layout, and
      - enhanced BLOB + VECTOR layout (as provisioned by init.sql)
    """

    def __init__(self, connection: oracledb.Connection, table_name: str):
        self.connection = connection
        self.table_name = table_name

    def wait_for_table_ready(self, max_seconds: int = 60):
        import time
        start = time.time()
        with self.connection.cursor() as c:
            while True:
                c.execute("SELECT USER, SYS_CONTEXT('USERENV','CON_NAME') FROM dual")
                user, pdb = c.fetchone()
                c.execute(
                    "SELECT COUNT(*) FROM user_tables WHERE table_name = :1",
                    [self.table_name.upper()]
                )
                exists = c.fetchone()[0] == 1
                if exists:
                    logger.info("✅ Table %s exists in PDB=%s as USER=%s", self.table_name, pdb, user)
                    return
                if time.time() - start > max_seconds:
                    logger.warning("⏳ Table %s not found after %ss; continuing...", self.table_name, max_seconds)
                    return
                time.sleep(2)

    def create_table_minimal(self):
        """
        Best-effort minimal table that matches runtime needs (BLOB embeddings + URL_PATH + ARTICLE_ID).
        Note: your init.sql creates VECTOR cols and indexes—this minimal table keeps you running even without init.sql.
        """
        tbl = self.table_name
        with self.connection.cursor() as c:
            c.execute("""
                DECLARE
                  v_t   VARCHAR2(128) := UPPER(:t);
                  v_cnt INTEGER := 0;
                BEGIN
                  SELECT COUNT(*) INTO v_cnt FROM user_tables WHERE table_name = v_t;
                  IF v_cnt = 0 THEN
                    EXECUTE IMMEDIATE
                    'CREATE TABLE '||v_t||' (
                      id                        VARCHAR2(100) PRIMARY KEY,
                      title                     CLOB,
                      subtitle                  CLOB,
                      first_paragraph           CLOB,
                      embedding_title           BLOB NOT NULL,
                      embedding_subtitle        BLOB NOT NULL,
                      embedding_first_paragraph BLOB NOT NULL,
                      url_path                  VARCHAR2(1024),
                      article_id                VARCHAR2(64)
                        GENERATED ALWAYS AS (
                          CAST(REGEXP_SUBSTR(url_path, ''(\\d{4,})(?!.*\\d)'') AS VARCHAR2(64))
                        ) VIRTUAL,
                      metadata                  CLOB CHECK (metadata IS JSON),
                      created_at                TIMESTAMP DEFAULT SYSTIMESTAMP
                    )';
                  END IF;
                END;
            """, {"t": tbl})
        self.connection.commit()

        with self.connection.cursor() as c:
            try:
                c.execute(f"CREATE INDEX {tbl}_ARTID_IX ON {tbl}(article_id)")
            except oracledb.DatabaseError:
                pass

        logger.info("🧱 Ensured minimal table %s (BLOB-based) with URL_PATH + ARTICLE_ID.", tbl.upper())

    def _cols(self) -> dict:
        cur = self.connection.cursor()
        cur.execute(
            """
            SELECT column_name, data_type
            FROM user_tab_columns
            WHERE table_name = UPPER(:t)
            """,
            {"t": self.table_name}
        )
        return {r[0].upper(): (r[1] or "").upper() for r in cur.fetchall()}

    def has_vector_columns(self) -> bool:
        cols = self._cols()
        return any(k in cols for k in (
            "EMBEDDING_TITLE_V", "EMBEDDING_SUBTITLE_V", "EMBEDDING_FIRST_PARAGRAPH_V"
        ))

    def ensure_table_exists(self):
        cursor = self.connection.cursor()
        cursor.execute("SELECT table_name FROM user_tables WHERE table_name = :1", [self.table_name.upper()])
        exists = cursor.fetchone()
        if not exists:
            logger.error("❌ Table %s does not exist in Oracle DB", self.table_name)
            raise RuntimeError(f"Table {self.table_name} does not exist in Oracle DB")
        logger.info("✅ Table %s exists in Oracle DB", self.table_name)

    def ensure_table_schema(self):
        """
        Validate the table has the columns required by the minimal layout.
        If VECTOR columns are present, we accept and prefer them at query time.
        """
        logger.info("🔍 Checking Oracle AI23 table schema...")
        tbl = self.table_name.upper()

        cur = self.connection.cursor()
        cur.execute(
            "SELECT table_name FROM user_tables WHERE table_name = UPPER(:t)",
            {"t": tbl},
        )
        row = cur.fetchone()
        if not row:
            logger.error("❌ Table %s does not exist in Oracle DB", tbl)
            raise RuntimeError(f"Table {self.table_name} does not exist in Oracle DB")

        cols = self._cols()

        required = {
            "ID": "VARCHAR2",
            "TITLE": "CLOB",
            "SUBTITLE": "CLOB",
            "FIRST_PARAGRAPH": "CLOB",
            "EMBEDDING_TITLE": "BLOB",
            "EMBEDDING_SUBTITLE": "BLOB",
            "EMBEDDING_FIRST_PARAGRAPH": "BLOB",
            "URL_PATH": "VARCHAR2",
            "ARTICLE_ID": "VARCHAR2",
            "METADATA": "CLOB",
            "CREATED_AT": "TIMESTAMP",
        }

        def _ok_type(actual: str, want: str) -> bool:
            if want == "TIMESTAMP":
                return actual.startswith("TIMESTAMP")
            if want == "VARCHAR2":
                return actual == "VARCHAR2"
            return actual == want

        missing = []
        wrong = []
        for k, want in required.items():
            actual = cols.get(k)
            if not actual:
                missing.append(k)
            elif not _ok_type(actual, want):
                wrong.append((k, want, actual))

        if missing or wrong:
            if missing:
                logger.error("❌ Missing columns: %s", ", ".join(missing))
            for (k, want, got) in wrong:
                logger.error("❌ Column %s has wrong type: expected %s, got %s", k, want, got)
            raise RuntimeError("Table schema does not match expected minimal layout")

        if self.has_vector_columns():
            logger.info("✅ Table schema OK (BLOB + VECTOR columns present). Will prefer *_v VECTOR columns.")
        else:
            logger.info("✅ Table schema OK for BLOB-based embeddings (no VECTOR columns detected).")
