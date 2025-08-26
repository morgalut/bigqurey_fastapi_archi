# backend/app/db/oracle_vector.py
import logging
from typing import Any, Dict, Iterable, List, Optional

from app.config.settings import VectorSettings
from app.db.session import get_db_session
from app.db.embeddings_service import HFEmbeddings
from app.db.schema_manager import TableManager
from app.db.vector_repository import VectorRepository

logger = logging.getLogger(__name__)

class OracleVectorClient:
    """
    Facade over modular components:
      - HFEmbeddings for model encoding (singleton under the hood)
      - TableManager for DDL/validation
      - VectorRepository for CRUD + search
    """

    def __init__(self, settings: VectorSettings):
        self.settings = settings
        try:
            self.connection = get_db_session()
            logger.info("🔌 Connected to Oracle DB: %s", settings.db_dsn)
        except Exception:
            logger.exception("❌ Failed to connect to Oracle DB")
            raise

        # Schema/DDL management
        self._tables = TableManager(self.connection, self.settings.table_name)
        self._tables.wait_for_table_ready(max_seconds=60)
        try:
            self._tables.ensure_table_schema()
        except RuntimeError:
            logger.warning("Table missing or bad schema. Attempting minimal create...")
            self._tables.create_table_minimal()
            self._tables.ensure_table_schema()  # re-validate

        # Embeddings (singleton load)
        try:
            self._embedding_model = HFEmbeddings(settings.embedding_model, settings.vector_dimension)
            logger.info("🔧 Initialized embedding model wrapper: %s", settings.embedding_model)
        except Exception:
            logger.exception("❌ Embedding model initialization failed.")
            raise

        # Repository
        self._repo = VectorRepository(self.connection, self.settings, self._embedding_model)

    # ---------- Delegates (keep original API) ----------

    def get_articles_by_ids(self, ids: Iterable[str]) -> List[Dict[str, Any]]:
        return self._repo.get_articles_by_ids(ids)

    def upsert_document(
        self,
        doc_id: str,
        title: str,
        subtitle: str,
        first_paragraph: str,
        embedding_title: List[float],
        embedding_subtitle: List[float],
        embedding_first_paragraph: List[float],
        metadata: Optional[str] = None,
        url_path: Optional[str] = None,
    ) -> None:
        return self._repo.upsert_document(
            doc_id, title, subtitle, first_paragraph,
            embedding_title, embedding_subtitle, embedding_first_paragraph,
            metadata, url_path
        )

    def upsert_documents_batch(self, docs: List[Dict]) -> None:
        return self._repo.upsert_documents_batch(docs)

    @staticmethod
    def build_vector_sql(
        table: str,
        field: str,
        dim: int,
        metric: str = "COSINE",
        extra_select: str = "",
        where: str = "",
        top_k: int = 10,
        column_is_blob: bool = True,
    ) -> tuple[str, dict]:
        return VectorRepository.build_vector_sql(
            table=table,
            field=field,
            dim=dim,
            metric=metric,
            extra_select=extra_select,
            where=where,
            top_k=top_k,
            column_is_blob=column_is_blob,
        )

    def search_by_multi_fields(self, query, top_k=5):
        return self._repo.search_by_multi_fields(query, top_k=top_k)

    def _ensure_table_exists(self):
        return self._tables.ensure_table_exists()

    def _ensure_table_schema(self):
        return self._tables.ensure_table_schema()
