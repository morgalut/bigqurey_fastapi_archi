# vector_db_orcal/backend/app/service/vector_service.py


import logging
from typing import Optional, List

from app.config.settings import VectorSettings
from app.db.oracle_vector import OracleVectorClient, HFEmbeddings

logger = logging.getLogger(__name__)


class VectorService:
    def __init__(self, settings: Optional[VectorSettings] = None):
        self.settings = settings or VectorSettings()
        self._client: Optional[OracleVectorClient] = None
        self._embedder: Optional[HFEmbeddings] = None

    # ---- Lazy singletons ----------------------------------------------------

    @property
    def client(self) -> OracleVectorClient:
        """Initialize Oracle client once (holds DB session and model)."""
        if self._client is None:
            self._client = OracleVectorClient(self.settings)
        return self._client

    @property
    def embedder(self) -> HFEmbeddings:
        """
        Reuse the client's embedding model so we don't instantiate (and load)
        SentenceTransformer more than once.
        """
        if self._embedder is None:
            self._embedder = self.client._embedding_model
        return self._embedder

    # ---- Embedding helpers --------------------------------------------------

    def _safe_embed(self, text: str) -> List[float]:
        """
        Embed text with HF model; return a zero-vector if text is empty.
        Keeps vector length = settings.vector_dimension.
        """
        dim = self.settings.vector_dimension
        if not text:
            # Return a stable zero vector of the correct size
            return [0.0] * dim
        return self.embedder.embed_text(text)

    # ---- Public API ---------------------------------------------------------

    def upsert_document(
        self,
        doc_id: str,
        title: str,
        subtitle: str,
        first_paragraph: str,
        metadata: Optional[str] = None,
        url_path: Optional[str] = None,  # domain-less URL path, e.g. 'news/826175/'
    ) -> None:
        """
        Compute embeddings for title/subtitle/first_paragraph and upsert
        the document into Oracle. URL_PATH is persisted; ARTICLE_ID is
        derived automatically by the DB's virtual column.
        """
        try:
            emb_title = self._safe_embed(title)
            emb_subtitle = self._safe_embed(subtitle)
            emb_para = self._safe_embed(first_paragraph)

            logger.info("VectorService: Upserting doc_id=%s | url_path=%r", doc_id, url_path)
            self.client.upsert_document(
                doc_id=doc_id,
                title=title or "",
                subtitle=subtitle or "",
                first_paragraph=first_paragraph or "",
                embedding_title=emb_title,
                embedding_subtitle=emb_subtitle,
                embedding_first_paragraph=emb_para,
                metadata=metadata,
                url_path=url_path,  # <-- populates URL_PATH in DB; ARTICLE_ID is virtual
            )
        except Exception:
            logger.exception("VectorService: Failed to upsert doc_id=%s", doc_id)
            raise
