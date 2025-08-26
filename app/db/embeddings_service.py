# backend/app/db/embeddings_service.py
import logging
from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def _get_st_model(model_name: str) -> SentenceTransformer:
    """
    Singleton SentenceTransformer loader. Cached across the process.
    Device selection is delegated to the library; it will prefer CUDA if available.
    """
    m = SentenceTransformer(model_name)
    # The library logs device choice; keep a friendly confirmation here too:
    try:
        dev = getattr(m, "_target_device", None)
        logger.info("✅ SentenceTransformer loaded once: %s (device=%s)", model_name, dev)
    except Exception:
        logger.info("✅ SentenceTransformer loaded once: %s", model_name)
    return m

class HFEmbeddings:
    def __init__(self, model_name: str, expected_dim: int):
        self.model = _get_st_model(model_name)
        self.expected_dim = expected_dim
        logger.info("✅ Initialized HF embeddings wrapper: %s with dim=%d", model_name, expected_dim)

    def embed_text(self, text: str) -> List[float]:
        try:
            vec = self.model.encode(text or "")
            arr = np.array(vec, dtype=np.float32)
            if arr.ndim != 1 or arr.shape[0] != self.expected_dim:
                got = arr.shape[0] if arr.ndim == 1 else tuple(arr.shape)
                logger.error("❌ Embedding dim mismatch: got %s, expected %d for text='%s...'",
                             got, self.expected_dim, (text or "")[:40])
                raise ValueError(f"Embedding dimension {got} does not match expected {self.expected_dim}")
            return arr.tolist()
        except Exception:
            logger.exception("❌ Exception during embedding for text: %s...", (text or "")[:40])
            raise
