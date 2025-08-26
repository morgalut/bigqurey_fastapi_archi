# backend/app/router/recommendation_router.py

from __future__ import annotations

import os
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Iterable, Optional

import anyio
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from app.config.settings import VectorSettings
from app.db.oracle_vector import OracleVectorClient
from app.service.bigquery_client import fetch_user_history
from app.router.relevance import (
    ArticleItem,
    RelevanceRequest,
    ArticleResponse,
    get_best_articles,
)

logger = logging.getLogger(__name__)
router = APIRouter()

# ---------- Tunables (env) ----------
MAX_HISTORY_SLUGS = int(os.getenv("RECO_MAX_HISTORY_SLUGS", "200"))     # cap history per request
MAX_TEXT_LEN = int(os.getenv("RECO_MAX_TEXT_LEN", "2000"))              # trim very long fields
PARALLEL_LIMIT = int(os.getenv("RECO_PARALLEL_LIMIT", "8"))             # throttle heavy section
_SEM = asyncio.Semaphore(max(1, PARALLEL_LIMIT))


class RecommendArticlesRequest(BaseModel):
    """
    Frontend sends:
      - user_id: GA client id from cookie util (e.g., "12345.1699999999")
      - current_article: the article the user is viewing
    """
    user_id: str
    current_article: ArticleItem


def _norm_slug(s: Optional[str]) -> str:
    if not s:
        return ""
    return s.strip().lstrip("/")  # ensure 'category/.../article/123' or 'news/123'


def _trim(s: Optional[str], lim: int = MAX_TEXT_LEN) -> str:
    if not s:
        return ""
    return s if len(s) <= lim else (s[: lim - 1] + "…")


def _to_article_item(rec: Dict[str, Any]) -> ArticleItem:
    # Trim long fields to reduce memory and payload size
    return ArticleItem(
        id=str(rec.get("id", "")),
        title=_trim(rec.get("title")),
        subtitle=_trim(rec.get("subtitle")),
        first_paragraph=_trim(rec.get("first_paragraph")),
        category=(rec.get("category") or (rec.get("metadata") or {}).get("category")),
    )


def _normalize_and_limit_slugs(
    slugs: Optional[Iterable[str]],
    current_id: str,
    limit: int = MAX_HISTORY_SLUGS,
) -> List[str]:
    """
    Normalize, dedupe, exclude current, and cap to a small bounded list to keep memory tight.
    """
    cleaned: List[str] = []
    if not slugs:
        return cleaned

    seen = {current_id}
    for s in slugs:
        ns = _norm_slug(s)
        if not ns or ns in seen:
            continue
        seen.add(ns)
        cleaned.append(ns)
        if len(cleaned) >= limit:
            break
    return cleaned


@asynccontextmanager
async def _throttled():
    """Bound the number of concurrent heavy requests to protect memory/CPU."""
    await _SEM.acquire()
    try:
        yield
    finally:
        _SEM.release()


@router.post(
    "/recommend-articles",
    response_model=List[ArticleResponse],
    status_code=status.HTTP_200_OK,
    summary="Recommend 3–5 close articles for a GA user",
    description=(
        "1) Reads last-week slugs (e.g., 'magazine/history/article/186947' or 'news/826175') for the GA user from BigQuery.\n"
        "2) Loads those articles from Oracle 23AI.\n"
        "3) Builds a relevance request from current + full last-week history (bounded).\n"
        "4) Returns 3–5 recommended articles most relevant right now."
    ),
)
async def recommend_articles(request: RecommendArticlesRequest, top_k: int = 5) -> List[ArticleResponse]:
    user_id = (request.user_id or "").strip()
    if not user_id:
        raise HTTPException(status_code=400, detail="Missing user_id (GA client ID).")

    cur = request.current_article
    cur.id = _norm_slug(cur.id)

    logger.info("📥 Recommend request for GA user_id=%s, current=%s", user_id, cur.id)

    # Keep the heavy I/O section bounded to avoid RAM spikes when 4+ calls arrive concurrently
    async with _throttled():
        # --- Step 1: BigQuery — ALL slugs from last week (bounded & deduped early) ---
        logger.debug("[STEP 1] Fetching last-week slugs from BigQuery (user=%s)…", user_id)
        try:
            # Run potentially blocking BigQuery logic in a worker thread
            slugs: List[str] = await anyio.to_thread.run_sync(
                fetch_user_history, user_id, 7, None
            )
        except Exception as e:
            logger.exception("❌ BigQuery history fetch failed")
            raise HTTPException(status_code=500, detail=f"BigQuery history fetch failed: {e}")

        cleaned = _normalize_and_limit_slugs(slugs, current_id=cur.id, limit=MAX_HISTORY_SLUGS)
        logger.debug("[STEP 1] History count after clean/cap: %d", len(cleaned))

        # We won't need the raw slugs anymore
        slugs = None  # type: ignore

        # --- Step 2: Oracle — fetch metadata for those slugs (and current if needed) ---
        logger.debug("[STEP 2] Fetching Oracle metadata for %d slugs…", len(cleaned) + 1)
        settings = VectorSettings()
        client: Optional[OracleVectorClient] = None
        try:
            client = OracleVectorClient(settings)

            need_ids = [cur.id] + cleaned
            # Run potentially blocking DB call in a worker thread
            records: List[Dict[str, Any]] = await anyio.to_thread.run_sync(
                client.get_articles_by_ids, need_ids
            )

            by_id = {str(r.get("id")): r for r in (records or [])}
            # Try to use DB-resolved current; fall back to request object
            cur_dict = by_id.get(cur.id)
            if cur_dict is None:
                # Pydantic v2 model_dump / v1 dict
                base = cur.model_dump() if hasattr(cur, "model_dump") else cur.dict()
                cur_dict = {
                    "id": base.get("id", ""),
                    "title": base.get("title", ""),
                    "subtitle": base.get("subtitle", ""),
                    "first_paragraph": base.get("first_paragraph", ""),
                    "category": base.get("category"),
                }

            cur_full = _to_article_item(cur_dict)

            # Build bounded history items
            history_items: List[ArticleItem] = []
            for s in cleaned:
                rec = by_id.get(s)
                if rec:
                    history_items.append(_to_article_item(rec))
                else:
                    # carry the slug even if metadata missing; relevance layer can still handle it
                    history_items.append(
                        ArticleItem(
                            id=s, title="", subtitle="", first_paragraph="", category=None
                        )
                    )

        except Exception as e:
            logger.exception("❌ Oracle metadata fetch failed")
            raise HTTPException(status_code=500, detail=f"Oracle metadata error: {e}")
        finally:
            # Ensure DB connection/resources are released promptly
            try:
                if client is not None and hasattr(client, "close"):
                    client.close()  # type: ignore[attr-defined]
            except Exception:
                logger.debug("OracleVectorClient.close() raised; ignoring.", exc_info=True)
            # Release big locals ASAP before awaiting the next step
            records = None  # type: ignore
            by_id = None     # type: ignore

        logger.debug(
            "[STEP 2] Oracle resolved current=%s ; history_count=%d",
            cur_full.id,
            len(history_items),
        )

        # --- Step 3: Build relevance request payload (bounded) ---
        rel_req = RelevanceRequest(current_article=cur_full, history=history_items)
        # Avoid producing a massive dict in logs; do not log the payload itself
        rel_payload = rel_req.dict()  # small, trimmed fields already enforced

        # Drop references to reduce memory pressure before next await
        cur_full = None  # type: ignore
        history_items = None  # type: ignore

        # --- Step 4: Call relevance scorer (top-K bounded 3..5) ---
        k = min(max(int(top_k or 5), 3), 5)
        logger.debug("[STEP 4] Calling /relevance/score_many with top_k=%d …", k)
        try:
            best_list_data = await get_best_articles(rel_payload, top_k=k)
            logger.info("🏆 Recommended %d articles.", len(best_list_data))
            return best_list_data
        except Exception as e:
            logger.exception("❌ Relevance scoring failed")
            raise HTTPException(status_code=500, detail=f"Relevance scoring error: {e}")
        finally:
            # Final cleanups: release payload early; let GC reclaim
            rel_payload = None  # type: ignore
