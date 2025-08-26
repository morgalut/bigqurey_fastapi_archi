import os
import logging
from pathlib import Path
import time
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from typing import Literal, Optional
from app.service.vector_service import VectorService
from app.service.post_extractor_service import PostExtractorService

logger = logging.getLogger(__name__)
router = APIRouter()

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_FOLDER = BASE_DIR / "data"
DEFAULT_CSV = DEFAULT_DATA_FOLDER / "article_links_cleaned.csv"

class BatchUpsertRequest(BaseModel):
    source: Literal["csv", "mysql", "auto"] = "auto"
    csv_path: Optional[str] = None

class BatchUpsertResponse(BaseModel):
    source: str
    total: int
    upserted: int
    failed: int
    failed_ids: list[str]

def detect_source(request: BatchUpsertRequest):
    if request.source == "auto":
        if DEFAULT_CSV.is_file():
            return "csv"
        else:
            return "mysql"
    return request.source

def resolve_csv_path(csv_path: Optional[str]) -> str:
    if csv_path and os.path.isabs(csv_path) and os.path.isfile(csv_path):
        return csv_path
    if csv_path:
        rel_path = (BASE_DIR / csv_path).resolve()
        if rel_path.is_file():
            return str(rel_path)
        candidate = DEFAULT_DATA_FOLDER / Path(csv_path).name
        if candidate.is_file():
            return str(candidate)
    if DEFAULT_CSV.is_file():
        return str(DEFAULT_CSV)
    raise FileNotFoundError(
        f"CSV file not found: tried '{csv_path}', '{DEFAULT_CSV}'. "
        f"(cwd={os.getcwd()}, BASE_DIR={BASE_DIR})"
    )

@router.post(
    "/batch-upsert",
    response_model=BatchUpsertResponse,
    status_code=status.HTTP_200_OK,
    summary="Batch upsert all articles from CSV or database",
    description="Loads, cleans, vectorizes, and upserts all articles from a CSV file or database to Oracle Victory vector DB."
)
async def batch_upsert_endpoint(request: BatchUpsertRequest):
    source_type = detect_source(request)
    vector_service = VectorService()

    if source_type == "csv":
        try:
            csv_path = resolve_csv_path(request.csv_path)
        except FileNotFoundError as e:
            logger.error(f"CSV file not found: {e}")
            raise HTTPException(404, str(e))
        extractor = PostExtractorService(csv_path)
        posts = extractor.get_posts_from_csv()
        if not posts:
            raise HTTPException(400, f"No valid posts found in CSV at {csv_path}")
    elif source_type == "mysql":
        raise HTTPException(501, "MySQL extractor is not yet implemented in this project.")
    else:
        raise HTTPException(400, f"Invalid source: {request.source}")

    upserted = 0
    failed = 0
    failed_ids = []

    for idx, post in enumerate(posts, start=1):
        title = post.get("title", "") or ""
        subtitle = post.get("subtitle", "") or ""
        first_paragraph = post.get("first_paragraph", "") or ""
        url_path = post.get("url") or ""  # <-- domain-less path like 'news/826175/'

        if not (title or subtitle or first_paragraph):
            logger.warning(f"Skipping post with empty fields (ID: {post.get('id')})")
            continue
        try:
            # Field-level embedding and upsert (pass URL so DB URL_PATH is set)
            vector_service.upsert_document(
                str(post["id"]),
                title,
                subtitle,
                first_paragraph,
                post.get("metadata"),
                url_path=url_path,  # <-- IMPORTANT: fills URL_PATH; ARTICLE_ID is derived
            )
            upserted += 1
        except Exception as e:
            logger.error(f"Failed to upsert {post['id']} (row {idx}/{len(posts)}): {e}")
            failed += 1
            failed_ids.append(str(post['id']))
        time.sleep(3)

    if upserted == 0:
        logger.error("All upserts failed—returning HTTP 500.")
        raise HTTPException(
            500,
            detail=f"All upserts failed ({failed} out of {len(posts)}). Check logs for errors."
        )
    if failed > 0:
        logger.warning(f"Batch upsert completed with errors: {failed} failed, {upserted} succeeded.")

    return BatchUpsertResponse(
        source=source_type,
        total=len(posts),
        upserted=upserted,
        failed=failed,
        failed_ids=failed_ids
    )
