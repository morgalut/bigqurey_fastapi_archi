# backend/app/router/relevance.py

from fastapi import APIRouter, HTTPException, Body
from pydantic import BaseModel, ValidationError
from typing import Optional, List, Dict, Any

from app.service.vector_service import VectorService  # assumes this wraps OracleVectorClient

router = APIRouter()

# ====== Models ======

class ArticleItem(BaseModel):
    id: str
    title: str
    subtitle: Optional[str] = ""
    first_paragraph: Optional[str] = ""
    category: Optional[str] = None

class RelevanceRequest(BaseModel):
    current_article: ArticleItem
    history: List[ArticleItem] = []

class ArticleResponse(BaseModel):
    id: str
    title: str
    subtitle: str
    first_paragraph: str
    category: Optional[str] = None

# ====== Helpers ======

def _has_title_and_subtitle(r: Dict[str, Any]) -> bool:
    return bool(r.get("title")) and bool(r.get("subtitle"))

def _has_title(r: Dict[str, Any]) -> bool:
    return bool(r.get("title"))

def _normalize_best(best: Dict[str, Any]) -> Dict[str, Any]:
    best["title"] = best.get("title") or ""
    best["subtitle"] = best.get("subtitle") or ""
    best["first_paragraph"] = best.get("first_paragraph") or ""
    metadata = best.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    best["category"] = best.get("category") or metadata.get("category", "")
    return best

# ====== Core Scoring (single) ======

def _score_relevance(query: RelevanceRequest) -> Dict[str, Any]:
    vector_service = VectorService()
    client = vector_service.client

    db_candidates = client.search_by_multi_fields(query.current_article.dict(), top_k=15)
    history_candidates = [h.dict() for h in query.history if h.id != query.current_article.id]
    candidates = [r for r in (db_candidates + history_candidates) if r.get("id") != query.current_article.id]

    best: Dict[str, Any] | None = None
    for selector in (
        lambda: [r for r in candidates if _has_title_and_subtitle(r)],
        lambda: [r for r in candidates if _has_title(r)],
        lambda: candidates,
    ):
        filtered = selector()
        if filtered:
            best = filtered[0]
            break

    if best is None:
        best = {"id": "", "title": "", "subtitle": "", "first_paragraph": "", "metadata": {}, "category": ""}
    return _normalize_best(best)

# ====== Core Scoring (top-K list) ======

def _score_relevance_many(query: RelevanceRequest, top_k: int = 5) -> List[Dict[str, Any]]:
    vector_service = VectorService()
    client = vector_service.client

    seed = client.search_by_multi_fields(query.current_article.dict(), top_k=max(30, top_k * 6))
    seed.extend(h.dict() for h in query.history if h.id != query.current_article.id)

    seen, candidates = set([query.current_article.id]), []
    for r in seed:
        rid = str(r.get("id") or "")
        if not rid or rid in seen:
            continue
        seen.add(rid)
        candidates.append(r)

    tier1 = [r for r in candidates if _has_title_and_subtitle(r)]
    tier2 = [r for r in candidates if _has_title(r) and r not in tier1]
    tier3 = [r for r in candidates if r not in tier1 and r not in tier2]
    ordered = tier1 + tier2 + tier3

    if not ordered:
        return [_normalize_best({"id": "", "title": "", "subtitle": "", "first_paragraph": "", "metadata": {}, "category": ""})]

    out = [_normalize_best(r) for r in ordered[:top_k]]
    return out

# ====== API Endpoints ======

@router.post("/relevance/score", response_model=ArticleResponse)
async def get_best_article(payload: dict = Body(...)):
    """
    Supports either full shape or simple article form.
    """
    try:
        req = RelevanceRequest(**payload)
    except ValidationError:
        try:
            simple_article = ArticleItem(**payload)
            req = RelevanceRequest(current_article=simple_article, history=[])
        except ValidationError as e:
            raise HTTPException(status_code=422, detail=e.errors())

    best_dict = _score_relevance(req)
    return best_dict

@router.post("/relevance/score_many", response_model=List[ArticleResponse])
async def get_best_articles(payload: dict = Body(...), top_k: int = 5):
    try:
        req = RelevanceRequest(**payload)
    except ValidationError:
        try:
            simple_article = ArticleItem(**payload)
            req = RelevanceRequest(current_article=simple_article, history=[])
        except ValidationError as e:
            raise HTTPException(status_code=422, detail=e.errors())

    best_list = _score_relevance_many(req, top_k=top_k)
    return best_list
