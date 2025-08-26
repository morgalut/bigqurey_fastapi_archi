# vector_db_orcal/backend/app/service/post_extractor_service.py

from __future__ import annotations

import csv
import json
import logging
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional
from urllib.parse import urlparse, unquote

logger = logging.getLogger(__name__)

# Consider the last run of 4+ digits in the URL path as the article id
ID_REGEX = re.compile(r"(\d{4,})")


@dataclass(frozen=True)
class PostRecord:
    """Typed container for a single normalized post."""
    id: str
    title: str
    subtitle: str
    first_paragraph: str
    metadata: str
    url: str  # domain-less path (what DB column URL_PATH should store)

    def as_dict(self) -> Dict[str, str]:
        return {
            "id": self.id,
            "title": self.title,
            "subtitle": self.subtitle,
            "first_paragraph": self.first_paragraph,
            "metadata": self.metadata,
            "url": self.url,
        }


class PostExtractorService:
    """
    Service that reads posts from a CSV file and normalizes their fields.
    """

    def __init__(self, csv_path: str):
        self.csv_path = csv_path

    # ---------- Public API ----------

    def get_posts_from_csv(self) -> List[Dict]:
        """
        Parse the CSV at self.csv_path and return a list of normalized post dicts.

        Skips rows that have no final id AND no usable text (title/subtitle/first_paragraph).
        """
        posts: List[Dict] = []
        for rec in self._iter_raw_rows(self.csv_path):
            post = self._row_to_post(rec)
            if post is None:
                continue
            posts.append(post.as_dict())
        logger.info("Loaded %d posts from %s", len(posts), self.csv_path)
        return posts

    # ---------- Core row processing ----------

    def _row_to_post(self, row: Dict[str, str]) -> Optional[PostRecord]:
        raw_id = (row.get("id") or row.get("post_id") or "").strip()
        raw_url = (row.get("url") or "").strip()

        # Normalize URL -> 'news/826175/' (no scheme/host)
        url_path = self._normalize_url_path(raw_url)

        # If CSV has no id, derive from URL path
        id_from_url = self._extract_id_from_path(url_path)
        post_id = raw_id or id_from_url or ""

        # Text fields
        title = self.clean_text(row.get("title") or "")
        subtitle = self.clean_text(
            row.get("subtitle") or row.get("sub_title") or row.get("description") or ""
        )
        content = self.clean_text(row.get("content") or "")
        first_paragraph = self.extract_first_paragraph(content)

        # Minimal metadata (kept small for faster transport/querying but enough for context)
        metadata = json.dumps(
            {
                "title": title,
                "subtitle": subtitle,
                "first_paragraph": first_paragraph,
            },
            ensure_ascii=False,
        )

        # Validation / guardrails
        if not post_id or not (title or subtitle or first_paragraph):
            logger.warning(
                "Skipping row: missing essentials. raw_id=%r id_from_url=%r url=%r row_keys=%r",
                raw_id, id_from_url, raw_url, list(row.keys()),
            )
            return None

        return PostRecord(
            id=post_id,
            title=title,
            subtitle=subtitle,
            first_paragraph=first_paragraph,
            metadata=metadata,
            url=url_path,  # store domain-less path; DB column is URL_PATH
        )

    # ---------- Helpers ----------

    @staticmethod
    def _iter_raw_rows(csv_path: str) -> Iterable[Dict[str, str]]:
        """
        Stream CSV rows with utf-8 decoding and header-based access.
        Ensures all values are strings (no None).
        """
        with open(csv_path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                yield {k: (v or "") for k, v in (row or {}).items()}

    @staticmethod
    def _normalize_url_path(url: str) -> str:
        """
        Convert a full URL (or path-like string) to a canonical, domain-less path.

        Behavior:
        - If a scheme/netloc exists (http/https), use parsed.path; otherwise treat input as a path.
        - Decode percent-encodings (also good for Hebrew/Unicode paths).
        - Collapse multiple slashes to a single slash.
        - Strip a single leading slash (DB stores 'news/826175/' rather than '/news/826175/').
        - Preserve trailing slash if present.

        Examples:
          'https://ww.makorrishon.co.il/news/826175/' -> 'news/826175/'
          'http://makorrishon.co.il/opinion/12345'    -> 'opinion/12345'
          '/news/826175/'                              -> 'news/826175/'
          'news/826175'                                -> 'news/826175'
        """
        if not url:
            return ""
        try:
            parsed = urlparse(url)
            # If it's a full URL, take only the path; otherwise accept raw path-like input
            path = parsed.path if (parsed.scheme or parsed.netloc) else url
            # Remove query/fragment regardless
            keep_trailing = path.endswith("/")
            path = unquote(path)
            path = re.sub(r"/{2,}", "/", path).lstrip("/")
            if keep_trailing and path and not path.endswith("/"):
                path += "/"
            return path
        except Exception as e:
            logger.exception("Failed to normalize URL %r: %s", url, e)
            return url.lstrip("/")

    @staticmethod
    def _extract_id_from_path(path: str) -> Optional[str]:
        """
        Extract the last numeric run (>=4 digits) from the path.
        Returns None if no such run exists.

        Examples:
          'news/826175/'     -> '826175'
          'blog/7/2023/42'   -> '2023' (last 4+ digit run)
          'section/item'     -> None
        """
        if not path:
            return None
        matches = list(ID_REGEX.finditer(path))
        return matches[-1].group(1) if matches else None

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Strip basic HTML and whitespace noise. Keeps it simple and fast.
        """
        text = re.sub(r"<[^>]+>", "", text)         # remove tags
        text = text.replace("&nbsp;", " ")          # normalize NBSP
        text = re.sub(r"[ \t]+", " ", text)         # collapse spaces/tabs
        text = text.replace("\r\n", "\n").replace("\r", "\n")  # normalize newlines
        text = re.sub(r"\n{3,}", "\n\n", text)      # collapse long blank runs
        return text.strip()

    @staticmethod
    def extract_first_paragraph(content: str) -> str:
        """
        Heuristic for the first paragraph:
        1) Split on blank lines; take the first non-empty block.
        2) Otherwise, take the first sentence (.+?[.!?]) or fallback to first 200 chars.
        """
        # 1) Paragraph-first approach
        blocks = [b.strip() for b in re.split(r"[\n\r]{2,}", content or "") if b.strip()]
        if blocks:
            return blocks[0]

        # 2) Sentence-first fallback
        match = re.match(r"(.+?[\.\?!])(\s|$)", content or "")
        if match:
            return match.group(1).strip()

        # 3) Length-based final fallback
        return (content or "")[:200].strip()
