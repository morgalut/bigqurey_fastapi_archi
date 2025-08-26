# backend/app/db/vector_repository.py
import json
import logging
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Union, Tuple

import numpy as np
import oracledb

logger = logging.getLogger(__name__)


class VectorRepository:
    """
    Oracle CRUD + ANN search with safe BLOB→VECTOR handling and a hard
    guarantee to return non-empty, non-duplicated results.

    Highlights
    ----------
    • Uses native VECTOR columns (*_v) when present (fastest).
    • For BLOBs, guards with DBMS_LOB.getlength() and optional IS_VALID_VECTOR_BLOB().
      An inline view + /*+ NO_MERGE */ ensures guards run BEFORE TO_VECTOR
      (prevents ORA-51873).
    • Relevance improvements:
        - HYBRID ranking: semantic ANN + lexical token overlap (he/en stopwords).
        - Soft boosts for same category and recency; robust gating of off-topic hits.
        - Per-field weights: title (0.55), paragraph (0.30), subtitle (0.15).
    • Robust fallbacks:
        1) Python cosine scan over a sample if Oracle ANN returns too few rows.
        2) “Recency” fallback (real, recent articles with text) if still empty.
        3) As a last resort, a hydrated item derived from the request payload.
    • Strict uniqueness:
        - Deduplicates by ID (keep best score) and by normalized title key
          (so the same article text under different IDs appears once only).
    """

    # ---------------------------- Init ----------------------------

    def __init__(self, connection: oracledb.Connection, settings, embedder):
        self.connection = connection
        self.settings = settings
        self._embedding_model = embedder  # HFEmbeddings instance

        self._table = (self.settings.table_name or "DOCUMENTS_VECTORS").upper()
        self._expected_dim = int(self.settings.vector_dimension or 384)
        self._expected_bytes = self._expected_dim * 4

        self._use_vector_cols = self._detect_vector_mode()
        self._valid_blob_func = self._resolve_valid_blob_func()  # e.g. "APP_USER.IS_VALID_VECTOR_BLOB" or None

        # lightweight stopword lists (he/en); keep minimal and safe
        self._he_stop = {
            "את", "על", "של", "שלו", "שלי", "עם", "גם", "או", "אם", "כי",
            "אך", "לא", "כן", "זה", "זו", "הוא", "היא", "הם", "הן", "אלה",
            "אלו", "כל", "עוד", "כדי", "מ", "מן", "ל", "עליו", "אל", "אך",
            "אז", "זו", "כך", "וכן", "וכן", "יש", "אין", "היו", "הייתה", "הינו"
        }
        self._en_stop = {
            "the", "and", "or", "but", "is", "are", "was", "were", "to", "of",
            "in", "on", "for", "by", "as", "at", "from", "that", "this", "it",
            "be", "an", "a", "with", "has", "have", "had", "will", "would"
        }

    def _detect_vector_mode(self) -> bool:
        cur = self.connection.cursor()
        cur.execute(
            """
            SELECT COUNT(*)
            FROM   user_tab_columns
            WHERE  table_name = :t
            AND    column_name IN ('EMBEDDING_TITLE_V','EMBEDDING_SUBTITLE_V','EMBEDDING_FIRST_PARAGRAPH_V')
            """,
            {"t": self._table},
        )
        has_any = cur.fetchone()[0] > 0
        logger.info("🔎 VECTOR mode: %s", "ON" if has_any else "OFF (using BLOBs with guards)")
        return has_any

    def _resolve_valid_blob_func(self) -> Optional[str]:
        """Find IS_VALID_VECTOR_BLOB (schema-qualified) or None (prevents ORA-00904)."""
        try:
            cur = self.connection.cursor()
            cur.execute(
                """
                SELECT owner
                FROM   all_objects
                WHERE  object_name = 'IS_VALID_VECTOR_BLOB'
                AND    object_type = 'FUNCTION'
                ORDER  BY CASE WHEN owner = USER THEN 0 ELSE 1 END
                FETCH FIRST 1 ROWS ONLY
                """
            )
            row = cur.fetchone()
            if not row:
                logger.warning("is_valid_vector_blob() not found; using byte-length guard only.")
                return None
            owner = str(row[0]).upper()
            logger.info("Using %s.IS_VALID_VECTOR_BLOB for BLOB validation", owner)
            return f"{owner}.IS_VALID_VECTOR_BLOB"
        except Exception as e:
            logger.warning("Could not resolve IS_VALID_VECTOR_BLOB: %s — using length-only guard", e)
            return None

    # ---------------------------- Utilities ----------------------------

    def _ensure_connection(self) -> oracledb.Connection:
        conn = getattr(self, "connection", None)
        try:
            if conn is None:
                raise RuntimeError("no existing connection")
            conn.ping()
            return conn
        except Exception:
            logger.warning("🔁 Re-opening Oracle connection for VectorRepository")
            user = self.settings.db_user
            pwd = self.settings.oracle_password
            dsn = self.settings.db_dsn
            conn = oracledb.connect(user=user, password=pwd, dsn=dsn)
            self.connection = conn
            return conn

    @staticmethod
    def _norm_slug(x: Optional[str]) -> str:
        if not x:
            return ""
        s = str(x).strip().lstrip("/")  # '/news/123' -> 'news/123'
        m = re.search(r"(?i)\b(news/\d+)\b", s)
        return m.group(1) if m else s

    @staticmethod
    def _to_str(val) -> str:
        if val is None:
            return ""
        if hasattr(val, "read"):  # LOB/CLOB
            try:
                return val.read() or ""
            except Exception:
                return ""
        if isinstance(val, (bytes, bytearray)):
            try:
                return val.decode("utf-8", errors="ignore")
            except Exception:
                return ""
        return str(val)

    @classmethod
    def _parse_metadata(cls, x) -> Dict[str, Any]:
        s = cls._to_str(x).strip()
        if not s:
            return {}
        try:
            return json.loads(s)
        except Exception:
            return {}

    def _validate_embedding(self, embedding: Union[List[float], np.ndarray], expected_dim: int) -> List[float]:
        if isinstance(embedding, bytes):
            logger.error("Bytes provided for embedding; expected list[float].")
            raise TypeError("Do not pass bytes as embedding—pass a list of floats.")
        arr = np.array(embedding, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != expected_dim:
            logger.error("Invalid embedding shape: %s. Expected %d", arr.shape, expected_dim)
            raise ValueError(f"Invalid embedding shape: {arr.shape}. Expected 1D array with {expected_dim} elements")
        out = [float(x) for x in arr.tolist()]
        for i, x in enumerate(out):
            if not isinstance(x, float) or math.isnan(x) or math.isinf(x):
                logger.error("Embedding value error at pos %d: %s", i, x)
                raise ValueError(f"Embedding has NaN/inf/wrong type at pos {i}: {x}")
        return out

    def _log_fallback(self, message: str):
        """Warn or info depending on settings.warn_on_fallback."""
        if getattr(self.settings, "warn_on_fallback", False):
            logger.warning(message)
        else:
            logger.info(message)

    # ---------- Uniqueness helpers ----------

    @staticmethod
    def _norm_title_key(title: Optional[str]) -> str:
        """
        Normalize titles so that the same article under different IDs or with minor
        punctuation differences doesn't appear twice in results.
        Handles CLOB/LOB/bytes safely.
        """
        try:
            t = VectorRepository._to_str(title).strip().lower()
        except Exception:
            t = ""
        t = re.sub(r"\s+", " ", t)
        t = re.sub(r"[^\w\u0590-\u05FF ]+", "", t)
        return t

    def _dedupe_by_id_and_title(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        1) Keep best (highest score) per ID.
        2) From that, keep first occurrence per normalized title key.
        """
        # 1) best per ID
        best_by_id: Dict[str, Dict[str, Any]] = {}
        for c in items:
            cid = str(c.get("id", ""))
            score = float(c.get("final_score", -1e9))
            prev = best_by_id.get(cid)
            if prev is None or score > float(prev.get("final_score", -1e9)):
                best_by_id[cid] = c
        stage1 = sorted(best_by_id.values(), key=lambda x: -float(x.get("final_score", -1.0)))

        # 2) unique by normalized title
        seen_titles: set = set()
        out: List[Dict[str, Any]] = []
        for c in stage1:
            key = self._norm_title_key(c.get("title"))
            if key and key in seen_titles:
                continue
            if key:
                seen_titles.add(key)
            out.append(c)
        return out

    # ---------- Tokenization / lexical overlap ----------

    def _tokenize(self, text: str) -> List[str]:
        s = self._to_str(text).lower()
        s = re.sub(r"[^\w\u0590-\u05FF]+", " ", s)
        toks = [t for t in s.split() if len(t) >= 3]
        toks = [t for t in toks if t not in self._he_stop and t not in self._en_stop]
        return toks

    def _keyword_set(self, *parts: str) -> set:
        out = set()
        for p in parts:
            if not p:
                continue
            for t in self._tokenize(p):
                out.add(t)
        return out

    def _lexical_overlap(self, qset: set, rec: Dict[str, Any]) -> Tuple[int, float]:
        """
        Return (intersection_count, normalized_ratio) where ratio ~ overlap / |qset|.
        """
        cand = self._keyword_set(rec.get("title", ""), rec.get("subtitle", ""), rec.get("first_paragraph", ""))
        inter = len(qset & cand)
        base = max(len(qset), 1)
        return inter, inter / base

    # ---------------------------- CRUD ----------------------------

    def get_articles_by_ids(self, ids: Iterable[str]) -> List[Dict[str, Any]]:
        ids = [self._norm_slug(i) for i in (ids or []) if i]
        ids = [i for i in ids if i]
        if not ids:
            return []

        # prepare both slug forms and numeric tails
        slug_set, num_set = [], []
        for s in ids:
            slug_set.append(s)
            tail = s.rsplit("/", 1)[-1]
            if tail.isdigit():
                num_set.append(tail)

        def _unique(seq):
            seen, out = set(), []
            for x in seq:
                if x not in seen:
                    seen.add(x)
                    out.append(x)
            return out

        slug_list = _unique(slug_set)
        num_list = _unique(num_set)

        slug_binds = {f"s{i}": v for i, v in enumerate(slug_list, 1)}
        num_binds = {f"n{i}": v for i, v in enumerate(num_list, 1)}

        where_clauses, bind_vars = [], {}
        if slug_binds:
            where_clauses.append("id IN (" + ", ".join(":" + k for k in slug_binds.keys()) + ")")
            bind_vars.update(slug_binds)
        if num_binds:
            where_clauses.append("id IN (" + ", ".join(":" + k for k in num_binds.keys()) + ")")
            bind_vars.update(num_binds)

        if not where_clauses:
            return []

        sql = f"""
            SELECT id, title, subtitle, first_paragraph, metadata, created_at
            FROM   {self._table}
            WHERE  {" OR ".join(where_clauses)}
        """

        logger.info(
            "🔎 Oracle get_articles_by_ids -> table=%s, slugs=%d, nums=%d",
            self._table,
            len(slug_list),
            len(num_list),
        )

        conn = self._ensure_connection()
        rows: List[Dict[str, Any]] = []
        with conn.cursor() as cur:
            cur.execute(sql, bind_vars)
            for rid, title, subtitle, first_paragraph, metadata, created_at in cur:
                md = self._parse_metadata(metadata)
                rows.append(
                    {
                        "id": self._to_str(rid),
                        "title": self._to_str(title),
                        "subtitle": self._to_str(subtitle),
                        "first_paragraph": self._to_str(first_paragraph),
                        "metadata": md,
                        "category": (md.get("category") if isinstance(md, dict) else None) or "",
                        "created_at": created_at,
                    }
                )

        # preserve requested order preference
        by_id = {r["id"]: r for r in rows}
        out: List[Dict[str, Any]] = []
        for s in slug_list + num_list:
            if s in by_id and by_id[s] not in out:
                out.append(by_id[s])
        for r in rows:
            if r not in out:
                out.append(r)

        logger.info("✅ Oracle returned %d article record(s).", len(out))
        return out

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
        edim = self._expected_dim
        cursor = self.connection.cursor()
        logger.info(
            "⬆️ Upserting doc_id=%s | title='%s...' | url_path='%s'",
            doc_id,
            (title or "")[:30],
            (url_path or "")[:60],
        )
        try:
            emb_title = self._validate_embedding(embedding_title, edim)
            emb_subtitle = self._validate_embedding(embedding_subtitle, edim)
            emb_first_paragraph = self._validate_embedding(embedding_first_paragraph, edim)

            cursor.execute(f"DELETE FROM {self._table} WHERE id = :1", [doc_id])
            cursor.execute(
                f"""
                INSERT INTO {self._table}
                    (id, title, subtitle, first_paragraph,
                     embedding_title, embedding_subtitle, embedding_first_paragraph,
                     url_path, metadata, created_at)
                VALUES
                    (:id, :title, :subtitle, :first_paragraph,
                     :embedding_title, :embedding_subtitle, :embedding_first_paragraph,
                     :url_path, :metadata, SYSTIMESTAMP)
                """,
                {
                    "id": doc_id,
                    "title": title,
                    "subtitle": subtitle,
                    "first_paragraph": first_paragraph,
                    "embedding_title": np.array(emb_title, dtype=np.float32).tobytes(),
                    "embedding_subtitle": np.array(emb_subtitle, dtype=np.float32).tobytes(),
                    "embedding_first_paragraph": np.array(emb_first_paragraph, dtype=np.float32).tobytes(),
                    "url_path": url_path or None,
                    "metadata": metadata,
                },
            )
            self.connection.commit()
            logger.info("✅ Upserted doc_id=%s", doc_id)
        except oracledb.DatabaseError as e:
            self.connection.rollback()
            (error,) = e.args
            logger.error(
                "ORACLE error (code=%s): %s | doc_id=%s",
                getattr(error, "code", "N/A"),
                getattr(error, "message", str(error)),
                doc_id,
            )
            raise
        except Exception:
            self.connection.rollback()
            logger.exception("Failed to upsert doc_id=%s", doc_id)
            raise

    def upsert_documents_batch(self, docs: List[Dict]) -> None:
        edim = self._expected_dim
        cursor = self.connection.cursor()
        logger.info("⬆️ Batch upserting %d documents", len(docs))
        try:
            ids = [doc["id"] for doc in docs if "id" in doc]
            chunk_size = 1000
            for i in range(0, len(ids), chunk_size):
                id_chunk = ids[i : i + chunk_size]
                placeholder = ",".join(f":{j+1}" for j in range(len(id_chunk)))
                try:
                    cursor.execute(f"DELETE FROM {self._table} WHERE id IN ({placeholder})", id_chunk)
                except Exception as e:
                    logger.warning("⚠️ Could not delete ids %s: %s", id_chunk, e)

            for doc in docs:
                try:
                    emb_title = self._validate_embedding(doc["embedding_title"], edim)
                    emb_subtitle = self._validate_embedding(doc["embedding_subtitle"], edim)
                    emb_first_paragraph = self._validate_embedding(doc["embedding_first_paragraph"], edim)
                    cursor.execute(
                        f"""
                        INSERT INTO {self._table}
                            (id, title, subtitle, first_paragraph,
                             embedding_title, embedding_subtitle, embedding_first_paragraph,
                             url_path, metadata, created_at)
                        VALUES
                            (:id, :title, :subtitle, :first_paragraph,
                             :embedding_title, :embedding_subtitle, :embedding_first_paragraph,
                             :url_path, :metadata, SYSTIMESTAMP)
                        """,
                        {
                            "id": doc["id"],
                            "title": doc.get("title", ""),
                            "subtitle": doc.get("subtitle", ""),
                            "first_paragraph": doc.get("first_paragraph", ""),
                            "embedding_title": np.array(emb_title, dtype=np.float32).tobytes(),
                            "embedding_subtitle": np.array(emb_subtitle, dtype=np.float32).tobytes(),
                            "embedding_first_paragraph": np.array(emb_first_paragraph, dtype=np.float32).tobytes(),
                            "url_path": doc.get("url") or None,
                            "metadata": doc.get("metadata"),
                        },
                    )
                except Exception as e:
                    logger.error("❌ Failed to insert doc_id=%s in batch: %s", doc.get("id"), e)

            self.connection.commit()
            logger.info("✅ Batch upsert completed: %d documents", len(docs))
        except Exception:
            self.connection.rollback()
            logger.exception("❌ Batch upsert failed")
            raise

    # ---------------------------- ANN / Search ----------------------------

    @staticmethod
    def _build_vector_sql(
        table: str,
        field: str,
        dim: int,
        metric: str = "COSINE",
        extra_select: str = "",
        where: str = "",
        top_k: int = 10,
        column_is_blob: bool = True,
    ) -> str:
        """
        Build an ANN SQL string. If `where` is provided, the base table is wrapped
        in an inline view so the guard executes BEFORE TO_VECTOR is evaluated.
        """
        if where:
            alias = "t"
            from_clause = f"(SELECT /*+ NO_MERGE */ * FROM {table} WHERE {where}) {alias}"
            col = lambda c: f"{alias}.{c}"
        else:
            from_clause = table
            col = lambda c: c

        left_expr = f"TO_VECTOR({col(field)}, {dim}, FLOAT32)" if column_is_blob else col(field)

        dist_expr = (
            f"VECTOR_DISTANCE({left_expr}, TO_VECTOR(:qvec, {dim}, FLOAT32), {metric})"
            if metric and metric.upper() != "COSINE"
            else f"VECTOR_DISTANCE({left_expr}, TO_VECTOR(:qvec, {dim}, FLOAT32))"
        )

        fields = ", ".join([col("id"), col("title"), col("subtitle"), col("first_paragraph"), col("metadata")])
        if extra_select:
            fields += ", " + extra_select

        sql = f"""
            SELECT {fields}, {dist_expr} AS distance
            FROM   {from_clause}
            ORDER  BY distance
            FETCH  FIRST {top_k} ROWS ONLY
        """.strip()
        return sql

    # ---------- Helpers: hydrate + guarantee non-empty ----------

    def _hydrate_and_filter(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Fill missing text/category fields from Oracle; drop entries that are still empty.
        (CLOB-safe: always converts to str before .strip())
        """
        need = [
            c["id"]
            for c in candidates
            if not c.get("title") or not c.get("first_paragraph") or not c.get("category")
        ]
        if need:
            looked_up = {r["id"]: r for r in self.get_articles_by_ids(need)}
            for c in candidates:
                src = looked_up.get(c["id"])
                if not src:
                    continue
                for k in ("title", "subtitle", "first_paragraph", "category", "created_at"):
                    if not c.get(k):
                        c[k] = src.get(k, "") or ""

                if not c.get("metadata"):
                    c["metadata"] = src.get("metadata") or {}

        out = []
        for c in candidates:
            title_s = self._to_str(c.get("title"))
            para_s = self._to_str(c.get("first_paragraph"))
            if (title_s and title_s.strip()) or (para_s and para_s.strip()):
                c["title"] = title_s
                c["first_paragraph"] = para_s
                c["subtitle"] = self._to_str(c.get("subtitle"))
                out.append(c)
        return out

    def _build_fallback_from_query(self, query: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": query.get("id") or query.get("fallback_id") or "current",
            "title": (query.get("title") or "Recommended article"),
            "subtitle": (query.get("subtitle") or ""),
            "first_paragraph": (query.get("first_paragraph") or ""),
            "metadata": {},
            "category": (query.get("category") or ""),
            "final_score": 0.0,
        }

    def _recent_nonempty_articles(self, limit: int) -> List[Dict[str, Any]]:
        cursor = self.connection.cursor()
        sql = f"""
            SELECT id, title, subtitle, first_paragraph, metadata, created_at
            FROM   {self._table}
            WHERE  NVL(DBMS_LOB.getlength(title), 0) > 0
               OR  NVL(DBMS_LOB.getlength(first_paragraph), 0) > 0
            ORDER  BY created_at DESC
            FETCH  FIRST :lim ROWS ONLY
        """
        cursor.execute(sql, {"lim": max(1, int(limit))})
        rows = cursor.fetchall()
        out: List[Dict[str, Any]] = []
        for rid, title, subtitle, para, metadata, created_at in rows:
            md = self._parse_metadata(metadata)
            out.append(
                {
                    "id": self._to_str(rid),
                    "title": self._to_str(title),
                    "subtitle": self._to_str(subtitle),
                    "first_paragraph": self._to_str(para),
                    "metadata": md,
                    "category": (md.get("category") if isinstance(md, dict) else None) or "",
                    "created_at": created_at,
                    "final_score": 0.0,
                }
            )
        return out

    # ---------------------------- Search ----------------------------

    def search_by_multi_fields(self, query: Dict[str, Any], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Find the closest content to the current article (title/subtitle/first_paragraph).

        Pipeline:
          1) Oracle ANN on *_v (or guarded BLOBs) for each available field.
          2) Merge per-field results with weights (title>paragraph>subtitle).
          3) Lexical overlap gating/boosting (Hebrew/English tokens).
          4) Soft boosts: same category, recency; min-max normalize before combining.
          5) If too few, Python cosine scan fallback.
          6) Hydrate, dedupe, and top-up with recents if needed.

        Always returns ≥1 item; no duplicates; robust to CLOBs and empty text.
        """
        import numpy as _np

        # --- Prepare embeddings (only for provided fields) ---
        title_txt = (query.get("title") or "").strip()
        sub_txt = (query.get("subtitle") or "").strip()
        para_txt = (query.get("first_paragraph") or "").strip()
        q_category = (query.get("category") or "").strip().lower()

        title_emb = self._embedding_model.embed_text(title_txt) if title_txt else None
        subtitle_emb = self._embedding_model.embed_text(sub_txt) if sub_txt else None
        para_emb = self._embedding_model.embed_text(para_txt) if para_txt else None

        if not any([title_emb, subtitle_emb, para_emb]):
            logger.info("ℹ️ No query text provided; returning single fallback from payload.")
            return [self._build_fallback_from_query(query)]

        # Query keyword set for lexical overlap
        q_tokens = self._keyword_set(title_txt, sub_txt, para_txt)

        cursor = self.connection.cursor()
        all_results: Dict[str, Dict[str, Any]] = {}

        # --- Column selection + guards ---
        if self._use_vector_cols:
            def where_for(field: str) -> str:
                return f"{field} IS NOT NULL"
            cols = [
                ("embedding_title_v", title_emb, 0.55, False),
                ("embedding_first_paragraph_v", para_emb, 0.30, False),
                ("embedding_subtitle_v", subtitle_emb, 0.15, False),
            ]
        else:
            def where_for(field: str) -> str:
                base = f"DBMS_LOB.getlength({field}) = {self._expected_bytes}"
                if self._valid_blob_func:
                    base += f" AND {self._valid_blob_func}({field}, {self._expected_dim}) = 1"
                return base
            cols = [
                ("embedding_title", title_emb, 0.55, True),
                ("embedding_first_paragraph", para_emb, 0.30, True),
                ("embedding_subtitle", subtitle_emb, 0.15, True),
            ]

        # Widen ANN to have enough unique items to re-rank confidently
        ann_fetch = max(60, top_k * 12)

        # --- Execute ANN per-field and merge ---
        for field, emb, weight, is_blob in cols:
            if emb is None:
                continue

            qvec_json = "[" + ",".join(f"{float(x):.6f}" for x in emb) + "]"
            where = where_for(field)
            sql = self._build_vector_sql(
                table=self._table,
                field=field,
                dim=self._expected_dim,
                metric="COSINE",
                top_k=ann_fetch,
                where=where,
                column_is_blob=is_blob,
                extra_select="created_at"
            )
            binds = {"qvec": qvec_json}
            logger.debug("Vector SQL for %s:\n%s\nbinds=%s", field, sql, binds)

            try:
                cursor.execute(sql, binds)
                rows = cursor.fetchall()
            except Exception as e:
                logger.error("Oracle vector SQL failed for %s: %s", field, e)
                rows = []

            for row in rows:
                # id, title, subtitle, first_paragraph, metadata, created_at, distance
                id_val, title, subtitle, para, metadata, created_at, dist = row
                # Oracle COSINE distance: smaller = closer. Convert to a monotonic similarity proxy.
                d = float(dist if dist is not None else 1e9)
                sim = 1.0 / (1.0 + d)

                rec = all_results.get(id_val)
                if rec is None:
                    meta = self._parse_metadata(metadata)
                    rec = all_results.setdefault(
                        id_val,
                        {
                            "id": self._to_str(id_val),
                            "title": title,             # may be CLOB; converted later in hydrate/dedupe
                            "subtitle": subtitle,
                            "first_paragraph": para,
                            "metadata": meta,
                            "category": (meta.get("category") if isinstance(meta, dict) else None) or "",
                            "created_at": created_at,
                            "raw_scores": {},
                            "ann_max_sim": 0.0,        # track max ANN sim across fields (for gating)
                            "final_score": 0.0,
                        },
                    )
                rec["raw_scores"][field] = (sim, weight)
                if sim > rec["ann_max_sim"]:
                    rec["ann_max_sim"] = sim

        # Nothing from ANN? continue to fallbacks
        if not all_results:
            logger.info("ℹ️ No ANN rows, jumping to Python fallback.")
            return self._fallback_search(query, title_emb, subtitle_emb, para_emb, top_k)

        # --- Aggregate weighted ANN score (per candidate) ---
        sims = []
        for val in all_results.values():
            numer = denom = 0.0
            for sim, w in val["raw_scores"].values():
                numer += sim * w
                denom += w
            ann_score = (numer / denom) if denom else 0.0
            val["ann_score"] = ann_score
            sims.append(ann_score)

        # Min-max normalize ANN to [0,1] for stable mixing
        s_min, s_max = (min(sims), max(sims)) if sims else (0.0, 1.0)
        span = (s_max - s_min) if (s_max > s_min) else 1.0
        for v in all_results.values():
            v["ann_norm"] = (v["ann_score"] - s_min) / span

        # --- Lexical gating + soft boosts ---
        candidates = list(all_results.values())

        def recency_norm(dt_obj) -> float:
            try:
                if not dt_obj:
                    return 0.0
                if isinstance(dt_obj, datetime):
                    age_days = max((datetime.now(timezone.utc) - dt_obj).total_seconds() / 86400.0, 0.0)
                else:
                    return 0.0
                # ~1 for very fresh, decays over ~30 days
                return 1.0 / (1.0 + (age_days / 30.0))
            except Exception:
                return 0.0

        # Compute lexical overlap + combined score
        out_scored: List[Dict[str, Any]] = []
        for c in candidates:
            inter_cnt, lex_ratio = self._lexical_overlap(q_tokens, c)
            same_cat = 1.0 if q_category and c.get("category", "").lower() == q_category else 0.0
            rec_boost = recency_norm(c.get("created_at"))

            # gating: if there is absolutely no lexical overlap and ANN is extremely weak, drop
            if inter_cnt == 0 and c.get("ann_max_sim", 0.0) < 0.15:
                continue

            # combine (dominant ANN, meaningful lexical, small category/recency nudges)
            combined = (0.70 * c["ann_norm"]) + (0.22 * min(1.0, lex_ratio * 1.5)) + (0.05 * same_cat) + (0.03 * rec_boost)
            c["final_score"] = combined
            c["lex_overlap"] = inter_cnt
            c["lex_ratio"] = lex_ratio
            out_scored.append(c)

        # If gating was too strict, fall back to ANN-only ordering
        if not out_scored:
            out_scored = candidates
            for c in out_scored:
                c["final_score"] = c.get("ann_norm", 0.0)

        # --- Sort, hydrate, dedupe, and possibly top-up ---
        out_scored = sorted(out_scored, key=lambda x: -x.get("final_score", 0.0))
        out_scored = self._hydrate_and_filter(out_scored)
        out_scored = self._dedupe_by_id_and_title(out_scored)

        if not out_scored:
            recent = self._recent_nonempty_articles(limit=max(1, top_k * 3))
            recent = self._hydrate_and_filter(recent)
            recent = self._dedupe_by_id_and_title(recent)
            if recent:
                return recent[:max(1, top_k)]
            return [self._build_fallback_from_query(query)]

        if len(out_scored) < top_k:
            fill = self._recent_nonempty_articles(limit=top_k * 3)
            existing_ids = {str(c["id"]) for c in out_scored}
            existing_titles = {self._norm_title_key(c.get("title")) for c in out_scored}
            for r in fill:
                rid = str(r.get("id", ""))
                tkey = self._norm_title_key(r.get("title"))
                if rid in existing_ids or (tkey and tkey in existing_titles):
                    continue
                out_scored.append(r)
                existing_ids.add(rid)
                if tkey:
                    existing_titles.add(tkey)
                if len(out_scored) >= top_k:
                    break

        out_scored = sorted(out_scored, key=lambda x: -x.get("final_score", 0.0))
        top_score = out_scored[0].get("final_score", 0.0)
        if top_score < 0.0:
            return [out_scored[0]]
        return out_scored[:max(1, top_k)]

    # -------- Python fallback scan (used when ANN too sparse) --------

    def _fallback_search(
        self,
        query: Dict[str, Any],
        title_emb: Optional[List[float]],
        subtitle_emb: Optional[List[float]],
        para_emb: Optional[List[float]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        import numpy as _np

        cursor = self.connection.cursor()
        sample_limit = 1500
        sql = f"""
            SELECT id, title, subtitle, first_paragraph, metadata,
                   embedding_title, embedding_subtitle, embedding_first_paragraph, created_at
            FROM   {self._table}
            WHERE  NVL(DBMS_LOB.getlength(title), 0) > 0
               OR  NVL(DBMS_LOB.getlength(first_paragraph), 0) > 0
            FETCH  FIRST :limit ROWS ONLY
        """
        cursor.execute(sql, {"limit": sample_limit})
        rows = cursor.fetchall()

        def safe_read(val):
            try:
                if val is None:
                    return ""
                if hasattr(val, "read"):
                    return val.read()
                return str(val)
            except Exception:
                return ""

        def get_vec(blob):
            try:
                if blob is not None and hasattr(blob, "read"):
                    buf = blob.read()
                    if not buf or (len(buf) != self._expected_bytes):
                        return None
                    return _np.frombuffer(buf, dtype=_np.float32)
                return None
            except Exception:
                return None

        def cosine(a, b) -> float:
            try:
                if a is None or b is None:
                    return 0.0
                na, nb = _np.linalg.norm(a), _np.linalg.norm(b)
                if na == 0 or nb == 0:
                    return 0.0
                return float(_np.dot(a, b) / (na * nb))
            except Exception:
                return 0.0

        title_txt = (query.get("title") or "").strip()
        sub_txt = (query.get("subtitle") or "").strip()
        para_txt = (query.get("first_paragraph") or "").strip()
        q_category = (query.get("category") or "").strip().lower()
        q_tokens = self._keyword_set(title_txt, sub_txt, para_txt)

        results: List[Dict[str, Any]] = []
        for row in rows:
            (
                id_val,
                title_c,
                subtitle_c,
                para_c,
                metadata_clob,
                emb_title_blob,
                emb_subtitle_blob,
                emb_para_blob,
                created_at,
            ) = row

            title = safe_read(title_c)
            subtitle = safe_read(subtitle_c)
            para = safe_read(para_c)
            if (not title.strip()) and (not para.strip()):
                continue

            metadata = self._parse_metadata(metadata_clob)
            emb_title_c = get_vec(emb_title_blob)
            emb_sub_c = get_vec(emb_subtitle_blob)
            emb_para_c = get_vec(emb_para_blob)

            fields = [
                (title_emb, emb_title_c, 0.55),
                (para_emb, emb_para_c, 0.30),
                (subtitle_emb, emb_sub_c, 0.15),
            ]
            total_weight = 0.0
            score = 0.0
            for q_emb, c_emb, w in fields:
                if q_emb is not None and c_emb is not None:
                    score += cosine(_np.array(q_emb, dtype=_np.float32), c_emb) * w
                    total_weight += w
            sim = (score / total_weight) if total_weight > 0 else 0.0

            inter_cnt, lex_ratio = self._lexical_overlap(q_tokens, {"title": title, "subtitle": subtitle, "first_paragraph": para})
            same_cat = 1.0 if q_category and (metadata.get("category", "").lower() == q_category) else 0.0

            # Combine similarly to ANN path
            combined = (0.70 * max(sim, 0.0)) + (0.22 * min(1.0, lex_ratio * 1.5)) + (0.05 * same_cat)
            results.append(
                {
                    "id": self._to_str(id_val),
                    "title": title,
                    "subtitle": subtitle,
                    "first_paragraph": para,
                    "metadata": metadata,
                    "category": (metadata.get("category") if isinstance(metadata, dict) else None) or "",
                    "created_at": created_at,
                    "final_score": combined,
                }
            )

        results = sorted(results, key=lambda x: -x.get("final_score", 0.0))
        results = self._hydrate_and_filter(results)
        results = self._dedupe_by_id_and_title(results)
        if not results:
            recent = self._recent_nonempty_articles(limit=max(1, top_k * 3))
            recent = self._hydrate_and_filter(recent)
            recent = self._dedupe_by_id_and_title(recent)
            if recent:
                return recent[:max(1, top_k)]
            return [self._build_fallback_from_query(query)]
        return results[:max(1, top_k)]
