# backend/app/service/bigquery_client.py

import logging
import os
from datetime import datetime, timedelta
from typing import List, Iterable, Tuple, Optional

from google.cloud import bigquery
import google.auth

logger = logging.getLogger(__name__)

PROJECT_ID = "makorrishon-big-query"
DATASET = "analytics_362874204"
LOCATION = "EU"  # set to your dataset's real location

def _bq_client() -> bigquery.Client:
    creds, _ = google.auth.default(quota_project_id=PROJECT_ID)
    return bigquery.Client(project=PROJECT_ID, credentials=creds, location=LOCATION)

def check_connection() -> bool:
    try:
        client = _bq_client()
        client.query("SELECT 1").result()
        logger.info("✅ Successfully connected to BigQuery (project=%s).", PROJECT_ID)
        return True
    except Exception as e:
        logger.exception("❌ BigQuery connection failed: %s: %s", e.__class__.__name__, e)
        return False

def _normalize_ga_cookie(ga_cookie: str) -> str:
    """
    GA cookie like 'GA1.2.1234567890.1699999999' -> '1234567890.1699999999'
    If already '1234567890.1699999999', returns as-is.
    """
    if not ga_cookie:
        return ga_cookie
    parts = ga_cookie.split(".")
    if len(parts) >= 4 and parts[0].startswith("GA"):
        return f"{parts[-2]}.{parts[-1]}"
    return ga_cookie

def _existing_tables_for_dates(client: bigquery.Client, dates: Iterable[str]) -> List[str]:
    wanted = {f"events_{d}" for d in dates} | {f"events_intraday_{d}" for d in dates}
    existing: List[str] = []
    for t in client.list_tables(f"{PROJECT_ID}.{DATASET}"):
        if t.table_id in wanted:
            existing.append(f"{PROJECT_ID}.{DATASET}.{t.table_id}")
    existing.sort(reverse=True)  # newest first
    return existing

def _build_union_query(table_names: List[str]) -> str:
    """
    UNION ALL over GA4 events tables. We extract:
      - page_location, page_referrer, page_path
      - common custom-id params: client_id, _ga, cid
    Only page_view events are used (noise-free).
    """
    selects = []
    for fqtn in table_names:
        selects.append(f"""
          SELECT
            user_pseudo_id,
            event_timestamp,
            (SELECT ep.value.string_value FROM UNNEST(event_params) ep WHERE ep.key = 'page_location')  AS page_location,
            (SELECT ep.value.string_value FROM UNNEST(event_params) ep WHERE ep.key = 'page_referrer')  AS page_referrer,
            (SELECT ep.value.string_value FROM UNNEST(event_params) ep WHERE ep.key = 'page_path')      AS page_path,

            -- Custom identifiers that may mirror cookie/client ids
            (SELECT ep.value.string_value FROM UNNEST(event_params) ep WHERE ep.key = 'client_id')      AS client_id_param,
            (SELECT ep.value.string_value FROM UNNEST(event_params) ep WHERE ep.key = '_ga')            AS ga_param,
            (SELECT ep.value.string_value FROM UNNEST(event_params) ep WHERE ep.key = 'cid')            AS cid_param
          FROM `{fqtn}`
          WHERE event_name = 'page_view'
        """)
    return " \nUNION ALL\n".join(selects)

def _slug_regexes() -> Tuple[str, str, str, str]:
    # Extract path part from our domain:
    from_domain = r"(?i)https?://(?:[^/]+\.)?makorrishon\.co\.il/([^?#]+)"

    # Relative forms we want to return (preferred):
    #   magazine/history/article/186947
    #   culture/article/123456
    article_rel = r"(?i)^((?:amp/)?(?:[a-z0-9\-]+/){1,6}article/\d+)"
    news_rel    = r"(?i)^(?:amp/)?(news/\d+)"

    # Absolute URL fallbacks:
    article_abs = r"(?i)https?://[^/]+/((?:[a-z0-9\-]+/){1,6}article/\d+)"
    news_abs    = r"(?i)https?://[^/]+/(news/\d+)"

    return from_domain, article_rel, news_rel, article_abs, news_abs  # type: ignore[return-value]

def fetch_user_history(
    user_id: str,
    table_date: Optional[str] = None,
    days_back: int = 7,
    max_slugs: Optional[int] = None
) -> List[str]:
    """
    Return the most-recent URL slugs for a GA client over the last `days_back` days.
    Slugs look like:
        • category/.../article/<id>  (preferred)
        • news/<id>                  (fallback)

    Matches by user_pseudo_id and common custom id params (client_id, _ga, cid).
    If `max_slugs` is provided, applies LIMIT; otherwise returns all from last week.
    """
    try:
        client = _bq_client()
        table_date = table_date or os.getenv("BIGQUERY_EVENTS_DATE")

        if table_date:
            dates = [table_date]
        else:
            today = datetime.utcnow().date()
            dates = [(today - timedelta(days=i)).strftime("%Y%m%d") for i in range(days_back + 1)]

        tables = _existing_tables_for_dates(client, dates)
        if not tables:
            logger.warning("⚠️ No events tables found for dates=%s in %s.%s.", dates, PROJECT_ID, DATASET)
            return []

        union_sql = _build_union_query(tables)

        cid = _normalize_ga_cookie(user_id)
        cid_nodot = cid.replace(".", "")
        cid_ga_prefixed = f"GA1.1.{cid}"

        from_domain, article_rel, news_rel, article_abs, news_abs = _slug_regexes()

        limit_clause = "LIMIT @max_slugs" if max_slugs is not None else ""

        query = f"""
        WITH events AS (
          {union_sql}
        ),
        resolved AS (
          SELECT
            TIMESTAMP_MICROS(event_timestamp) AS event_time,
            user_pseudo_id,
            page_location, page_referrer, page_path,
            REGEXP_REPLACE(
              REGEXP_EXTRACT(page_location, r'{from_domain}'),
              r'^/+', ''
            ) AS path_from_location,
            CASE
              WHEN REGEXP_CONTAINS(IFNULL(page_referrer,''), r'(?i)^https?://')
                THEN REGEXP_REPLACE(REGEXP_EXTRACT(page_referrer, r'{from_domain}'), r'^/+', '')
              ELSE REGEXP_REPLACE(IFNULL(page_referrer,''), r'^/+', '')
            END AS path_from_referrer,
            REGEXP_REPLACE(IFNULL(page_path,''), r'^/+', '') AS path_from_page_path
          FROM events
          WHERE
            user_pseudo_id IN (@cid, @cid_nodot)
            OR client_id_param IN (@cid, @cid_nodot, @cid_ga)
            OR ga_param       IN (@cid, @cid_nodot, @cid_ga)
            OR cid_param      IN (@cid, @cid_nodot, @cid_ga)
        ),
        slugs AS (
          SELECT
            event_time,
            COALESCE(
              REGEXP_EXTRACT(path_from_location, r'{article_rel}'),
              REGEXP_EXTRACT(page_location,     r'{article_abs}'),
              REGEXP_EXTRACT(path_from_referrer,r'{article_rel}'),
              REGEXP_EXTRACT(path_from_page_path,r'{article_rel}'),
              REGEXP_EXTRACT(path_from_location, r'{news_rel}'),
              REGEXP_EXTRACT(page_location,      r'{news_abs}'),
              REGEXP_EXTRACT(path_from_referrer, r'{news_rel}'),
              REGEXP_EXTRACT(path_from_page_path,r'{news_rel}')
            ) AS slug
          FROM resolved
        ),
        ranked AS (
          SELECT
            slug,
            event_time,
            ROW_NUMBER() OVER (PARTITION BY slug ORDER BY event_time DESC) AS rn
          FROM slugs
          WHERE slug IS NOT NULL
        )
        SELECT slug
        FROM ranked
        WHERE rn = 1
        ORDER BY event_time DESC
        {limit_clause}
        """

        params = [
            bigquery.ScalarQueryParameter("cid", "STRING", cid),
            bigquery.ScalarQueryParameter("cid_nodot", "STRING", cid_nodot),
            bigquery.ScalarQueryParameter("cid_ga", "STRING", cid_ga_prefixed),
        ]
        if max_slugs is not None:
            params.append(bigquery.ScalarQueryParameter("max_slugs", "INT64", int(max_slugs)))

        job_config = bigquery.QueryJobConfig(query_parameters=params)

        logger.info("🔎 BigQuery scanning tables: %s", tables)
        logger.info("🔎 Using cid=%s ; cid_nodot=%s ; cid_ga=%s", cid, cid_nodot, cid_ga_prefixed)

        rows = client.query(query, job_config=job_config, location=LOCATION).result()
        slugs = [row["slug"].lstrip("/") for row in rows]

        logger.info(
            "✅ BigQuery returned %d slug(s) for GA cookie '%s' (cid=%s) from %d table(s).",
            len(slugs), user_id, cid, len(tables)
        )
        return slugs

    except Exception as e:
        logger.exception("❌ Failed to fetch user history from BigQuery")
        raise RuntimeError(f"BigQuery error: {e}")

def debug_sample_event_params(table_date: str = "20250813", limit: int = 5) -> list[dict]:
    client = _bq_client()
    sql = f"""
      SELECT `event_params`[SAFE_OFFSET(0)] AS first_param
      FROM `{PROJECT_ID}.{DATASET}.events_{table_date}`
      LIMIT @limit
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("limit", "INT64", limit)],
    )
    rows = client.query(sql, job_config=job_config, location=LOCATION).result()
    return [{"first_param": r["first_param"]} for r in rows]
