# vector_db_orcal/backend/app/db/session.py
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
import oracledb

from app.config.settings import VectorSettings

logger = logging.getLogger(__name__)
MASK = "********"

__all__ = ["get_db_session", "check_db_connection"]

# -------------------- .env loading (best-effort) --------------------

def _load_dotenv_if_present() -> None:
    """
    Best-effort .env loader so the API process has ORACLE_PWD/ORACLE_PDB/etc.
    Works even when you start uvicorn from the host.
    No-op if python-dotenv is not installed.
    """
    if os.getenv("_DOTENV_LOADED") == "1":
        return
    try:
        from dotenv import load_dotenv
    except Exception:
        return

    # search .env in CWD and up to 3 parents
    candidates: list[Path] = []
    cwd = Path.cwd()
    for i in range(4):
        p = cwd if i == 0 else cwd.parents[i - 1]
        candidates.append(p / ".env")

    for env_path in candidates:
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=False)
            os.environ["_DOTENV_LOADED"] = "1"
            logger.info("✅ Loaded environment variables from %s", env_path)
            return

# Try to load once at import-time (safe no-op if not present)
_load_dotenv_if_present()

# -------------------- helpers --------------------

def _mask(p: str | None) -> str:
    if not p:
        return "<empty>"
    return f"{MASK} (len={len(p)})"

def _maybe_warn_weird(value: str | None, label: str) -> None:
    if not value:
        return
    raw = value
    if raw != raw.strip() or any(q in raw for q in ['"', "'"]):
        logger.warning("⚠️ %s appears to include quotes/whitespace: %r", label, raw)

_IDENT_RE = re.compile(r"^[A-Za-z0-9_#$]+$")

def _safe_ident(name: str, fallback: str) -> str:
    """
    Very conservative validation for identifiers like PDB name / schema.
    """
    if name and _IDENT_RE.match(name):
        return name
    logger.warning("⚠️ Unsafe identifier %r; falling back to %r", name, fallback)
    return fallback

def _resolve_sys_pwd() -> str | None:
    """
    Resolve SYS password for self-heal:
    1) env var ORACLE_PWD
    2) try (re)loading .env once more
    """
    sys_pwd = os.getenv("ORACLE_PWD")
    if sys_pwd:
        return sys_pwd
    _load_dotenv_if_present()
    return os.getenv("ORACLE_PWD")

# -------------------- self-heal (fix ORA-01017) --------------------

def _self_heal_app_user(dsn: str, app_user: str, app_pwd: str) -> bool:
    """
    Connect as SYSDBA into the PDB service in the DSN and ensure APP_USER exists,
    unlocked, and has the expected password + grants. Idempotent.
    """
    sys_pwd = _resolve_sys_pwd()
    if not sys_pwd:
        logger.error("🛑 ORACLE_PWD not set (and not found in .env); cannot self-heal APP_USER.")
        return False

    pdb_name_env = os.getenv("ORACLE_PDB", "FREEPDB1")
    pdb_name = _safe_ident(pdb_name_env, "FREEPDB1")

    logger.info("🩺 Self-heal: connecting as SYSDBA to repair %s in %s ...", app_user, pdb_name)

    try:
        # Connect directly to the PDB service given in the DSN, as SYSDBA
        with oracledb.connect(user="sys", password=sys_pwd, dsn=dsn, mode=oracledb.AUTH_MODE_SYSDBA) as sys_conn:
            with sys_conn.cursor() as cur:
                # If DSN points to the CDB service by mistake, try to switch; harmless if already in PDB
                try:
                    cur.execute(f"ALTER SESSION SET CONTAINER = {pdb_name}")
                except Exception:
                    # ignore if not needed / not allowed because we're already in the PDB service
                    pass

                # Idempotent ensure/repair of APP_USER
                cur.execute(
                    """
                    DECLARE
                      v NUMBER := 0;
                    BEGIN
                      SELECT COUNT(*) INTO v FROM dba_users WHERE username = UPPER(:u);
                      IF v = 0 THEN
                        EXECUTE IMMEDIATE 'CREATE USER '||UPPER(:u)||' IDENTIFIED BY "'||REPLACE(:p,'"','""')||'"';
                      ELSE
                        EXECUTE IMMEDIATE 'ALTER USER '||UPPER(:u)||' IDENTIFIED BY "'||REPLACE(:p,'"','""')||'" ACCOUNT UNLOCK';
                      END IF;

                      BEGIN EXECUTE IMMEDIATE 'GRANT CREATE SESSION TO '||UPPER(:u); EXCEPTION WHEN OTHERS THEN NULL; END;
                      BEGIN EXECUTE IMMEDIATE 'GRANT CREATE TABLE, CREATE VIEW, CREATE SEQUENCE, CREATE PROCEDURE TO '||UPPER(:u); EXCEPTION WHEN OTHERS THEN NULL; END;
                      BEGIN EXECUTE IMMEDIATE 'ALTER USER '||UPPER(:u)||' DEFAULT TABLESPACE USERS'; EXCEPTION WHEN OTHERS THEN NULL; END;
                      BEGIN EXECUTE IMMEDIATE 'ALTER USER '||UPPER(:u)||' QUOTA UNLIMITED ON USERS'; EXCEPTION WHEN OTHERS THEN NULL; END;
                    END;
                    """,
                    {"u": app_user, "p": app_pwd},
                )
            sys_conn.commit()

        logger.info("🛠️ Self-heal: %s ensured/unlocked in %s.", app_user.upper(), pdb_name)
        return True

    except Exception as e:
        logger.exception("❌ Self-heal failed: %s", e)
        return False

# -------------------- main API: connect + healthcheck --------------------

def get_db_session():
    """
    Open a DB session using VectorSettings (DB_DSN, DB_USER, ORACLE_PASSWORD).
    On ORA-01017, attempts automatic self-heal then retries once.
    """
    try:
        settings = VectorSettings()
        dsn = settings.db_dsn
        user = settings.db_user
        pwd  = settings.oracle_password

        logger.info("🔌 Connecting to Oracle DB: %s", dsn)
        logger.info("👤 Using user: %s", user)
        logger.info("🔑 Password: %s", _mask(pwd))

        _maybe_warn_weird(user, "DB_USER")
        _maybe_warn_weird(pwd,  "ORACLE_PASSWORD")

        # Normalize obvious whitespace issues before first try
        user_try = user.strip() if user else user
        pwd_try  = pwd.strip()  if pwd  else pwd

        try:
            conn = oracledb.connect(user=user_try, password=pwd_try, dsn=dsn)
        except oracledb.DatabaseError as e:
            err = e.args[0] if e.args else e
            if getattr(err, "code", None) == 1017:
                # Try lowercase username (quoted-identifier scenario)
                if user_try and user_try.upper() == user_try:
                    try:
                        logger.warning("🔁 Retrying with lowercase username (quoted user case?)…")
                        conn = oracledb.connect(user=user_try.lower(), password=pwd_try, dsn=dsn)
                        logger.info("✅ Connected with lowercase username. Consider recreating user unquoted uppercase.")
                        return conn
                    except oracledb.DatabaseError:
                        pass

                # Self-heal then retry with the intended casing
                if _self_heal_app_user(dsn, user_try, pwd_try):
                    logger.info("🔁 Retrying app connection after self-heal…")
                    conn = oracledb.connect(user=user_try, password=pwd_try, dsn=dsn)
                else:
                    logger.error("❌ ORA-01017 persists and self-heal was not possible.")
                    raise
            else:
                # Different Oracle error — re-raise
                raise

        # Try to set CURRENT_SCHEMA to the uppercase variant (harmless if schema differs)
        try:
            with conn.cursor() as c:
                c.execute(f"ALTER SESSION SET CURRENT_SCHEMA = {user_try.upper()}")
        except Exception as e:
            logger.warning("⚠️ Failed to set CURRENT_SCHEMA to %s: %s", user_try.upper(), e)

        conn.autocommit = False
        logger.info("✅ Oracle connection established successfully")
        return conn

    except Exception as e:
        logger.exception("❌ Failed to establish Oracle DB session: %s", str(e))
        raise RuntimeError(f"Could not establish Oracle DB connection: {str(e)}") from e


def check_db_connection() -> bool:
    """
    Perform a quick Oracle DB health check.
    Returns True if SELECT 1 FROM DUAL works, else False.
    """
    logger.info("🔍 Performing Oracle DB connection health check...")
    try:
        with get_db_session() as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT 1 FROM DUAL")
                result = cursor.fetchone()
                if result and result[0] == 1:
                    logger.info("✅ Oracle DB health check passed.")
                    return True
    except Exception as e:
        logger.warning("⚠️ Oracle DB health check failed: %s", e)
    return False
