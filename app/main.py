import logging
import os
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.status import HTTP_200_OK

from app.service.bigquery_client import check_connection
from app.router.batch_upsert import router as batch_upsert_router
from app.router.relevance import router as relevance_router
from app.router.upsert import router as upsert_router
from app.router.health import router as health_router
from app.router.recommendation_router import router as recommendation_router
from app.db import session as db_session  # ✅ Import module, not symbol

from app.config.settings import log_loaded_settings  # ✅ Print + log env

# --- Logging setup ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- FastAPI App Configuration ---
app = FastAPI(
    title="Oracle Vector API",
    description="An API for managing and searching document vectors in Oracle using LangChain + FastAPI.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# --- CORS Configuration ---
def get_allowed_origins() -> list[str]:
    origins = os.getenv("ALLOWED_ORIGINS", "*")
    return origins.split(",") if origins != "*" else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Routers ---
app.include_router(upsert_router, prefix="/vector", tags=["Vector Upsert"])
app.include_router(health_router, tags=["System"])
app.include_router(batch_upsert_router, prefix="/vector", tags=["Batch Upsert"])
app.include_router(relevance_router, tags=["Relevance"])
app.include_router(recommendation_router, tags=["Recommendation"])  # ✅ NEW

# --- Optional root route ---
@app.get("/", tags=["System"])
def root():
    return {
        "message": "✅ Oracle Vector API is running. Use /docs for Swagger UI or /health for DB check."
    }

# --- Startup / Shutdown Lifecycle Hooks ---
@app.on_event("shutdown")
async def shutdown_event():
    logger.info("🛑 Oracle Vector API shutting down.")


@app.on_event("startup")
async def startup_event():
    log_loaded_settings()

    # --- Check Oracle DB connection ---
    if db_session.check_db_connection():  # ✅ Call via module
        logger.info("✅ Oracle DB is connected and accessible.")
        print("✅ Oracle DB is connected and accessible.")
    else:
        logger.error("❌ Oracle DB is NOT reachable.")
        print("❌ Oracle DB is NOT reachable.")

    # --- Check BigQuery connection ---
    require_bq = os.getenv("REQUIRE_BIGQUERY_ON_STARTUP", "true").lower() == "true"
    if not check_connection():
        if require_bq:
            logger.error("❌ BigQuery unreachable and REQUIRE_BIGQUERY_ON_STARTUP=true. Exiting.")
            sys.exit(1)
        else:
            logger.warning("⚠️ BigQuery unreachable, but continuing (REQUIRE_BIGQUERY_ON_STARTUP=false).")

    logger.info("🚀 Oracle Vector API started successfully.")
