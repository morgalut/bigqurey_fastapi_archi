from fastapi import APIRouter, Depends, HTTPException
from app.db.oracle_vector import OracleVectorClient
from app.config.settings import VectorSettings

router = APIRouter()

def get_oracle_vector_client():
    # You may want to cache this in real use!
    settings = VectorSettings()
    return OracleVectorClient(settings)

@router.get("/health/vector", summary="Check Oracle Vector Store Health")
def vector_health_check(oracle_client: OracleVectorClient = Depends(get_oracle_vector_client)):
    try:
        oracle_client.validate_or_raise()
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
