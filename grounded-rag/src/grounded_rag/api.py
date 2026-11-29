"""HTTP micro-service.

  uvicorn grounded_rag.api:app --app-dir src --port 8000
  curl -s localhost:8000/query -H 'content-type: application/json' \
       -d '{"query": "Does Maria Delgado have CKD?"}' | jq
"""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent import GroundedRAGService
from .schema import ServiceResponse

app = FastAPI(title="Grounded Clinical RAG (synthetic data only)", version="0.1.0")


class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    patient_id: str | None = None
    prompt_version: str = "v2"


@lru_cache(maxsize=1)
def service() -> GroundedRAGService:
    return GroundedRAGService()


@app.get("/health")
def health():
    svc = service()
    return {"status": "ok", "chunks": len(svc.chunks), "embedder": svc.embedder.name, "model": svc.s.model}


@app.post("/query", response_model=ServiceResponse)
def query(req: QueryRequest):
    try:
        return service().query(req.query, patient_id=req.patient_id, prompt_version=req.prompt_version)
    except ValueError as e:          # e.g. unknown patient_id
        raise HTTPException(status_code=400, detail=str(e))
