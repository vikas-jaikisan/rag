import os
import datetime
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from src.app.pipelines.ingest import Ingest_Pipeline
from src.app.pipelines.retrival import Retrieval_Pipeline


load_dotenv()


app = FastAPI(title="RAG Prototype")


app.add_middleware(
CORSMiddleware,
allow_origins=["*"],
allow_credentials=True,
allow_methods=["*"],
allow_headers=["*"],
)


class QueryIn(BaseModel):
    query: str
    k: int = 5
    synthesize: bool = True
    search_type: str = "hybrid"
    exact_match_bonus: float = 0.1


# Initialize pipelines
ingest_pipeline = Ingest_Pipeline()
retrieval_pipeline = Retrieval_Pipeline()


@app.post("/ingest")
async def ingest(
    file: UploadFile = File(...),
    description: str = Form("")
):
    result = await ingest_pipeline.ingest_file(file, description)
    return result


@app.post("/query")
async def query(query_params: QueryIn):
    result = retrieval_pipeline.answer_query(
        query=query_params.query,
        k=query_params.k,
        synthesize=query_params.synthesize,
        search_type=query_params.search_type,
        exact_match_bonus=query_params.exact_match_bonus
    )
    return result

# to_run: uvicorn src.app.main:app --reload
