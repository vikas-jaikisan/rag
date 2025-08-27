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
        synthesize=query_params.synthesize
    )
    return result

# to_run: uvicorn src.app.main:app --reload
