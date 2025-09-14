import os
import datetime
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from src.app.pipelines.ingest import DocumentProcessor
from src.app.pipelines.retrival import RetrievalSystem


load_dotenv()


app = FastAPI(title="RAG Prototype")


app.add_middleware(
CORSMiddleware,
allow_origins=["*"],
allow_credentials=True,
allow_methods=["*"],
allow_headers=["*"],
)
from fastapi import FastAPI, UploadFile, File, Form, Depends
from pydantic import BaseModel
from typing import Optional

app = FastAPI(title="Enterprise Document RAG System")

# Initialize services
document_processor = DocumentProcessor()
retrieval_system = RetrievalSystem()

class QueryRequest(BaseModel):
    query: str
    limit: int = 5
    min_similarity: float = 0.15

@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    description: str = Form(""),
    version: Optional[str] = Form(None),
    force_new_version: bool = Form(False)
):
    """Upload and process a document"""
    result = await document_processor.process_document(file, description, version, force_new_version)
    return result

@app.post("/search")
async def search_documents(request: QueryRequest):
    """Search documents with hybrid approach"""
    results =await retrieval_system.search(
        query=request.query,
        limit=request.limit,
        min_similarity=request.min_similarity,
        synthesize=True
    )
    return {"matches": results}