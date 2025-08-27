import os
import datetime
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv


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


def process_ingest(file_bytes: bytes, filename: str, content_type: str, description: str):
    # Implement your logic here (e.g., save, parse, index, etc.)
    return {
        "filename": filename,
        "description": description,
        "size": len(file_bytes),
        "content_type": content_type,
        "status": "processed"
    }


@app.post("/ingest")
async def ingest(
    file: UploadFile = File(...),
    description: str = Form("")
):
    file_bytes = await file.read()
    result = process_ingest(
        file_bytes=file_bytes,
        filename=file.filename,
        content_type=file.content_type,
        description=description
    )
    return result
