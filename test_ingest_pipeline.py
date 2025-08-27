import io
from fastapi import UploadFile
from src.app.pipelines.ingest import Ingest_Pipeline
import os

from dotenv import load_dotenv
load_dotenv(dotenv_path="/Users/vikaskumarsahu/Documents/rag_prototype/.env")
import os
print("OPENAI_API_KEY:", os.getenv("OPENAI_API_KEY"))
class DummyUploadFile:
    def __init__(self, filename, content, content_type="application/pdf"):
        self.filename = filename
        self.file = io.BytesIO(content)
        self.content_type = content_type


# Prepare a real PDF file for testing
with open("test.pdf", "rb") as f:
    real_pdf_content = f.read()
dummy_file = DummyUploadFile("test.pdf", real_pdf_content)

ingest_pipeline = Ingest_Pipeline()

import asyncio
result = asyncio.run(ingest_pipeline.ingest_file(dummy_file, description="Test doc"))
print(result)
