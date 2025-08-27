import os
import tempfile
from datetime import date
from fastapi import UploadFile, Form
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from langchain.schema import Document



PG_URI = os.getenv("PG_URI", "postgresql+psycopg2://postgres:postgres@localhost:5432/ragdb")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "company_docs")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = PGVector(
    connection=PG_URI,
    embeddings=embeddings,
    collection_name=COLLECTION_NAME,
)


class Ingest_Pipeline:
    def __init__(self):
        pass

    def load_document(self, uploaded_file: UploadFile):
        suffix = os.path.splitext(uploaded_file.filename)[-1].lower()

        # save to temporary file path
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.file.read())
            tmp_path = tmp.name

        if suffix == ".pdf":
            loader = PyPDFLoader(tmp_path)
        elif suffix == ".docx":
            loader = Docx2txtLoader(tmp_path)
        elif suffix == ".txt":
            loader = TextLoader(tmp_path, encoding="utf-8")
        else:
            raise ValueError("Unsupported file type")

        docs = loader.load()
        return docs

    async def ingest_file(self, file: UploadFile, description: str = Form("")):
        # 1. Load into LangChain Documents
        docs = self.load_document(file)

        # 2. Add metadata
        for d in docs:
            d.metadata.update({
                "filename": file.filename,
                "description": description,
                "upload_date": str(date.today())
            })

        # Chunking
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(docs)
        
        # Add chunk index to metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i

        # Storing
        vector_store.add_documents(chunks)

        return {"status": "success", "chunks_added": len(chunks)}










