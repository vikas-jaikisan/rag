import os
import sys
import tempfile
import uuid
import re
import supabase
from dotenv import load_dotenv
from datetime import date
from typing import Optional, List, Dict, Any
from fastapi import UploadFile, Form
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from datetime import datetime
from src.app.utility.exceptions import CustomException
from src.app.utility.logger import logging

load_dotenv()

supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")
supabase_client = supabase.create_client(supabase_url, supabase_key)


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")



class Ingest_Pipeline:
    def __init__(self):
        # Multi-pattern for headings (numbered, SECTION, Article, lettered)
        self.heading_patterns = [
            re.compile(r'^(\d+\.[\d\.]*)\s+(.+)$', re.MULTILINE),  # 1.2 Title
            re.compile(r'^(?:SECTION|Article)\s+([IVX0-9]+)[.\-:\s]+(.+)$', re.MULTILINE),  # SECTION I: Title
            re.compile(r'^([A-Z]\.)\s+(.+)$', re.MULTILINE),  # A. Title
        ]

    def parse_version(self, filename: str, description: str) -> str:
        logging.info(f"Parsing version from filename: {filename} and description: {description}")
        version_pattern = r'v(\d+\.\d+)|version\s+(\d+\.\d+)'
        match = re.search(version_pattern, filename, re.IGNORECASE)
        if match:
            return match.group(1) or match.group(2)
        match = re.search(version_pattern, description, re.IGNORECASE)
        if match:
            return match.group(1) or match.group(2)
        return f"v_{datetime.now().strftime('%Y%m%d')}"

    def find_superseded_document(self, filename: str, version: str) -> Optional[str]:
        logging.info(f"Finding superseded document for filename: {filename}, version: {version}")
        base_name = re.sub(r'_v\d+\.\d+|_version_\d+\.\d+', '', filename)
        result = supabase_client.table('documents').select('id').eq('is_current', True).ilike('filename', f'%{base_name}%').execute()
        if len(result.data) > 0:
            return result.data[0]['id']
        return None
    
    def extract_section_subsection(self, text: str):
        section = None
        subsection = None
        for pattern in self.heading_patterns:
            headings = pattern.findall(text)
            for heading in headings:
                if len(heading) == 2:
                    number, title = heading
                    if '.' in number or number.isdigit():
                        subsection = f"{number} {title}"
                    else:
                        section = f"{number} {title}"
                        subsection = None
        return section, subsection
    
    def load_document(self, uploaded_file: UploadFile):
        suffix = os.path.splitext(uploaded_file.filename)[-1].lower()
        logging.info(f"Loading document: {uploaded_file.filename} with suffix: {suffix}")
        try:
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
                os.unlink(tmp_path)
                raise ValueError(f"Unsupported file type: {suffix}")
            docs = loader.load()
            os.unlink(tmp_path)
            logging.info(f"Document loaded successfully: {uploaded_file.filename}")
            # Add page numbers
            for i, doc in enumerate(docs):
                doc.metadata["page_number"] = i + 1
            # Log sample content
            if docs:
                logging.info(f"Sample document content: {docs[0].page_content[:200]}")
            return docs
        except Exception as e:
            logging.error(f"Error loading document: {uploaded_file.filename} - {str(e)}")
            raise CustomException(f"Error loading document: {uploaded_file.filename}", error_detail=sys)

    async def ingest_file(
        self, 
        file: UploadFile, 
        description: str = "",
        version: Optional[str] = None,
        force_new_version: bool = False
    ):
        logging.info(f"Starting ingestion for file: {file.filename}")
        try:
            if not version:
                version = self.parse_version(file.filename, description)
            superseded_id = None
            if not force_new_version:
                superseded_id = self.find_superseded_document(file.filename, version)
            docs = self.load_document(file)
            for d in docs:
                d.metadata.update({
                    "filename": file.filename,
                    "description": description,
                    "version": version,
                    "upload_date": datetime.now().isoformat()
                })
            document_id = str(uuid.uuid4())
            document_data = {
                "id": document_id,
                "filename": file.filename,
                "description": description,
                "version": version,
                "version_date": datetime.now().isoformat(),
                "is_current": True,
                "supersedes_id": superseded_id
            }
            if superseded_id:
                logging.info(f"Marking superseded document as not current: {superseded_id}")
                supabase_client.table("documents").update({"is_current": False}).eq("id", superseded_id).execute()
            supabase_client.table("documents").insert(document_data).execute()
            splitter = RecursiveCharacterTextSplitter(
                separators=["\n\n", "\n", ". ", " ", ""],
                chunk_size=1000,
                chunk_overlap=150,
            )
            chunks = splitter.split_documents(docs)
            logging.info(f"Document split into {len(chunks)} chunks.")
            for i, chunk in enumerate(chunks):
                section, subsection = self.extract_section_subsection(chunk.page_content)
                chunk.metadata.update({
                    "section": section,
                    "subsection": subsection,
                })
                if i < 3:
                    logging.info(f"Chunk {i} sample: {chunk.page_content[:100]}...")
            chunk_records = []
            for i, chunk in enumerate(chunks):
                embedding = embeddings.embed_query(chunk.page_content)
                logging.info(f"Embedding dimensions: {len(embedding)} for chunk {i}")
                chunk_record = {
                    "id": str(uuid.uuid4()),
                    "document_id": document_id,
                    "chunk_index": i,
                    "page_number": chunk.metadata.get("page_number"),
                    "section": chunk.metadata.get("section"),
                    "subsection": chunk.metadata.get("subsection"),
                    "content": chunk.page_content,
                    "embedding": embedding
                }
                chunk_records.append(chunk_record)
            logging.info(f"Prepared {len(chunk_records)} chunk records for insertion.")
            for chunk in chunk_records:
                supabase_client.table("document_chunks").insert(chunk).execute()
            logging.info(f"Inserted all chunks for document: {file.filename}")
            return {
                "status": "success", 
                "document_id": document_id,
                "version": version,
                "chunks_added": len(chunks),
                "superseded_document": superseded_id
            }
        except Exception as e:
            logging.error(f"Error during ingestion for file: {file.filename} - {str(e)}")
            raise CustomException(f"Error during ingestion for file: {file.filename}", error_detail=sys)