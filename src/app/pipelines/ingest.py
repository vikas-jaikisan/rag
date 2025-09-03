import os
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
from app.utility.exceptions import CustomException
from app.utility.logger import logging

load_dotenv()

supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")
supabase_client = supabase.create_client(supabase_url, supabase_key)


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")



class Ingest_Pipeline:
    def __init__(self):
        self.section_pattern = re.compile(r'^(\d+\.[\d\.]*)\s+(.+)$')
    
    def parse_version(self, filename: str, description: str) -> str:
        """Extract version information from filename or description"""
        # Try to find version pattern like "v1.0", "version 2.1", etc.
        version_pattern = r'v(\d+\.\d+)|version\s+(\d+\.\d+)'
        
        # Try filename first
        match = re.search(version_pattern, filename, re.IGNORECASE)
        if match:
            return match.group(1) or match.group(2)
            
        match = re.search(version_pattern, description, re.IGNORECASE)
        if match:
            return match.group(1) or match.group(2)

        return f"v_{datetime.now().strftime('%Y%m%d')}"

    # ! TODO - Need to be improved 
    def find_superseded_document(self, filename: str, version: str) -> Optional[str]:
        """Find previous version of the document that will be superseded"""
        # Extract base name without version
        base_name = re.sub(r'_v\d+\.\d+|_version_\d+\.\d+', '', filename)
        
        # Query for the current version of a document with the same base name
        result = supabase_client.table('documents').select('id').eq('is_current', True).ilike('filename', f'%{base_name}%').execute()
        
        if len(result.data) > 0:
            return result.data[0]['id']
        return None
    
    def extract_section_subsection(self, text: str):
        """
        Extracts the most recent section and subsection headings from the chunk text.
        Returns (section, subsection)
        """
        headings = self.section_pattern.findall(text)
        section = None
        subsection = None
        for heading in headings:
            number = heading[0]
            title = heading[3]
            if '.' in number:
                subsection = f"{number} {title}"
            else:
                section = f"{number} {title}"
                subsection = None  # Reset subsection when a new section is found
        return section, subsection
    
    

    def load_document(self, uploaded_file: UploadFile):
        """Load document and extract content with metadata"""
        suffix = os.path.splitext(uploaded_file.filename)[-1].lower()

        # Save to temporary file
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

        try:
            docs = loader.load()
            os.unlink(tmp_path)
            return docs
        except Exception as e:
            os.unlink(tmp_path)
            raise e

    async def ingest_file(
        self, 
        file: UploadFile, 
        description: str = "",
        version: Optional[str] = None,
        force_new_version: bool = False
    ):

        if not version:
            version = self.parse_version(file.filename, description)
            
        # Find superseded document 
        superseded_id = None
        if not force_new_version:
            superseded_id = self.find_superseded_document(file.filename, version)
            
        # Load document
        docs = self.load_document(file)
        
        # Add basic metadata
        for d in docs:
            d.metadata.update({
                "filename": file.filename,
                "description": description,
                "version": version,
                "upload_date": datetime.now().isoformat()
            })
    
        
        # Create document record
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
        
        # If this is a new version, mark the old one as non-current
        if superseded_id:
            supabase_client.table("documents").update({"is_current": False}).eq("id", superseded_id).execute()
        
        # Insert document record
        supabase_client.table("documents").insert(document_data).execute()
        
        # Chunk documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
        )
        chunks = splitter.split_documents(docs)

        for chunk in chunks:
            section, subsection = self.extract_section_subsection(chunk.page_content)
            chunk.metadata.update({
                "section": section,
                "subsection": subsection,
        })


        # Prepare chunks for insertion
        chunk_records = []
        for i, chunk in enumerate(chunks):
            embedding = embeddings.embed_query(chunk.page_content)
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
        
        # Insert chunks
        for chunk in chunk_records:
            supabase_client.table("document_chunks").insert(chunk).execute()
        
        return {
            "status": "success", 
            "document_id": document_id,
            "version": version,
            "chunks_added": len(chunks),
            "superseded_document": superseded_id
        }