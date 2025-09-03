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
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from langchain.schema import Document
from datetime import datetime

load_dotenv()

supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")
supabase_client = supabase.create_client(supabase_url, supabase_key)


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")



class Ingest_Pipeline:
    def __init__(self):
        self.section_pattern = re.compile(r'^(\d+\.[\d\.]*)\s+(.+)$')
    
    def extract_section_info(self, text):
        """Extract section number and title from text"""
        match = self.section_pattern.match(text)
        if match:
            section_number = match.group(1)
            section_title = match.group(2)
            return section_number, section_title
        return None, None
    
    def extract_document_structure(self, doc):
        """Extract structured information from document (sections, subsections)"""
        current_section = None
        current_subsection = None
        
        for i, page in enumerate(doc.pages):
            text = page.extract_text()
            lines = text.split('\n')
            
            for line in lines:
                section_number, section_title = self.extract_section_info(line)
                if section_number:
                    if len(section_number.split('.')) == 1:
                        current_section = f"{section_number} {section_title}"
                        current_subsection = None
                    elif len(section_number.split('.')) == 2:
                        current_subsection = f"{section_number} {section_title}"
            
            # Add metadata to page
            page.metadata.update({
                'page_number': i+1,
                'section': current_section,
                'subsection': current_subsection
            })
        
        return doc
    
    def parse_version(self, filename: str, description: str) -> str:
        """Extract version information from filename or description"""
        # Try to find version pattern like "v1.0", "version 2.1", etc.
        version_pattern = r'v(\d+\.\d+)|version\s+(\d+\.\d+)'
        
        # Try filename first
        match = re.search(version_pattern, filename, re.IGNORECASE)
        if match:
            return match.group(1) or match.group(2)
            
        # Try description
        match = re.search(version_pattern, description, re.IGNORECASE)
        if match:
            return match.group(1) or match.group(2)
            
        # Default to current date if no version found
        return f"v_{datetime.now().strftime('%Y%m%d')}"

    def find_superseded_document(self, filename: str, version: str) -> Optional[str]:
        """Find previous version of the document that will be superseded"""
        # Extract base name without version
        base_name = re.sub(r'_v\d+\.\d+|_version_\d+\.\d+', '', filename)
        
        # Query for the current version of a document with the same base name
        result = supabase_client.table('documents').select('id').eq('is_current', True).ilike('filename', f'%{base_name}%').execute()
        
        if len(result.data) > 0:
            return result.data[0]['id']
        return None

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
            
        # 1. Load document
        docs = self.load_document(file)
        
        # 2. Add basic metadata
        for d in docs:
            d.metadata.update({
                "filename": file.filename,
                "description": description,
                "version": version,
                "upload_date": datetime.now().isoformat()
            })
        
        # 3. Extract document structure (sections, subsections)
        #! TODO - Section and subsection extraction is not implemented
        for i, d in enumerate(docs):
            d.metadata.update({
                "page_number": i+1,
                "section": f"Section from page {i+1}",
                "subsection": None
            })
        
        # 4. Create document record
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
        
        # 5. If this is a new version, mark the old one as non-current
        if superseded_id:
            supabase_client.table("documents").update({"is_current": False}).eq("id", superseded_id).execute()
        
        # 6. Insert document record
        supabase_client.table("documents").insert(document_data).execute()
        
        # 7. Chunk documents
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(docs)
        
        # 8. Prepare chunks for insertion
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
        
        # 9. Insert chunks
        for chunk in chunk_records:
            supabase_client.table("document_chunks").insert(chunk).execute()
        
        return {
            "status": "success", 
            "document_id": document_id,
            "version": version,
            "chunks_added": len(chunks),
            "superseded_document": superseded_id
        }