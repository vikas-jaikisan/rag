import re
import os
import tempfile
from typing import List, Dict, Any, Optional
import uuid
from fastapi import UploadFile
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from src.app.utility.logger import logging
import supabase
import fitz  # PyMuPDF
from datetime import datetime
from unstructured.partition.auto import partition

class DocumentProcessor:
    def __init__(self):
        # Initialize embedding model
        self.embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",  # Better for enterprise documents
            encode_kwargs={"normalize_embeddings": True}
        )
        
        # Supabase setup
        self.supabase_client = supabase.create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
        

    async def process_document(self, file: UploadFile, description: str = "", version: Optional[str] = None, force_new_version: bool = False):
        """Process any document type with our robust ingestion pipeline"""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
                tmp.write(file.file.read())
                tmp_path = tmp.name
            
            doc_metadata = self._extract_document_metadata(file.filename, description, version)
            
            # This now returns the final, processed chunks directly
            document_id, chunks = await self._process_file_by_type(tmp_path, file.filename, doc_metadata, force_new_version)
            
            logging.info(f"Generated {len(chunks)} chunks for document {document_id}")
            
            # Embed and store the high-quality chunks
            await self._embed_and_store_chunks(document_id, chunks)
            
            os.unlink(tmp_path)
            
            return {
                "status": "success",
                "document_id": document_id,
                "chunks_processed": len(chunks)
            }
        
        except Exception as e:
            logging.error(f"Document processing error: {str(e)}")
            raise e

    def _extract_document_metadata(self, filename, description, version):
        """Extract and normalize document metadata"""
        # Extract version from filename or generate one
        if not version:
            version_pattern = r'v(\d+(\.\d+)?)'
            match = re.search(version_pattern, filename)
            version = match.group(1) if match else f"v{datetime.now().strftime('%Y%m%d')}"
        
        return {
            "filename": filename,
            "description": description,
            "version": version,
            "upload_date": datetime.now().isoformat()
        }


    async def _process_file_by_type(self, file_path, filename, metadata, force_new_version: bool = False):
        """Processes the file using Unstructured.io and our new chunking strategy."""
        document_id = str(uuid.uuid4())
        
        # Create document record in Supabase
        doc_record = {
            "id": document_id,
            "filename": metadata["filename"],
            "description": metadata["description"],
            "version": metadata["version"],
            "version_date": datetime.now().isoformat(),
            "is_current": True
        }
        
        if not force_new_version:
            superseded = await self._find_superseded_document(metadata["filename"], metadata["version"])
            if superseded:
                doc_record["supersedes_id"] = superseded
                self.supabase_client.table("documents").update({"is_current": False}).eq("id", superseded).execute()
        
        self.supabase_client.table("documents").insert(doc_record).execute()
        
        # Process document content using Unstructured
        logging.info(f"Partitioning document: {filename} with 'hi_res' strategy.")
        # Use "hi_res" strategy for better accuracy on complex PDFs
        elements = partition(filename=file_path, strategy="hi_res", pdf_infer_table_structure=True)
        logging.info(f"Elements extracted: {elements}")
        # Apply our new, robust chunking strategy
        logging.info(f"Applying strategic chunking to {len(elements)} elements.")
        chunks = self._chunk_elements_by_strategy(elements)
        logging.info(f"Chuncks: {chunks}")
        
        return document_id, chunks


    def _chunk_elements_by_strategy(self, elements: List[Any]) -> List[Dict[str, Any]]:
        """
        - It uses Title and Header elements to establish a document hierarchy.
        - Textual content is grouped under the correct hierarchy and then split.
        - Tables are preserved as whole units.
        - Metadata (section, subsection) is clean and contextually accurate.
        """
        chunks = []
        text_splitter = TokenTextSplitter(chunk_size=512, chunk_overlap=100)
        
        text_batch = ""
        current_section = "Introduction"
        current_subsection = None
        current_page = None

        def flush_text_batch():
            nonlocal text_batch, chunks
            if text_batch.strip():
                sub_chunks = text_splitter.split_text(text_batch)
                for sub_chunk in sub_chunks:
                    chunks.append({
                        "content": sub_chunk,
                        "page_number": current_page,
                        "section": current_section,
                        "subsection": current_subsection
                    })
                text_batch = ""

        for el in elements:
            page_number = getattr(el.metadata, "page_number", None)
            if page_number:
                current_page = page_number

            category = el.category.lower()

            if category == "title":
                flush_text_batch()
                current_section = el.text.strip()
                current_subsection = None # Reset subsection on new main title
            
            elif category == "header":
                flush_text_batch()
                current_subsection = el.text.strip()

            elif category == "table":
                flush_text_batch()
                chunks.append({
                    "content": el.text,
                    "page_number": current_page,
                    "section": current_section,
                    "subsection": "Table" # Assign a clear subsection for tables
                })

            elif category in ["narrativetext", "listitem", "text"]:
                text_batch += el.text + "\n\n"
            
            # Ignore footers, headers, and tiny elements that are likely noise
            elif category in ["page_footer", "page_header"] or len(el.text.strip()) < 25:
                continue
            
            else: # Catch-all for other useful text-based categories
                text_batch += el.text + "\n\n"

        # Ensure the very last batch of text is processed
        flush_text_batch()

        # Add a final chunk_index to all processed chunks
        for i, chunk in enumerate(chunks):
            chunk["chunk_index"] = i
        
        return chunks


    async def _embed_and_store_chunks(self, document_id, chunks):
        """Generate embeddings for chunks and store in database"""
        for i, chunk in enumerate(chunks):
            try:
                # Generate embedding
                embedding = self.embeddings.embed_query(chunk["content"])
                
                # Create chunk record
                chunk_record = {
                    "id": str(uuid.uuid4()),
                    "document_id": document_id,
                    "chunk_index": i,
                    "page_number": chunk["page_number"],
                    "section": chunk["section"],
                    "subsection": chunk["subsection"],
                    "content": chunk["content"],
                    "embedding": embedding
                }
                
                # Insert chunk
                self.supabase_client.table("document_chunks").insert(chunk_record).execute()
                
            except Exception as e:
                logging.error(f"Error embedding chunk {i}: {str(e)}")
                raise e

    async def _find_superseded_document(self, filename, version):
        """Find previous version of document to supersede"""
        # Extract base name without version info
        base_name = re.sub(r'_v\d+(\.\d+)?|_version_\d+(\.\d+)?', '', filename)
        
        # Query for current version with same base name
        result = self.supabase_client.table("documents").select("id").eq("is_current", True).ilike("filename", f"%{base_name}%").execute()
        
        if result.data:
            return result.data[0]["id"]
        return None

