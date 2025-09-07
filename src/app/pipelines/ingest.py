import re
import os
import tempfile
from typing import List, Dict, Any, Optional
import uuid
from fastapi import UploadFile
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from src.app.utility.logger import logging
import supabase
import fitz  # PyMuPDF
from datetime import datetime

class DocumentProcessor:
    def __init__(self):
        # Initialize embedding model
        self.embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5",  # Better for enterprise documents
            encode_kwargs={"normalize_embeddings": True}
        )
        
        # Supabase setup
        self.supabase_client = supabase.create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
        
        # Initialize document structure detection
        self.structure_detector = AdaptiveStructureDetector()

    async def process_document(self, file: UploadFile, description: str = "", version: Optional[str] = None):
        """Process any document type with adaptive structure detection"""
        try:
            # 1. Save temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
                tmp.write(file.file.read())
                tmp_path = tmp.name
            
            # 2. Extract document metadata and version
            doc_metadata = self._extract_document_metadata(file.filename, description, version)
            
            # 3. Process document based on type
            document_id, content_items = await self._process_file_by_type(tmp_path, file.filename, doc_metadata)
            
            # 4. Create enhanced chunks with structure preservation
            chunks = self._create_intelligent_chunks(content_items)
            
            # 5. Generate embeddings and store in database
            await self._embed_and_store_chunks(document_id, chunks)
            
            # 6. Clean up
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

    async def _process_file_by_type(self, file_path, filename, metadata):
        """Process file based on type with universal structure detection"""
        suffix = os.path.splitext(filename)[1].lower()
        document_id = str(uuid.uuid4())
        
        # Create document record
        doc_record = {
            "id": document_id,
            "filename": metadata["filename"],
            "description": metadata["description"],
            "version": metadata["version"],
            "version_date": datetime.now().isoformat(),
            "is_current": True
        }
        
        # Check for superseded document
        superseded = await self._find_superseded_document(metadata["filename"], metadata["version"])
        if superseded:
            doc_record["supersedes_id"] = superseded
            # Mark old version as not current
            self.supabase_client.table("documents").update({"is_current": False}).eq("id", superseded).execute()
        
        # Insert document record
        self.supabase_client.table("documents").insert(doc_record).execute()
        
        # Process document content
        content_items = []
        
        # Universal document processor using PyMuPDF for better structure
        doc = fitz.open(file_path)
        
        for page_num, page in enumerate(doc):
            # Extract text with layout preservation
            text = page.get_text("dict")
            blocks = text["blocks"]
            
            # Process blocks to preserve layout
            for block in blocks:
                if "lines" in block:
                    block_text = ""
                    for line in block["lines"]:
                        for span in line["spans"]:
                            block_text += span["text"] + " "
                    
                    # Detect if this is a heading
                    is_heading, heading_level, heading_text = self.structure_detector.detect_heading(block_text,block)
                    
                    content_items.append({
                        "text": block_text.strip(),
                        "page_number": page_num + 1,
                        "is_heading": is_heading,
                        "heading_level": heading_level,
                        "block_type": "text",
                        "font_size": block.get("font_size", 0),
                        "position": block.get("bbox", [0,0,0,0])
                    })
        
        # Enrich with structure info
        enriched_items = self.structure_detector.process_document_structure(content_items)
        
        return document_id, enriched_items

    def _create_intelligent_chunks(self, content_items):
        """Create intelligent chunks that respect document structure"""
        chunks = []
        current_section = None
        current_subsection = None
        buffer = []
        buffer_size = 0
        max_chunk_size = 800
        
        for item in content_items:
            # Update section tracking
            if item.get("is_heading") and item.get("heading_level") == 1:
                current_section = item["text"]
                current_subsection = None
                
                # Flush buffer if not empty
                if buffer:
                    chunks.append(self._create_chunk(buffer, current_section, current_subsection))
                    buffer = []
                    buffer_size = 0
            
            # Update subsection tracking
            elif item.get("is_heading") and item.get("heading_level") == 2:
                current_subsection = item["text"]
                
                # Flush buffer if not empty
                if buffer:
                    chunks.append(self._create_chunk(buffer, current_section, current_subsection))
                    buffer = []
                    buffer_size = 0
            
            # Add text to buffer
            buffer.append(item)
            buffer_size += len(item["text"])
            
        
            # In _create_intelligent_chunks, when creating a chunk:
            if buffer_size >= max_chunk_size:
                chunks.append(self._create_chunk(buffer, current_section, current_subsection))
                # Keep the last 100 tokens for overlap
                overlap_size = min(100, len(buffer) // 2)
                buffer = buffer[-overlap_size:]
                buffer_size = sum(len(item["text"]) for item in buffer)
                    
        # Add final buffer if not empty
        if buffer:
            chunks.append(self._create_chunk(buffer, current_section, current_subsection))
        
        return chunks

    def _create_chunk(self, buffer_items, section, subsection):
        """Create a chunk from buffer items with metadata"""
        text = " ".join(item["text"] for item in buffer_items)
        page_numbers = sorted(set(item["page_number"] for item in buffer_items))
        
        return {
            "content": text,
            "section": section,
            "subsection": subsection,
            "page_number": page_numbers[0] if page_numbers else None,
            "page_range": f"{page_numbers[0]}-{page_numbers[-1]}" if len(page_numbers) > 1 else str(page_numbers[0]) if page_numbers else None
        }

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


class AdaptiveStructureDetector:
    """Flexible document structure detection for multiple document types"""
    
    def __init__(self):
        # Multiple patterns for different heading styles
        self.heading_patterns = [
            # Numbered headings (1. Introduction, 1.2 Methods)
            re.compile(r'^(\d+(\.\d+)*)[\s\.:\-]+(.+)$'),
            
            # Section headings (SECTION I, Article 2)
            re.compile(r'^(?:Section|Article|SECTION|ARTICLE)\s+([IVXLCDM\d]+)[\s\.:\-]+(.+)$'),
            
            # Lettered headings (A. Purpose, a. Scope, A.a Details, a.1 Info, B.4 Data)
            re.compile(r'^([A-Za-z])[\.\s]+(.+)$'),
            re.compile(r'^([A-Za-z])[\.\s]*([A-Za-z0-9]+)[\.\s]+(.+)$'),
            
            # Common headings (Abstract, Introduction, Conclusion)
            re.compile(r'^(Abstract|Introduction|Conclusion|Background|Methods|Results|Discussion)[\s:\.\-]*$', re.IGNORECASE)
        ]
    

    def detect_heading(self, text, block=None):
        """Detect if text is a heading and determine level using font information and text patterns"""
        # Check if empty
        if not text or len(text.strip()) == 0:
            return False, 0, ""
        
        text = text.strip()
        
        # FONT-BASED DETECTION - Primary method when block info is available
        if block and "lines" in block and len(block["lines"]) > 0:
            # Extract font information from the first span (usually consistent in a block)
            spans = block["lines"][0]["spans"] if len(block["lines"][0]["spans"]) > 0 else None
            
            if spans:
                span = spans[0]
                font_size = span.get("size", 0)
                font_flags = span.get("flags", 0)
                is_bold = (font_flags & 2) != 0  # Check if bold bit is set (2 is bold flag)
                
                # Initialize document stats for adaptive thresholds on first call
                if not hasattr(self, "doc_stats"):
                    self.doc_stats = {
                        "sizes": [font_size],
                        "mean_size": font_size,
                        "max_size": font_size,
                        "count": 1
                    }
                else:
                    # Update document font statistics
                    self.doc_stats["sizes"].append(font_size)
                    self.doc_stats["count"] += 1
                    self.doc_stats["mean_size"] = sum(self.doc_stats["sizes"]) / len(self.doc_stats["sizes"])
                    self.doc_stats["max_size"] = max(self.doc_stats["max_size"], font_size)
                
                # Calculate adaptive thresholds based on document statistics
                if self.doc_stats["count"] > 5:  # Wait until we have enough samples
                    heading1_threshold = self.doc_stats["mean_size"] * 1.3
                    heading2_threshold = self.doc_stats["mean_size"] * 1.1
                    
                    # Determine if heading based on font properties
                    if font_size > heading1_threshold or (font_size > self.doc_stats["mean_size"] and is_bold):
                        return True, 1, text  # Main heading
                    elif font_size > heading2_threshold or is_bold:
                        return True, 2, text  # Subheading
        
        # PATTERN-BASED DETECTION - Fallback method
        # Check all caps (likely a heading)
        if text.isupper() and len(text) < 100:
            return True, 1, text
        
        # Check patterns
        for pattern in self.heading_patterns:
            match = pattern.match(text)
            if match:
                groups = match.groups()
                # Determine heading level based on pattern and content
                if "." in text and text[0].isdigit():
                    # Numbered heading, level based on number of dots
                    dots = text.split()[0].count(".")
                    return True, dots + 1, text
                elif text.startswith(("Section", "SECTION", "Article")):
                    return True, 1, text
                elif text[0].isalpha() and text[1:2] == "." and text[0].isupper():
                    return True, 2, text
                else:
                    return True, 1, text
        
        # Additional heuristics - short phrases ending with colon are often headings
        if len(text) < 80 and text.endswith(":") and text.count(" ") < 8:
            return True, 2, text
        
        # Not a heading
        return False, 0, text
  



    def _clean_heading_text(self, text):
        """Extract only the heading part from text"""
        # Try to match common heading patterns
        heading_match = re.match(r'^(\d+(\.\d+)*\s+[A-Za-z][^\n\.]{0,50})', text)
        if heading_match:
            return heading_match.group(1).strip()
            
        # Otherwise take just the first line/sentence
        return text.split('\n')[0].strip()[:50]
    

    def process_document_structure(self, content_items):
        """Process document to extract structure"""
        # Tracking section and subsection
        current_section = None
        current_subsection = None
        
        # Process items 
        enriched_items = []
        for item in content_items:
            # If heading, update section tracking
            if item.get("is_heading"):
                if item.get("heading_level") == 1:
                    current_section = item["text"]
                    current_subsection = None
                elif item.get("heading_level") == 2:
                    current_subsection = item["text"]
            
            # Enrich with current section context
            item["section"] = current_section
            item["subsection"] = current_subsection
            enriched_items.append(item)
        
        return enriched_items