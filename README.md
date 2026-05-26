# Enterprise Document RAG System

A production-ready Retrieval-Augmented Generation (RAG) application for enterprise document management. Upload documents, store them in a vector database, and query them using natural language with AI-powered synthesis and proper citations.

## 🚀 Features

### Document Ingestion
- **Multi-format Support**: Upload PDF, DOCX, and TXT files
- **Intelligent Parsing**: Uses Unstructured.io with `hi_res` strategy for accurate document parsing
- **Strategic Chunking**: Hierarchical chunking based on document structure (titles, headers, sections)
- **Table Preservation**: Tables are preserved as complete units for accurate retrieval
- **Version Control**: Automatic document versioning with supersede tracking
- **Metadata Extraction**: Extracts section, subsection, and page information for context

### Search & Retrieval
- **Hybrid Search**: Combines exact text search (PostgreSQL full-text) with semantic search (vector embeddings)
- **Smart Ranking**: Boosts results found by both methods for better relevance
- **Version Precedence**: Prioritizes current document versions over outdated ones
- **Configurable Thresholds**: Adjustable similarity thresholds and result limits

### AI-Powered Synthesis
- **LLM Integration**: Uses BAML for structured LLM orchestration with Gemini 2.5 Flash
- **Citation Generation**: Wikipedia-style numbered citations with source tracking
- **Structured Output**: Type-safe responses with proper JSON schema validation
- **Fallback Handling**: Graceful degradation on LLM errors

### Compliance & Auditability
- **Full Citations**: Every answer includes source document, page number, and section
- **Metadata Tracking**: Version information, relevance scores, and document lineage
- **Audit Trail**: Complete history of document versions and changes

## 🏗️ Architecture

### Tech Stack
- **Backend**: FastAPI with async support
- **Frontend**: Streamlit for intuitive UI
- **Vector Database**: PostgreSQL with pgvector extension via Supabase
- **Embeddings**: HuggingFace (BAAI/bge-small-en-v1.5)
- **Document Parsing**: Unstructured.io
- **LLM Orchestration**: BAML (BoundaryML)
- **LLM Provider**: Google Gemini 2.5 Flash
- **Text Splitting**: LangChain TokenTextSplitter

### Project Structure
```
rag_prototype/
├── src/
│   ├── app/
│   │   ├── main.py                 # FastAPI application entry point
│   │   ├── pipelines/
│   │   │   ├── ingest.py           # Document ingestion pipeline
│   │   │   └── retrival.py         # Search and retrieval pipeline
│   │   └── utility/
│   │       ├── logger.py            # Logging configuration
│   │       ├── exceptions.py       # Custom exceptions
│   │       └── llm.py              # LLM client configuration
│   ├── frontend/
│   │   └── streamlit_app.py        # Streamlit UI
│   └── baml_client/                # Auto-generated BAML client code
├── baml_src/
│   ├── rag.baml                    # RAG-specific BAML functions
│   ├── clients.baml                # LLM client configurations
│   └── generators.baml             # BAML generator configs
├── pyproject.toml                  # Project dependencies
├── requirements.txt                # Full dependency list
└── .env                            # Environment variables (not committed)
```

### Database Schema
- **documents**: Stores document metadata (filename, version, description, upload_date, is_current, supersedes_id)
- **document_chunks**: Stores text chunks with embeddings, page numbers, section hierarchy

## 📋 Prerequisites

- Python 3.8+
- PostgreSQL with pgvector extension (via Supabase)
- Gemini API key
- Supabase project with pgvector enabled

## 🔧 Setup

### 1. Clone the Repository
```bash
git clone https://github.com/vikas-jaikisan/rag.git
cd rag_prototype
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the project root:
```env
# Supabase Configuration
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_anon_key

# LLM Configuration
GEMINI_API_KEY=your_gemini_api_key
OPENAI_API_KEY=your_openai_api_key  # Required for BAML fallback clients

# API Configuration
API_URL=http://localhost:8000
```

### 5. Database Setup
Ensure your Supabase database has the following tables and functions:

**Table: documents**
```sql
CREATE TABLE documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    filename TEXT NOT NULL,
    description TEXT,
    version TEXT,
    version_date TIMESTAMP WITH TIME ZONE,
    is_current BOOLEAN DEFAULT true,
    supersedes_id UUID REFERENCES documents(id),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);
```

**Table: document_chunks**
```sql
CREATE TABLE document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER,
    page_number INTEGER,
    section TEXT,
    subsection TEXT,
    content TEXT NOT NULL,
    embedding vector(384),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);
```

**Function: match_documents (Semantic Search)**
```sql
CREATE OR REPLACE FUNCTION match_documents(
    query_embedding vector(384),
    match_threshold float DEFAULT 0.25,
    match_count int DEFAULT 10
)
RETURNS TABLE (
    id UUID,
    document_id UUID,
    chunk_index INTEGER,
    page_number INTEGER,
    section TEXT,
    subsection TEXT,
    content TEXT,
    similarity float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        dc.id,
        dc.document_id,
        dc.chunk_index,
        dc.page_number,
        dc.section,
        dc.subsection,
        dc.content,
        1 - (dc.embedding <=> query_embedding) as similarity
    FROM document_chunks dc
    WHERE 1 - (dc.embedding <=> query_embedding) > match_threshold
    ORDER BY dc.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
```

**Function: search_document_chunks_improved (Exact Search)**
```sql
CREATE OR REPLACE FUNCTION search_document_chunks_improved(
    query_text TEXT,
    match_count int DEFAULT 10
)
RETURNS TABLE (
    id UUID,
    document_id UUID,
    chunk_index INTEGER,
    page_number INTEGER,
    section TEXT,
    subsection TEXT,
    content TEXT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        dc.id,
        dc.document_id,
        dc.chunk_index,
        dc.page_number,
        dc.section,
        dc.subsection,
        dc.content
    FROM document_chunks dc
    WHERE dc.content ILIKE '%' || query_text || '%'
    LIMIT match_count;
END;
$$;
```

### 6. Generate BAML Client Code
```bash
baml generate
```

## 🚀 Running the Application

### Start the FastAPI Backend
```bash
uvicorn src.app.main:app --reload --host 0.0.0.0 --port 8000
```

### Start the Streamlit Frontend
```bash
streamlit run src/frontend/streamlit_app.py
```

## 📖 Usage

### Document Upload
1. Navigate to the Streamlit UI (default: http://localhost:8501)
2. Upload a PDF, DOCX, or TXT file
3. Add an optional description
4. Specify a version (optional, auto-generated if not provided)
5. Check "Force as new document" to create a new document instead of superseding
6. Click "Ingest Document"

### Query Documents
1. Enter your query in the search box
2. Adjust the number of results to show (1-20)
3. Toggle "Generate LLM answer" for AI-synthesized responses
4. Select search method:
   - **Hybrid**: Combines exact and semantic search (recommended)
   - **Semantic**: Vector similarity search only
   - **Exact**: Full-text search only
5. Adjust exact match bonus for hybrid search
6. Click "Search"

### API Endpoints

#### Upload Document
```bash
POST /upload
Content-Type: multipart/form-data

Parameters:
- file: Document file (PDF/DOCX/TXT)
- description: Document description (optional)
- version: Version string (optional)
- force_new_version: Boolean to force new document (optional)
```

#### Search Documents
```bash
POST /search
Content-Type: application/json

{
  "query": "your search query",
  "limit": 5,
  "min_similarity": 0.15,
  "synthesize": true
}
```

## 🔍 How It Works

### Ingestion Pipeline
1. **File Upload**: Document is uploaded via FastAPI
2. **Metadata Extraction**: Extracts filename, version, description
3. **Version Handling**: Checks for existing versions and marks them as superseded
4. **Document Parsing**: Uses Unstructured.io with `hi_res` strategy
5. **Strategic Chunking**:
   - Identifies document hierarchy (titles, headers, sections)
   - Groups text under appropriate sections
   - Preserves tables as complete units
   - Splits text using TokenTextSplitter (512 tokens, 100 overlap)
6. **Embedding Generation**: Generates embeddings using BAAI/bge-small-en-v1.5
7. **Storage**: Stores chunks with embeddings in PostgreSQL/pgvector

### Retrieval Pipeline
1. **Query Processing**: User query is received
2. **Dual Search**:
   - **Exact Search**: PostgreSQL full-text search for keyword matches
   - **Semantic Search**: Vector similarity search using embeddings
3. **Result Combination**: Merges and ranks results with score boosting
4. **Version Filtering**: Prioritizes current document versions
5. **Result Formatting**: Adds citations and metadata
6. **LLM Synthesis** (optional):
   - Context is formatted with citations
   - BAML calls Gemini with structured prompt
   - Returns synthesized answer with numbered citations
   - Fallback to raw results on error

## 🧪 Testing

### Test Document Upload
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@test.pdf" \
  -F "description=Test document" \
  -F "version=v1.0"
```

### Test Search
```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "what is the main topic?",
    "limit": 5,
    "min_similarity": 0.15,
    "synthesize": true
  }'
```

## 🛠️ Development

### Adding New LLM Clients
Edit `baml_src/clients.baml` to add new LLM providers:
```baml
client<llm> CustomProvider {
  provider openai  # or anthropic, google-ai, etc.
  options {
    model "model-name"
    api_key env.API_KEY
  }
}
```

### Modifying Chunking Strategy
Edit `src/app/pipelines/ingest.py` in the `_chunk_elements_by_strategy` method to customize chunking behavior.

### Adjusting Search Parameters
Modify default values in `src/app/pipelines/retrival.py`:
- `min_similarity`: Vector similarity threshold (default: 0.25)
- `limit`: Number of results (default: 5)

## 📝 Environment Variables Reference

| Variable | Required | Description |
|----------|----------|-------------|
| `SUPABASE_URL` | Yes | Supabase project URL |
| `SUPABASE_KEY` | Yes | Supabase anon/public API key |
| `GEMINI_API_KEY` | Yes | Google Gemini API key for LLM |
| `OPENAI_API_KEY` | Yes | OpenAI API key (for BAML fallback) |
| `API_URL` | No | Backend API URL (default: http://localhost:8000) |

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is proprietary software for Jai Kisan.

## 👥 Authors

- Vikas Sahu (vikas.sahu@jai-kisan.com)

## 🆘 Troubleshooting

### BAML Generation Fails
- Ensure all API keys are set in `.env`
- Run `baml generate` after modifying `.baml` files

### Supabase Connection Errors
- Verify `SUPABASE_URL` and `SUPABASE_KEY` are correct
- Check that pgvector extension is enabled in Supabase
- Ensure database tables and functions are created

### Embedding Errors
- Ensure `sentence-transformers` is installed
- Check internet connection for first-time model download
- Verify HuggingFace model access

### LLM Synthesis Fails
- Verify `GEMINI_API_KEY` is valid
- Check API quota limits
- Enable fallback mode in BAML configuration
