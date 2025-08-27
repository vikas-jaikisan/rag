# RAG Prototype

A simple RAG (Retrieval-Augmented Generation) application that allows users to upload documents, store them in a vector database, and query them using natural language.

## Features

- **Document Ingestion**: Upload PDF, DOCX, and TXT files
- **Vector Storage**: Store document chunks with embeddings in PostgreSQL
- **Semantic Search**: Find relevant document chunks based on queries
- **Answer Generation**: Generate answers using LLM based on retrieved context

## Prerequisites

- Python 3.8+
- PostgreSQL with pgvector extension
- Gemini API key

## Setup

1. Clone the repository
2. Create and activate a virtual environment:
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install the package:
   ```
   pip install -e .
   ```
4. Create a `.env` file with your configuration:
   ```
   # Database connection
   PG_URI=postgresql+psycopg2://postgres:postgres@localhost:5432/ragdb
   COLLECTION_NAME=company_docs
   
   # API URL for frontend
   API_URL=http://localhost:8000
   
   # LLM API Keys
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
   
5. Ensure PostgreSQL is running and the database exists:
   ```
   createdb ragdb  # If needed
   ```

## Running the Application

1. Start the backend server:
   ```
   uvicorn src.app.main:app --reload
   ```

2. Start the Streamlit frontend:
   ```
   streamlit run src/frontend/streamlit_app.py
   ```

3. Open your browser at http://localhost:8501

## Usage

1. Upload documents using the "Ingest Document" section
2. Enter questions in the "Query" section
3. View answers and relevant document chunks

## Project Structure

- `src/app/main.py`: FastAPI application
- `src/app/pipelines/`: Core RAG functionality
  - `ingest.py`: Document processing and storage
  - `retrival.py`: Document retrieval and answer generation
- `src/app/utility/`: Utilities
  - `llm.py`: LLM configuration
- `src/frontend/`: Streamlit user interface
