import streamlit as st
import requests
import os
import json
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Enterprise RAG System", layout="wide")
st.title("Enterprise RAG System")

with st.sidebar:
    st.header("Configuration")
    API_URL = st.text_input("API URL", API_URL)
    st.divider()
    st.header("Navigation")
    page = st.radio("Select Page", ["Document Management", "Query System"])

if page == "Document Management":
    st.header("Document Management")
    
    st.subheader("Ingest Document")
    with st.form("ingest_form"):
        file = st.file_uploader("Upload PDF/DOCX/TXT", type=["pdf", "docx", "txt"])
        col1, col2 = st.columns([2, 1])
        with col1:
            desc = st.text_input("Document description")
        with col2:
            version = st.text_input("Version (optional)", placeholder="e.g., v1.2")
        
        force_new = st.checkbox("Force as new document (don't supersede previous version)")
        submit_button = st.form_submit_button("Ingest Document")
        
        if submit_button and file:
            files = {"file": (file.name, file.getvalue(), file.type)}
            data = {
                "description": desc,
                "force_new_version": str(force_new)
            }
            if version:
                data["version"] = version
                
            with st.spinner("Ingesting document..."):
                try:
                    r = requests.post(f"{API_URL}/ingest", files=files, data=data, timeout=180)
                    result = r.json()
                    st.success(f"Document ingested successfully!")
                    st.json(result)
                except Exception as e:
                    st.error(f"Error ingesting document: {str(e)}")
    
    st.divider()
    
    st.subheader("Document Versions")
    if st.button("Refresh Document List"):
        try:
            r = requests.get(f"{API_URL}/documents")
            docs = r.json()
            st.dataframe(docs)
        except Exception as e:
            st.error(f"Error fetching documents: {str(e)}")

elif page == "Query System":
    st.header("Query Document Repository")
    
    query_col1, query_col2 = st.columns([3, 1])
    with query_col1:
        query = st.text_input("Enter your query", key="query_input")
    with query_col2:
        k = st.slider("Results to show", min_value=1, max_value=20, value=5, key="topk_slider")
    
    options_col1, options_col2, options_col3, options_col4 = st.columns([1, 1, 1, 1])
    with options_col1:
        synthesize = st.checkbox("Generate LLM answer", value=True, key="synth_checkbox")
    with options_col2:
        search_type = st.selectbox("Search Method", ["hybrid", "semantic", "exact"], key="search_type")
    with options_col3:
        exact_match_bonus = st.slider("Exact Match Bonus", min_value=0.0, max_value=1.0, value=0.1, step=0.01, key="exact_match_bonus")
    with options_col4:
        search_btn = st.button("Search", use_container_width=True, key="search_btn")
    
    if search_btn and query:
        payload = {
            "query": query, 
            "k": k, 
            "synthesize": synthesize,
            "search_type": search_type,
            "exact_match_bonus": exact_match_bonus
        }
        
        with st.spinner("Searching..."):
            try:
                r = requests.post(f"{API_URL}/query", json=payload, timeout=120)
                data = r.json()
                
                if synthesize and "answer" in data:
                    st.markdown("### Answer")
                    st.write(data["answer"])
                
                st.markdown("### Relevant Documents")
                for m in data.get("matches", []):
                    meta = m.get("metadata", {})
                    with st.expander(f"{meta.get('filename','')} - {meta.get('section', 'Section')}"):
                        st.code(m.get("text", ""))
                        st.caption(f"Source: {meta.get('citation', 'Unknown source')}")
            except Exception as e:
                st.error(f"Error processing query: {str(e)}")