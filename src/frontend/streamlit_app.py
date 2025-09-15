import streamlit as st
import requests
import os
import json
from dotenv import load_dotenv
import pandas as pd

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Enterprise RAG System", layout="wide")
st.title("RAG System")

# Minimal UI: Single page for upload and query
st.header("Document Upload & Query")

# Document upload form
with st.form("ingest_form"):
    file = st.file_uploader("Upload PDF/DOCX/TXT", type=["pdf", "docx", "txt"])
    desc = st.text_input("Document description")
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
                r = requests.post(f"{API_URL}/upload", files=files, data=data, timeout=180)
                result = r.json()
                st.success(f"Document ingested successfully!")
                st.json(result)
            except Exception as e:
                st.error(f"Error ingesting document: {str(e)}")

st.divider()
st.header("Query Document Repository")
query = st.text_input("Enter your query")
k = st.slider("Results to show", min_value=1, max_value=20, value=5)
synthesize = st.checkbox("Generate LLM answer", value=True)
search_type = st.selectbox("Search Method", ["hybrid", "semantic", "exact"])
exact_match_bonus = st.slider("Exact Match Bonus", min_value=0.0, max_value=1.0, value=0.1, step=0.01)
search_btn = st.button("Search", use_container_width=True)

if search_btn and query:
    payload = {
        "query": query,
        "limit": k,
        "min_similarity": 0.15,
        "synthesize": synthesize,
        "search_type": search_type,
        "exact_match_bonus": exact_match_bonus
    }
    with st.spinner("Searching..."):
        try:
            r = requests.post(f"{API_URL}/search", json=payload, timeout=120)
            data = r.json()
            
            # Handle the nested response structure from the API
            response_data = data.get("matches", {})
            llm_answer = response_data.get("answer")
            citations = response_data.get("citations", [])
            matches = response_data.get("matches", [])

            # --- Display Synthesized Answer and Sources ---
            st.markdown("## Synthesized Answer")
            if synthesize and llm_answer:
                # Display the markdown answer from the LLM
                st.markdown(llm_answer, unsafe_allow_html=True)
                
                # Display the numbered list of sources
                if citations:
                    st.markdown("### Sources")
                    # Sort citations by number for a clean, ordered list
                    sorted_citations = sorted(citations, key=lambda x: x.get('citation_number', 0))
                    for c in sorted_citations:
                        st.markdown(f"**[{c.get('citation_number')}]**: {c.get('source_filename')}, Page {c.get('page_number')}")
            else:
                st.info("No LLM answer was generated for this query.")

            st.markdown("---")

            # --- Display Raw Matched Chunks ---
            st.markdown("## Retrieved Documents")
            if matches:
                ref_rows = []
                for m in matches:
                    meta = m.get("metadata", {})
                    ref_rows.append({
                        "Document": meta.get("filename", ""),
                        "Section": meta.get("section", ""),
                        "Subsection": meta.get("subsection", ""),
                        "Page": meta.get("page_number", ""),
                        "Version": meta.get("version", ""),
                        "Citation": meta.get("citation", ""),
                        "Relevance": meta.get("relevance", ""),
                        "Text": m.get("text", "")
                    })
                df = pd.DataFrame(ref_rows)
                st.dataframe(df, use_container_width=True)
            else:
                st.info("No references found for this query.")
        except Exception as e:
            st.error(f"Error processing query: {str(e)}")

st.caption("All answers and matches include citations and metadata for compliance and auditability.")