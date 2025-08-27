import streamlit as st
import requests
import os
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8000")


st.set_page_config(page_title="RAG Prototype", layout="wide")
st.title("RAG Prototype")

with st.sidebar:
    st.header("Server")
    API_URL = st.text_input("FastAPI URL", API_URL)



st.subheader("Ingest Document")
file = st.file_uploader("Upload PDF/DOCX/TXT", type=["pdf", "docx", "txt"])
col1, col2 = st.columns([3, 1])
with col1:
    desc = st.text_input("Give a short description about the document (optional)")
with col2:
    st.write("\n")
    if st.button("Ingest", use_container_width=True, disabled=not file):
        files = {"file": (file.name, file.getvalue(), file.type)}
        data = {"description": desc}
        r = requests.post(f"{API_URL}/ingest", files=files, data=data, timeout=120)
        st.success(r.json())

st.markdown("---")



st.subheader("Query")
query_col1, query_col2 = st.columns([4, 1])
with query_col1:
    query = st.text_input("Ask a question or search by filename/description keywords", key="query_input")
with query_col2:
    k = st.slider("Top-K", min_value=1, max_value=10, value=5, key="topk_slider")

options_col1, options_col2, options_col3 = st.columns([2, 1, 2])
with options_col2:
    synthesize = st.checkbox("Generate LLM answer", value=True, key="synth_checkbox")
    search_btn = st.button("Search", use_container_width=True, key="search_btn")

if search_btn and query:
    payload = {"query": query, "k": k, "synthesize": synthesize}
    r = requests.post(f"{API_URL}/query", json=payload, timeout=120)
    data = r.json()

    if synthesize and "answer" in data:
        st.markdown("### Answer")
        st.write(data["answer"])

    st.markdown("### Matches")
    for m in data.get("matches", []):
        meta = m.get("metadata", {})
        cite = f"**{meta.get('filename','?')}**"
        if meta.get("page_number"):
            cite += f" — p.{meta['page_number']}"
        cite += f" — chunk {meta.get('chunk_index','?')}"
        if meta.get("description"):
            cite += f" — _{meta['description']}_"
        st.markdown(cite)
        st.code(m.get("text", ""))

# to_run: streamlit run src/frontend/streamlit_app.py 