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
query = st.text_input("Ask a question or search by filename/description keywords")
k = st.slider("Top-K", min_value=1, max_value=10, value=5)
synthesize = st.checkbox("Generate LLM answer", value=True)
if st.button("Search", use_container_width=True) and query:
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