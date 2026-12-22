from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Backend.ingest import INDEX_DIR, build_index
from Backend.rag_service import answer_question, clear_vector_store_cache

DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_PDF = DATA_DIR / "FITO6_SOP_Drafts.pdf"

st.set_page_config(page_title="FITO6 SOP Assistant", page_icon="📘", layout="centered")
st.title("📘 FITO6 SOP Assistant")
st.caption("Ask a question and get an answer grounded in the SOP, with page references.")

with st.sidebar:
    st.header("SOP document")
    st.write("Upload the SOP PDF, then build or refresh its FAISS search index.")
    uploaded_pdf = st.file_uploader("Choose an SOP PDF", type=["pdf"])

    if st.button("Build / refresh search index", type="primary", use_container_width=True):
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            if uploaded_pdf is not None:
                pdf_path = DATA_DIR / "FITO6_SOP_Drafts.pdf"
                pdf_path.write_bytes(uploaded_pdf.getvalue())
            elif DEFAULT_PDF.is_file():
                pdf_path = DEFAULT_PDF
            else:
                st.error("Upload the SOP PDF first.")
                st.stop()

            with st.spinner("Reading the PDF and building the FAISS index…"):
                chunk_count = build_index(pdf_path)
                clear_vector_store_cache()
            st.success(f"Index ready: {chunk_count} text sections.")
        except Exception as exc:
            st.error(f"Could not build the index: {exc}")

    st.divider()
    st.caption("Answers use the OpenAI API. Keep your API key private in the project-root .env file.")

index_ready = (INDEX_DIR / "index.faiss").is_file()
if not index_ready:
    st.info("Start here: upload the FITO6 SOP PDF in the sidebar and build the index.")
else:
    with st.form("sop_question_form"):
        question = st.text_area(
            "Your question",
            placeholder="For example: What steps does the SOP require before a process starts?",
            height=100,
        )
        submitted = st.form_submit_button("Ask the SOP", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Please type a question first.")
        else:
            try:
                with st.spinner("Searching the SOP and preparing an answer…"):
                    answer, sources = answer_question(question)
                st.subheader("Answer")
                st.markdown(answer)
                if sources:
                    st.subheader("SOP pages used")
                    st.write(", ".join(f"Page {item['page']}" for item in sources))
            except FileNotFoundError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not prepare an answer: {exc}")
