from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parent / "src"))

from study_assistant.config import settings
from study_assistant.documents import UploadedMaterial, load_material, split_documents
from study_assistant.rag import answer_question, build_vectorstore, index_chunks
from study_assistant.study_tools import generate_study_tool


st.set_page_config(page_title="AI Study Assistant", layout="wide")


@st.cache_resource(show_spinner=False)
def get_vectorstore():
    return build_vectorstore(settings)


def render_sources(sources: list[dict[str, str]]) -> None:
    if not sources:
        return
    st.subheader("Sources")
    for source in sources:
        st.caption(f"{source['marker']} {source['source']} - {source['location']}")


st.title("AI Study Assistant")

if not settings.openai_api_key:
    st.error("Add OPENAI_API_KEY to your environment or .env file before using the assistant.")
    st.stop()

vectorstore = get_vectorstore()

with st.sidebar:
    st.header("Materials")
    uploads = st.file_uploader(
        "Upload PDFs, Word docs, text, or Markdown",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    if st.button("Index Materials", type="primary", disabled=not uploads):
        total_chunks = 0
        with st.spinner("Extracting text and building embeddings..."):
            for upload in uploads or []:
                material = UploadedMaterial(filename=upload.name, content=upload.getvalue())
                docs = load_material(material)
                chunks = split_documents(
                    docs,
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap,
                )
                total_chunks += index_chunks(vectorstore, chunks)
        st.success(f"Indexed {total_chunks} chunks.")

    st.divider()
    st.header("Settings")
    st.caption(f"Chat model: {settings.chat_model}")
    st.caption(f"Embedding model: {settings.embedding_model}")
    st.caption(f"Top-k retrieval: {settings.retrieval_k}")

tab_ask, tab_summary, tab_flashcards, tab_quiz = st.tabs(
    ["Ask", "Summary", "Flashcards", "Quiz"]
)

with tab_ask:
    question = st.text_area("Question", placeholder="What caused the Civil War?", height=120)
    if st.button("Answer", disabled=not question.strip()):
        with st.spinner("Retrieving relevant notes and writing an answer..."):
            answer, sources = answer_question(settings, vectorstore, question.strip())
        st.markdown(answer)
        render_sources(sources)

with tab_summary:
    topic = st.text_input("Summary topic", placeholder="Chapter 12 or photosynthesis")
    if st.button("Generate Summary", disabled=not topic.strip()):
        with st.spinner("Generating summary..."):
            output, sources = generate_study_tool(settings, vectorstore, "summary", topic.strip())
        st.markdown(output)
        render_sources(sources)

with tab_flashcards:
    flashcard_topic = st.text_input("Flashcard topic", placeholder="Key terms from Reconstruction")
    if st.button("Create Flashcards", disabled=not flashcard_topic.strip()):
        with st.spinner("Creating flashcards..."):
            output, sources = generate_study_tool(settings, vectorstore, "flashcards", flashcard_topic.strip())
        st.markdown(output)
        render_sources(sources)

with tab_quiz:
    quiz_topic = st.text_input("Quiz topic", placeholder="AP Biology cell respiration")
    if st.button("Create Quiz", disabled=not quiz_topic.strip()):
        with st.spinner("Creating quiz..."):
            output, sources = generate_study_tool(settings, vectorstore, "quiz", quiz_topic.strip())
        st.markdown(output)
        render_sources(sources)
