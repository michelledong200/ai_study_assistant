from __future__ import annotations

from collections import OrderedDict

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from study_assistant.config import Settings
from study_assistant.documents import stable_chunk_ids


ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an AI study assistant. Answer only from the provided course material. "
            "If the answer is not in the material, say you do not have enough information. "
            "Be clear, concise, and useful for a student. Include citation markers like [1] "
            "when using a source.",
        ),
        (
            "human",
            "Question:\n{question}\n\nRetrieved course material:\n{context}\n\nAnswer with citations:",
        ),
    ]
)


def build_vectorstore(settings: Settings) -> Chroma:
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
        persist_directory=settings.chroma_dir,
    )


def index_chunks(vectorstore: Chroma, chunks: list[Document]) -> int:
    if not chunks:
        return 0
    ids = stable_chunk_ids(chunks)
    try:
        vectorstore.delete(ids=ids)
    except Exception:
        pass
    vectorstore.add_documents(chunks, ids=ids)
    return len(chunks)


def retrieve(vectorstore: Chroma, question: str, k: int) -> list[Document]:
    return vectorstore.similarity_search(question, k=k)


def answer_question(settings: Settings, vectorstore: Chroma, question: str) -> tuple[str, list[dict[str, str]]]:
    docs = retrieve(vectorstore, question, settings.retrieval_k)
    context, sources = format_context(docs)
    llm = ChatOpenAI(model=settings.chat_model, api_key=settings.openai_api_key, temperature=0.2)
    response = llm.invoke(ANSWER_PROMPT.format_messages(question=question, context=context))
    return str(response.content), sources


def format_context(docs: list[Document]) -> tuple[str, list[dict[str, str]]]:
    blocks: list[str] = []
    sources_by_key: OrderedDict[str, dict[str, str]] = OrderedDict()
    for idx, doc in enumerate(docs, start=1):
        source = str(doc.metadata.get("source", "Unknown source"))
        page = doc.metadata.get("page")
        chunk = doc.metadata.get("chunk")
        location = f"page {page}" if page else f"chunk {chunk}" if chunk else "source"
        key = f"{source}:{location}"
        citation = sources_by_key.setdefault(
            key,
            {
                "marker": f"[{len(sources_by_key) + 1}]",
                "source": source,
                "location": location,
            },
        )
        blocks.append(f"{citation['marker']} {source}, {location}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks), list(sources_by_key.values())
