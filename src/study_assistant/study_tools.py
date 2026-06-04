from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from study_assistant.config import Settings
from study_assistant.rag import format_context, retrieve


TOOL_PROMPTS = {
    "summary": "Create a focused study summary in 8-12 bullet points. Include citation markers.",
    "flashcards": (
        "Create 12 flashcards from the material. Format each as:\n"
        "Front: ...\nBack: ...\nSource: [n]"
    ),
    "quiz": (
        "Create 10 multiple-choice practice questions. Each question needs four answer choices, "
        "the correct answer, a short explanation, and a citation marker."
    ),
}


STUDY_TOOL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You generate study materials from retrieved course content. Use only the provided material. "
            "If there is not enough context, say what material is missing.",
        ),
        (
            "human",
            "Task:\n{instruction}\n\nTopic or request:\n{request}\n\nRetrieved course material:\n{context}",
        ),
    ]
)


def generate_study_tool(settings: Settings, vectorstore, mode: str, request: str) -> tuple[str, list[dict[str, str]]]:
    docs = retrieve(vectorstore, request, settings.retrieval_k)
    context, sources = format_context(docs)
    instruction = TOOL_PROMPTS[mode]
    llm = ChatOpenAI(model=settings.chat_model, api_key=settings.openai_api_key, temperature=0.3)
    response = llm.invoke(
        STUDY_TOOL_PROMPT.format_messages(
            instruction=instruction,
            request=request,
            context=context,
        )
    )
    return str(response.content), sources
