# AI Study Assistant

Upload class materials and ask questions about them with citation-aware answers. The app also generates summaries, flashcards, and practice quizzes from retrieved document chunks.

## Features

- Upload PDF, DOCX, TXT, or Markdown files.
- Extract and chunk document text.
- Embed chunks with OpenAI embeddings.
- Store vectors locally in ChromaDB.
- Ask questions with RAG and source citations.
- Generate study summaries, flashcards, and multiple-choice quizzes.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your OpenAI API key to `.env`:

```bash
OPENAI_API_KEY=your_key_here
```

Run the app:

```bash
streamlit run app.py
```

## Architecture

```text
Uploaded files
  -> text extraction
  -> chunking
  -> OpenAI embeddings
  -> ChromaDB
  -> similarity retrieval
  -> OpenAI chat model
  -> answer + citations
```

## Suggested Resume Bullet

Built an AI-powered Study Assistant using OpenAI embeddings, LangChain, and ChromaDB that enables citation-aware question answering, automatic flashcard creation, and quiz generation from uploaded course materials.

## Next Improvements

- Add user accounts and per-class collections.
- Track quiz performance by topic.
- Generate adaptive review questions from missed concepts.
- Add FastAPI backend and React frontend for a production-style architecture.
