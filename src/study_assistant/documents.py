from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


@dataclass(frozen=True)
class UploadedMaterial:
    filename: str
    content: bytes

    @property
    def source_id(self) -> str:
        digest = hashlib.sha256(self.content).hexdigest()[:16]
        stem = sanitize_name(Path(self.filename).stem)
        return f"{stem}-{digest}"


def sanitize_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-").lower()
    return cleaned or "material"


def load_material(material: UploadedMaterial) -> list[Document]:
    suffix = Path(material.filename).suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(material)
    if suffix == ".docx":
        return _load_docx(material)
    if suffix in {".txt", ".md"}:
        return _load_text(material)
    raise ValueError(f"Unsupported file type: {suffix or material.filename}")


def split_documents(
    docs: list[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk"] = idx + 1
    return chunks


def stable_chunk_ids(chunks: list[Document]) -> list[str]:
    ids: list[str] = []
    for chunk in chunks:
        source_id = chunk.metadata["source_id"]
        page = chunk.metadata.get("page", "na")
        index = chunk.metadata.get("chunk", "na")
        body_hash = hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest()[:12]
        ids.append(f"{source_id}:p{page}:c{index}:{body_hash}")
    return ids


def _base_metadata(material: UploadedMaterial, page: int | None = None) -> dict[str, str | int]:
    metadata: dict[str, str | int] = {
        "source": material.filename,
        "source_id": material.source_id,
    }
    if page is not None:
        metadata["page"] = page
    return metadata


def _load_pdf(material: UploadedMaterial) -> list[Document]:
    reader = PdfReader(BytesIO(material.content))
    docs: list[Document] = []
    for page_index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(Document(page_content=text, metadata=_base_metadata(material, page_index)))
    return docs


def _load_docx(material: UploadedMaterial) -> list[Document]:
    stream: BinaryIO = BytesIO(material.content)
    doc = DocxDocument(stream)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    text = "\n\n".join(paragraphs)
    return [Document(page_content=text, metadata=_base_metadata(material))] if text else []


def _load_text(material: UploadedMaterial) -> list[Document]:
    text = material.content.decode("utf-8", errors="ignore")
    return [Document(page_content=text, metadata=_base_metadata(material))] if text.strip() else []
