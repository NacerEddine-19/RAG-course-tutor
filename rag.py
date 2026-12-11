"""
rag.py - the whole RAG pipeline in one file.

PDFs -> text (with OCR fallback) -> chunks -> embeddings -> ChromaDB -> retrieve -> LLM answer
"""
import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()  # reads LLM_API_KEY, LLM_BASE_URL, LLM_MODEL from the .env file

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
COURSES_DIR = Path("courses")        # courses/<course name>/*.pdf
DB_DIR = "chroma_db"                 # where the vector database is saved
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"  # French + Arabic + English
CHUNK_SIZE = 800                     # characters per chunk
CHUNK_OVERLAP = 150                  # characters shared between neighbour chunks
TOP_K = 5                            # how many chunks we give the LLM


# ----------------------------------------------------------------------------
# Optional OCR stack (only needed for scanned / image-only PDF pages)
# ----------------------------------------------------------------------------
def _ocr_imports():
    """Import pytesseract/pdf2image/PIL lazily. Returns (pytesseract, convert_from_path) or (None, None)."""
    try:
        from pdf2image import convert_from_path
        import pytesseract
        return pytesseract, convert_from_path
    except Exception as exc:
        print(f"[OCR] OCR stack not available ({exc}); scanned pages will stay empty.")
        return None, None


_PYTESSERACT, _CONVERT_FROM_PATH = _ocr_imports()


def _ocr_pdf_page(path, page_number):
    """Run OCR on a single page of a PDF. Returns extracted text (may be '')."""
    if _PYTESSERACT is None or _CONVERT_FROM_PATH is None:
        return ""
    try:
        images = _CONVERT_FROM_PATH(str(path), first_page=page_number, last_page=page_number)
    except Exception as exc:
        print(f"[OCR] pdf2image failed on page {page_number} of {path.name} ({exc}). "
              f"Is poppler installed and on PATH?")
        return ""
    if not images:
        return ""
    pieces = []
    for img in images:
        try:
            pieces.append(_PYTESSERACT.image_to_string(img, lang="fra+eng"))
        except Exception as exc:
            print(f"[OCR] pytesseract failed on page {page_number} of {path.name} ({exc}). "
                  f"Is tesseract-ocr installed with fra/eng data?")
    return "\n".join(pieces)


# ----------------------------------------------------------------------------
# Step 1 - Shared resources (loaded once, reused on every Streamlit rerun)
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_embedder():
    try:
        return SentenceTransformer(EMBED_MODEL)
    except Exception as exc:
        msg = f"Failed to load embedding model '{EMBED_MODEL}': {exc}"
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)


@lru_cache(maxsize=1)
def get_db():
    try:
        return chromadb.PersistentClient(path=DB_DIR)
    except Exception as exc:
        msg = f"Failed to open ChromaDB at '{DB_DIR}': {exc}"
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)


def _secret(key):
    """Read a value from st.secrets if available, else None.
    Safe to call outside Streamlit (returns None if secrets aren't loaded)."""
    try:
        return st.secrets.get(key)
    except Exception:
        return None


def get_llm(api_key=None):
    """Create an OpenAI-compatible LLM client.

    Key priority: explicit argument > LLM_API_KEY env var > st.secrets["LLM_API_KEY"].
    Raises RuntimeError if no key is found anywhere.
    """
    if not api_key:
        api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        api_key = _secret("LLM_API_KEY")
    if not api_key:
        msg = ("No LLM API key found. Set LLM_API_KEY in .env (local) or in "
               "Streamlit Cloud Settings → Secrets, or paste your Groq key in the app sidebar.")
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)
    base_url = os.getenv("LLM_BASE_URL") or _secret("LLM_BASE_URL")
    try:
        return OpenAI(base_url=base_url, api_key=api_key)
    except Exception as exc:
        msg = f"Failed to create OpenAI client: {exc}"
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)


def list_courses():
    """Every sub-folder of courses/ is one course."""
    try:
        COURSES_DIR.mkdir(exist_ok=True)
        return sorted(p.name for p in COURSES_DIR.iterdir() if p.is_dir())
    except Exception as exc:
        print(f"[RAG] Could not list courses: {exc}")
        return []


def collection_name(course):
    """ChromaDB only accepts simple names, so we clean the folder name.
    The hash keeps two similar names (or Arabic names) from colliding."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", course).strip("_")[:40]
    digest = hashlib.md5(course.encode()).hexdigest()[:8]
    return f"course_{slug}_{digest}"


# ----------------------------------------------------------------------------
# Step 2 - Load PDFs and split them into chunks
# ----------------------------------------------------------------------------
# Abbreviations (FR / EN) that should NOT end a sentence during chunking.
_ABBREV = {
    "m", "mr", "mme", "mlle", "dr", "pr", "etc", "p", "pp", "fig", "nb", "n°", "no",
    "vol", "ed", "trad", "col", "s", "d", "l", "j", "avr", "janv", "févr", "mars",
    "mai", "juin", "juil", "août", "sept", "oct", "nov", "déc", "ex", "cf", "vs",
    "ie", "eg", "aka", "u", "univ", "dir", "coord", "pré", "préf", "introd",
    "inc", "sarl", "sa", "sas",
}


def split_sentences(text):
    """Split text into sentences while keeping abbreviations intact."""
    protected = text
    for abbr in sorted(_ABBREV, key=len, reverse=True):
        protected = re.sub(
            rf"\b{re.escape(abbr)}\. ",
            abbr + "<DOT> ",
            protected,
            flags=re.I,
        )
    parts = re.split(r"(?<=[.!?…])\s+(?=[A-Z0-9À-ÿ\"«(])", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def read_pdf(path):
    """Yield (page_number, text) for each page.
    Image-only / scanned pages fall back to OCR (pytesseract + pdf2image)."""
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        print(f"[RAG] Could not open PDF {path}: {exc}")
        return
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            print(f"[RAG] pypdf failed on page {number} of {path.name} ({exc}); trying OCR.")
            text = ""
        if text.strip():
            yield number, text
            continue
        # No extractable text -> probably a scanned page. OCR fallback.
        print(f"[OCR] Page {number} of {path.name} has no extractable text; running OCR…")
        ocr_text = _ocr_pdf_page(path, number)
        if ocr_text.strip():
            print(f"[OCR] Page {number}: extracted {len(ocr_text)} chars via OCR.")
            yield number, ocr_text
        else:
            print(f"[OCR] Page {number}: OCR returned no text (blank image?).")


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Cut text into ~size-character pieces.
    Splits on sentence boundaries first so sentences stay whole, then falls back
    to a hard cut for oversized single sentences. Overlap is preserved by
    carrying over the tail of the previous chunk."""
    text = " ".join(text.split())
    sentences = split_sentences(text)
    chunks = []
    current = ""
    for sentence in sentences:
        candidate = (current + " " + sentence).strip() if current else sentence
        if len(candidate) <= size or not current:
            current = candidate
        else:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap > 0 and len(current) > overlap else current
            current = (tail + " " + sentence).strip() if tail else sentence
        if len(current) > size:
            # Single sentence longer than size: hard-cut it to avoid unbounded chunks.
            chunks.append(current[:size].strip())
            current = current[size:].strip()
    if current.strip():
        chunks.append(current.strip())
    return chunks


# ----------------------------------------------------------------------------
# Step 3 - Embed the chunks and store them in ChromaDB
# ----------------------------------------------------------------------------
def indexed_chunks(course):
    """How many chunks are stored for this course (0 = not indexed yet)."""
    try:
        return get_db().get_collection(collection_name(course)).count()
    except Exception as exc:
        print(f"[RAG] Could not count chunks for '{course}': {exc}")
        return 0


def index_course(course, on_progress=None):
    pdfs = sorted((COURSES_DIR / course).glob("*.pdf"))
    if not pdfs:
        msg = f"No PDF files found in courses/{course}/"
        print(f"[RAG] {msg}")
        raise ValueError(msg)

    print(f"[RAG] Indexing {len(pdfs)} PDF(s) for course '{course}'…")
    try:
        db = get_db()
    except Exception as exc:
        msg = f"Cannot open vector database: {exc}"
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)
    try:
        db.delete_collection(collection_name(course))
    except Exception:
        pass  # first time: nothing to delete
    try:
        collection = db.create_collection(
            collection_name(course), metadata={"hnsw:space": "cosine"}
        )
    except Exception as exc:
        msg = f"Failed to create ChromaDB collection for '{course}': {exc}"
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)

    # 3a. Read every PDF and cut it into chunks, remembering where each came from.
    ids, texts, metas = [], [], []
    empty_pages = 0
    for i, pdf in enumerate(pdfs):
        if on_progress:
            on_progress(0.5 * i / len(pdfs), f"Reading {pdf.name}")
        try:
            for page_no, text in read_pdf(pdf):
                if not text.strip():
                    empty_pages += 1  # scanned page that OCR could not read either
                    continue
                for j, piece in enumerate(chunk_text(text)):
                    ids.append(f"{pdf.name}-p{page_no}-{j}")
                    texts.append(piece)
                    metas.append({"source": pdf.name, "page": page_no})
        except Exception as exc:
            print(f"[RAG] Failed to read {pdf.name}: {exc}")
            continue

    if not texts:
        msg = "No text could be extracted. The PDFs may be scanned images (OCR unavailable) or empty."
        print(f"[RAG] {msg}")
        raise ValueError(msg)

    # 3b. Turn chunks into vectors (in batches) and save them.
    try:
        embedder = get_embedder()
    except Exception as exc:
        msg = f"Cannot load embeddings: {exc}"
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)

    batch = 64
    for start in range(0, len(texts), batch):
        end = min(start + batch, len(texts))
        if on_progress:
            on_progress(0.5 + 0.5 * min(end, len(texts)) / len(texts), "Embedding chunks")
        try:
            vectors = embedder.encode(texts[start:end], normalize_embeddings=True).tolist()
        except Exception as exc:
            msg = f"Embedding failed for batch {start}-{end}: {exc}"
            print(f"[RAG] {msg}")
            raise RuntimeError(msg)
        try:
            collection.add(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=vectors,
                metadatas=metas[start:end],
            )
        except Exception as exc:
            msg = f"Failed to write chunks to ChromaDB (batch {start}-{end}): {exc}"
            print(f"[RAG] {msg}")
            raise RuntimeError(msg)

    print(f"[RAG] Indexed {len(texts)} chunks from {len(pdfs)} file(s) "
          f"({empty_pages} empty/skipped page(s)).")
    return {"files": len(pdfs), "chunks": len(texts), "empty_pages": empty_pages}


# ----------------------------------------------------------------------------
# Step 4 - Retrieve the chunks most similar to the question
# ----------------------------------------------------------------------------
def retrieve(course, question, k=TOP_K):
    try:
        collection = get_db().get_collection(collection_name(course))
    except Exception as exc:
        msg = f"Cannot open collection for '{course}': {exc}"
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)
    try:
        embedder = get_embedder()
    except Exception as exc:
        msg = f"Cannot load embeddings: {exc}"
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)
    try:
        query_vector = embedder.encode([question], normalize_embeddings=True).tolist()
        result = collection.query(query_embeddings=query_vector, n_results=k)
    except Exception as exc:
        msg = f"Retrieval failed for '{course}': {exc}"
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)
    docs = result.get("documents") or [[]]
    metas = result.get("metadatas") or [[]]
    return [
        {"text": doc, "source": meta.get("source", "?"), "page": meta.get("page", "?")}
        for doc, meta in zip(docs[0], metas[0])
    ]


# ----------------------------------------------------------------------------
# Step 5 - Ask the LLM to answer using only those chunks
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a patient tutor helping a student understand their course material.

Rules:
- Answer using ONLY the context excerpts provided with the question.
- Explain clearly and step by step. Use a short example when it helps.
- Cite sources inline like [file.pdf p.12].
- If the context does not contain the answer, say so. Never invent content.
- Reply in the same language as the student's question."""


def answer(course, question, history=None, api_key=None):
    """Return (passages_used, stream_of_tokens).

    api_key: explicit LLM key (from the app sidebar). Falls back to env then
    st.secrets inside get_llm() if not provided.
    """
    try:
        passages = retrieve(course, question)
    except Exception as exc:
        msg = f"Retrieval failed: {exc}"
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)
    context = "\n\n".join(
        f"[{p['source']} p.{p['page']}]\n{p['text']}" for p in passages
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += (history or [])[-6:]  # last few turns so follow-ups make sense
    messages.append(
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    )

    try:
        llm = get_llm(api_key=api_key)
    except Exception as exc:
        msg = f"LLM client not available: {exc}"
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)
    model = os.getenv("LLM_MODEL") or _secret("LLM_MODEL") or "openai/gpt-oss-120b"
    try:
        stream = llm.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            stream=True,
        )
    except Exception as exc:
        msg = f"LLM call failed: {exc}"
        print(f"[RAG] {msg}")
        raise RuntimeError(msg)
    return passages, stream


def stream_text(stream):
    """Turn the API's event stream into plain text pieces for the UI."""
    try:
        for event in stream:
            if event.choices and event.choices[0].delta.content:
                yield event.choices[0].delta.content
    except Exception as exc:
        print(f"[RAG] Error while streaming LLM response: {exc}")
