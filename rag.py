import os
import json
import faiss
import requests
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
INDEX_PATH = VECTOR_STORE_DIR / "faiss.index"
CHUNKS_PATH = VECTOR_STORE_DIR / "chunks.json"

load_dotenv(BASE_DIR / ".env")
CHAT_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:0.6b")
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4
EMBEDDING_BATCH_SIZE = 100
TEMPERATURE = 0.2
TOP_P = 1.0
MAX_TOKEN = 700
REQUEST_TIMEOUT = 300

def ollama_request(endpoint, payload):
    url = f"{BASE_URL}{endpoint}"
    try:
        response = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        raise RuntimeError("Cannot connect to Ollama. Make sure Ollama is running.")
    except requests.exceptions.Timeout:
        raise RuntimeError("Ollama request timed out. Try again.")
    except requests.exceptions.HTTPError as exc:
        raise RuntimeError(f"Ollama API error: {exc.response.text}")

def load_documents():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data folder not found: {DATA_DIR}\nCreate a 'data' folder "
            "beside rag.py and add .txt, .pdf, or .docx files.")
    documents = []
    for file_path in sorted(DATA_DIR.rglob("*")):
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()
        text = ""
        try:
            if suffix == ".txt":
                text = file_path.read_text(encoding="utf-8", errors="ignore")
            elif suffix == ".pdf":
                reader = PdfReader(str(file_path))
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            elif suffix == ".docx":
                doc = Document(str(file_path))
                text = "\n".join(paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip())
            else:
                continue
        except Exception as exc:
            print(f"Warning: Could not read {file_path.name}: {exc}")
            continue
        text = text.strip()
        if text:
            documents.append({
                "source" : str(file_path.relative_to(DATA_DIR)),
                "text" : text,
            })
        else:
            print(f"Skipped (no extractable text): {file_path.name}")

    if not documents:
        raise ValueError("No readable text found in the data folder. Add a text-based "
            ".txt, .pdf, or .docx file. Scanned PDFs may need OCR first.")
    print(f"Loaded {len(documents)} documents.")
    return documents

def split_into_chunks(documents):
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for document in documents:
        text = document["text"]
        for start in range(0, len(text), step):
            chunk_text = text[start:start + CHUNK_SIZE].strip()
            if chunk_text:
                chunks.append({
                    "source" : document["source"],
                    "text" : chunk_text,
                })
    if not chunks:
        raise ValueError("Chunking produced no text chunks.")
    print(f"Created {len(chunks)} chunks.")
    return chunks

def create_embedding(texts):
    all_embeddings = []
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start:start + EMBEDDING_BATCH_SIZE]
        response = ollama_request("/api/embed", {
            "model" : EMBEDDING_MODEL,
            "input" : batch,
            "truncate" : True,
        })
        batch_embeddings = response.get("embeddings")
        if not batch_embeddings:
            raise RuntimeError("Ollama returned empty embeddings.")
        if len(batch_embeddings) != len(batch):
            raise RuntimeError("Embedding count does not match input count.")
        all_embeddings.extend(batch_embeddings)
        print(f"Embedded {min(start + len(batch), len(texts))}"
            f"/{len(texts)} texts.")
    vectors = np.asarray(all_embeddings, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(texts):
        raise RuntimeError("Embedding response did not match the input text count.")
    if not np.isfinite(vectors).all():
        raise RuntimeError("Embeddings contain invalid numerical values.")
    faiss.normalize_L2(vectors)
    return vectors

def build_vector_store():
    documents = load_documents()
    chunks = split_into_chunks(documents)
    print("Creating embeddings. This may take a little while...")
    vectors = create_embedding([chunk["text"] for chunk in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    with CHUNKS_PATH.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=True, indent=2)
    print(f"Saved FAISS index to: {INDEX_PATH}")
    print(f"Saved chunk metadata to: {CHUNKS_PATH}")
    return index, chunks

def load_or_build_vector_store():
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    if INDEX_PATH.exists() and CHUNKS_PATH.exists():
        print("Found saved vector store. Loading it without rebuilding...")
        index = faiss.read_index(str(INDEX_PATH))
        with CHUNKS_PATH.open("r", encoding="utf-8") as file:
            chunks = json.load(file)
        if index.ntotal != len(chunks):
            print("Saved index and chunk metadata do not match. Rebuilding...")
            return build_vector_store()
        if index.ntotal == 0:
            print("Saved vector store is empty. Rebuilding...")
            return build_vector_store()
        print(f"Loaded {len(chunks)} chunks from the saved vector store.")
        return index, chunks
    print("No complete saved vector store found. Building it now...")
    return build_vector_store()

def retrieve_relevant_chunks(question, index, chunks):
    query_vector = create_embedding([question])
    number_to_fetch = min(TOP_K, index.ntotal)
    scores, positions = index.search(query_vector, number_to_fetch)
    results = []
    for score, position in zip(scores[0], positions[0]):
        if position < 0:
            continue
        chunk = chunks[int(position)]
        results.append({
            "source" : chunk["source"],
            "text" : chunk["text"],
            "score" : float(score),
        })
    return results

def answer_question(question, index, chunks):
    retrieved_chunks = retrieve_relevant_chunks(question, index, chunks)

    if not retrieved_chunks:
        return "I couldn't find relevant information in the indexed documents."
    context_parts = []
    for number, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(f"[Source {number}: {chunk['source']}]\n{chunk['text']}")
    context = "\n\n---\n\n".join(context_parts)
    response = ollama_request(
        "/api/chat", 
        {
            "model": CHAT_MODEL,
            "messages": [{
                    "role": "system",
                    "content": (
                        "You are a helpful assistant answering "
                        "questions about the provided documents. "
                        "Use the supplied context as your primary "
                        "source. If the context does not contain "
                        "the answer, say you could not find the "
                        "answer in the provided documents. "
                        "Do not invent facts. Mention source "
                        "filenames when useful."
                    )
                },
                {   "role": "user",
                    "content": (
                        f"Question:\n{question}\n\n"
                        f"Retrieved document context:\n{context}"
                    )
                }
            ],
            "stream": False,
            "options": {
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "num_predict": MAX_TOKEN
            }
        }
    )
    answer = (response.get("message", {}).get("content", ""))
    answer = answer.strip()
    if not answer:
        answer = "The model returned an empty answer."
    sources = []
    for chunk in retrieved_chunks:
        if chunk["source"] not in sources:
            sources.append(chunk["source"])
    return (answer + "\n\nSources: " + ", ".join(sources))

def main():
    try:
        print("=" * 55)
        print("        OLLAMA POWERED RAG CHATBOT")
        print("=" * 55)
        print(f"Chat model: {CHAT_MODEL}")
        print(f"Embedding model: {EMBEDDING_MODEL}")
        index, chunks = load_or_build_vector_store()
    except Exception as error:
        print(f"\nCould not prepare the vector store: {error}")
        raise
    print("\nSimple RAG chatbot is ready.")
    print("Ask a question about your documents, or type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            continue
        try:
            print("\nAssistant:")
            print(answer_question(question, index, chunks))
            print()
        except Exception as exc:
            print(f"\nSorry, the question could not be answered: {exc}\n")
        
        
if __name__ == "__main__":
    main()