# 🤖 Ollama-Powered RAG Chatbot

A simple **Retrieval-Augmented Generation (RAG) Chatbot** built using Python, Ollama, FAISS, and vector embeddings. The chatbot allows users to ask questions about their own documents and generates context-aware answers using locally running Large Language Models (LLMs).

Instead of relying only on the model's existing knowledge, the system retrieves relevant information from uploaded documents and uses it to generate answers.

## 🚀 Features

- **Document Loading:** Supports `.txt`, `.pdf`, and `.docx` files.
- **Text Chunking:** Splits documents into smaller chunks with configurable overlap.
- **Text Embeddings:** Generates vector embeddings using Ollama embedding models.
- **Vector Database:** Uses FAISS for efficient similarity-based retrieval.
- **Semantic Search:** Retrieves the top 4 most relevant document chunks.
- **Local LLM Integration:** Uses Ollama to generate answers locally.
- **Source References:** Displays source filenames used to generate answers.
- **Persistent Vector Store:** Saves and reuses the FAISS index and chunk metadata.
- **Error Handling:** Handles connection errors, timeouts, and document-reading issues.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Ollama | Local LLM execution |
| Qwen3:4b | Chat model |
| Qwen3 Embedding 0.6B | Text embedding generation |
| FAISS | Vector similarity search |
| NumPy | Numerical operations |
| PyPDF | PDF document extraction |
| python-docx | DOCX document extraction |
| Requests | Ollama API communication |
| python-dotenv | Environment variable management |

## 📁 Project Structure

```text
Ollama-RAG-Chatbot/
│
├── data/
│   ├── sample.txt
│   ├── sample.pdf
│   └── sample.docx
│
├── vector_store/
│   ├── faiss.index
│   └── chunks.json
│
├── rag.py
├── .env
├── .gitignore
└── README.md
```

## 🔍 How It Works

The project follows a Retrieval-Augmented Generation pipeline.

**Step 1: Document Loading**

Reads text from PDF, TXT, and DOCX files.

**Step 2: Text Chunking**

Splits documents into smaller chunks using:
- Chunk size: 1000 characters
- Chunk overlap: 150 characters

**Step 3: Embedding Generation**

Converts document chunks into numerical vector representations using the Ollama embedding model.

**Step 4: Vector Storage**

Stores normalized embeddings in a FAISS IndexFlatIP index.

**Step 5: Semantic Retrieval**

Converts the user's question into an embedding and retrieves the top 4 most relevant chunks.

**Step 6: Answer Generation**

Passes the retrieved document context and user question to the Ollama chat model to generate an answer.

**Step 7: Source Identification**

Displays the filenames of the documents used to generate the response.

## 💬 Example Usage

```text
=======================================================
        OLLAMA POWERED RAG CHATBOT
=======================================================

Chat model: qwen3:4b
Embedding model: qwen3-embedding:0.6b

Simple RAG chatbot is ready.

You: What is machine learning?

Assistant:
Machine learning is a branch of artificial intelligence...

Sources: sample.pdf

You: exit

Goodbye!
```

## ⚙️ Configuration

The following parameters can be modified in `rag.py`:

| Parameter | Default Value | Description |
|---|---:|---|
| CHUNK_SIZE | 1000 | Maximum characters per chunk |
| CHUNK_OVERLAP | 150 | Overlapping characters |
| TOP_K | 4 | Number of chunks retrieved |
| EMBEDDING_BATCH_SIZE | 100 | Embeddings processed per batch |
| TEMPERATURE | 0.2 | Controls response randomness |
| TOP_P | 1.0 | Nucleus sampling parameter |
| MAX_TOKEN | 700 | Maximum generated tokens |
| REQUEST_TIMEOUT | 300 | API request timeout in seconds |
