# StudyBot AI — PDF-based RAG Learning Assistant

StudyBot AI lets a student upload a PDF textbook, lecture note, or study guide and ask questions about its contents. It uses **Sentence Transformers** to embed document chunks and **cosine similarity** to retrieve relevant passages. **Ollama** generates an answer locally using only the retrieved context. A Streamlit interface makes it easy to use.

## Features

- Upload any text-based PDF as the knowledge base.
- Extract PDF text with PyMuPDF and preserve page numbers.
- Split text into overlapping chunks.
- Create semantic embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Retrieve top-k chunks using cosine similarity.
- Generate grounded answers through the local Ollama API.
- Inspect retrieved passages and their similarity scores.
- Includes a Jupyter notebook, runnable Streamlit app, and unit tests.

## Architecture

```text
PDF upload
   ↓
PyMuPDF text extraction (page metadata)
   ↓
Overlapping text chunks
   ↓
Sentence Transformers embeddings
   ↓
Question embedding
   ↓
Cosine similarity → top-k chunks
   ↓
Retrieved context + question
   ↓
Ollama local LLM
   ↓
Answer with PDF page citations
```

## Requirements

- Python 3.10 or 3.11 recommended
- Ollama installed and running
- A local Ollama model (default: `llama3.2`)
- Internet access for the first download of the Sentence Transformer model

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/<YOUR-USERNAME>/StudyBot-AI.git
cd StudyBot-AI
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install and start Ollama

Install Ollama from https://ollama.com/download, then run:

```bash
ollama pull llama3.2
ollama serve
```

If Ollama is already running as a background service, `ollama serve` may report that the port is in use; in that case, simply use the running service.

Check available models:

```bash
ollama list
```

To use another model, enter its exact local model name in the app sidebar. The default API endpoint is `http://localhost:11434`. Override it with the `OLLAMA_URL` environment variable if needed.

### 5. Launch StudyBot

```bash
streamlit run main.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501), upload a PDF, and ask a question.

## Jupyter Notebook

Open `notebooks/RAG_Pipeline.ipynb` in Jupyter or VS Code:

```bash
jupyter notebook
```

The notebook walks through PDF extraction, chunking, embedding generation, cosine-similarity retrieval, Ollama generation, and an end-to-end query.

## Add your own PDF

Put your own PDF in `data/` if you want to keep a sample in the repository. The Streamlit app accepts a PDF upload directly, so no hard-coded file path is required.

Good sample knowledge bases:
- Your own lecture notes or course material.
- A publicly available textbook chapter with a reuse-friendly licence.
- Public university learning material.
- Documentation or a study guide you have permission to use.

Avoid committing copyrighted books, private student records, or confidential documents. A scanned PDF may contain images instead of selectable text; this prototype does not run OCR. Use an OCR tool first, then upload the searchable PDF.

## Run tests

```bash
pytest -q
```

Tests cover chunking, overlap validation, empty input, and ranking logic with a lightweight mock embedding model.

## GitHub setup

Create an empty public repository named `StudyBot-AI` on GitHub. Then, from this project directory:

```bash
git init
git add .
git commit -m "Initial commit: StudyBot AI PDF RAG pipeline"
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/StudyBot-AI.git
git push -u origin main
```

Replace `<YOUR-USERNAME>` with your GitHub username. Do not commit `.env`, virtual environments, model weights, or private PDFs.

## Important implementation notes

- Retrieval is based on vector embeddings and cosine similarity, not keyword search.
- Embeddings are normalized by Sentence Transformers; cosine similarity is still explicitly calculated with scikit-learn.
- Page numbers are retained as chunk metadata and displayed with retrieved passages.
- The answer model is local through Ollama. The first embedding-model download requires internet access.
- This is a learning prototype. Always verify important answers against the original PDF.

## Future improvements

- OCR for scanned PDFs.
- Persistent vector index (FAISS or Chroma).
- Multi-PDF knowledge bases.
- Conversation memory and document summaries.
- Streaming answers and downloadable study notes.
