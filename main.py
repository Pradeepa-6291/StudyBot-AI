
import streamlit as st
import fitz
import re
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="StudyBot AI",
    page_icon="📚",
    layout="wide"
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ==========================================
# 2. LOAD SENTENCE TRANSFORMER MODEL
# ==========================================

@st.cache_resource
def load_embedding_model():
    model = SentenceTransformer(EMBEDDING_MODEL)
    return model


# ==========================================
# 3. PDF TEXT EXTRACTION
# ==========================================

def extract_pdf_text(pdf_file):

    document = fitz.open(stream=pdf_file.read(), filetype="pdf")

    pages = []

    for page_number, page in enumerate(document):

        text = page.get_text("text")

        text = re.sub(r"\s+", " ", text).strip()

        if text:

            pages.append({
                "page": page_number + 1,
                "text": text
            })

    document.close()

    return pages


# ==========================================
# 4. TEXT CHUNKING
# ==========================================

def split_text(text, chunk_size=900, overlap=150):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    chunks = []

    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        if end < len(text):

            boundary = max(
                text.rfind(". ", start, end),
                text.rfind("? ", start, end),
                text.rfind("! ", start, end),
                text.rfind(" ", start, end - 1)
            )

            if boundary > start + int(chunk_size * 0.55):
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


def create_chunks(pages, chunk_size=900, overlap=150):

    all_chunks = []

    for page in pages:

        chunks = split_text(
            page["text"],
            chunk_size,
            overlap
        )

        for chunk in chunks:

            all_chunks.append({
                "text": chunk,
                "page": page["page"]
            })

    return all_chunks


# ==========================================
# 5. GENERATE EMBEDDINGS
# ==========================================

def generate_embeddings(chunks, model):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return np.asarray(embeddings, dtype=np.float32)


# ==========================================
# 6. COSINE SIMILARITY RETRIEVAL
# ==========================================

def retrieve_relevant_chunks(
    query,
    chunks,
    chunk_embeddings,
    model,
    top_k=4
):

    if not query.strip() or not chunks:
        return []

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    similarity_scores = cosine_similarity(
        query_embedding,
        chunk_embeddings
    )[0]

    top_indices = np.argsort(
        similarity_scores
    )[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            "chunk": chunks[index],
            "score": float(similarity_scores[index])
        })

    return results


# ==========================================
# 7. PYTHON-BASED ANSWER GENERATION
# ==========================================

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:

        return "No relevant information found in the uploaded PDF."

    sentences = []

    for item in retrieved_chunks:

        text = item["chunk"]["text"]

        page = item["chunk"]["page"]

        score = item["score"]

        parts = re.split(
            r'(?<=[.!?])\s+',
            text
        )

        for sentence in parts:

            sentence = sentence.strip()

            if len(sentence) > 20:

                sentences.append({
                    "text": sentence,
                    "page": page,
                    "score": score
                })

    if not sentences:

        return "No readable answer could be extracted from the PDF."

    # Rank sentences according to retrieved chunk relevance
    sentences.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    # Remove duplicate sentences
    unique_sentences = []
    seen = set()

    for item in sentences:

        normalized = item["text"].lower()

        if normalized not in seen:

            seen.add(normalized)
            unique_sentences.append(item)

    selected_sentences = unique_sentences[:5]

    answer = "### Answer\n\n"

    for item in selected_sentences:

        answer += f"- {item['text']} "

        answer += f"**[Page {item['page']}]**\n\n"

    return answer


# ==========================================
# 8. STREAMLIT USER INTERFACE
# ==========================================

def main():

    st.title("📚 StudyBot AI")

    st.subheader(
        "Intelligent PDF-Based Learning Assistant"
    )

    st.write(
        "Upload your study material and ask questions. "
        "StudyBot retrieves relevant information using "
        "Sentence Transformers and Cosine Similarity."
    )

    # --------------------------------------
    # SIDEBAR SETTINGS
    # --------------------------------------

    st.sidebar.header("⚙️ Configuration")

    chunk_size = st.sidebar.slider(
        "Chunk Size",
        min_value=300,
        max_value=1800,
        value=900,
        step=100
    )

    overlap = st.sidebar.slider(
        "Chunk Overlap",
        min_value=0,
        max_value=400,
        value=150,
        step=25
    )

    top_k = st.sidebar.slider(
        "Number of Retrieved Chunks",
        min_value=1,
        max_value=8,
        value=4
    )

    # --------------------------------------
    # PDF UPLOAD
    # --------------------------------------

    uploaded_file = st.file_uploader(
        "📄 Upload your PDF document",
        type=["pdf"]
    )

    if uploaded_file is None:

        st.info(
            "Please upload a PDF to start learning."
        )

        st.markdown("""
        ### Features

        - PDF document processing
        - Automatic text extraction
        - Intelligent text chunking
        - Sentence Transformer embeddings
        - Cosine similarity retrieval
        - Python-based answer generation
        - Source page references
        """)

        return

    # --------------------------------------
    # PROCESS PDF
    # --------------------------------------

    file_signature = (
        uploaded_file.name,
        uploaded_file.size
    )

    if st.session_state.get("file_signature") != file_signature:

        try:

            with st.spinner("Extracting PDF text..."):

                uploaded_file.seek(0)

                pages = extract_pdf_text(uploaded_file)

            if not pages:

                st.error(
                    "No extractable text found. "
                    "Your PDF may be scanned or image-based. "
                    "Please use an OCR-processed PDF."
                )

                return

            with st.spinner("Creating text chunks..."):

                chunks = create_chunks(
                    pages,
                    chunk_size,
                    overlap
                )

            with st.spinner("Loading Sentence Transformer model..."):

                model = load_embedding_model()

            with st.spinner("Generating embeddings..."):

                embeddings = generate_embeddings(
                    chunks,
                    model
                )

            st.session_state["file_signature"] = file_signature
            st.session_state["pages"] = pages
            st.session_state["chunks"] = chunks
            st.session_state["embeddings"] = embeddings
            st.session_state["model"] = model
            st.session_state["chat_history"] = []

            st.success(
                f"Successfully processed {len(pages)} pages "
                f"and created {len(chunks)} chunks!"
            )

        except Exception as e:

            st.error(f"PDF processing failed: {e}")

            return

    # --------------------------------------
    # KNOWLEDGE BASE INFORMATION
    # --------------------------------------

    chunks = st.session_state["chunks"]

    embeddings = st.session_state["embeddings"]

    model = st.session_state["model"]

    st.success(
        f"Knowledge Base Ready | "
        f"{len(chunks)} chunks indexed"
    )

    # --------------------------------------
    # QUESTION INPUT
    # --------------------------------------

    st.markdown("---")

    st.subheader("💬 Ask StudyBot")

    with st.form("question_form", clear_on_submit=True):

        question = st.text_input(
            "Enter your question",
            placeholder="What is machine learning?"
        )

        submit = st.form_submit_button(
            "Get Answer 🚀"
        )

    if submit and question.strip():

        with st.spinner("Retrieving relevant information..."):

            retrieved_chunks = retrieve_relevant_chunks(
                question,
                chunks,
                embeddings,
                model,
                top_k
            )

        answer = generate_answer(
            question,
            retrieved_chunks
        )

        st.session_state["chat_history"].append({
            "question": question,
            "answer": answer,
            "retrieved": retrieved_chunks
        })

    # --------------------------------------
    # DISPLAY CHAT HISTORY
    # --------------------------------------

    for chat in reversed(
        st.session_state.get("chat_history", [])
    ):

        with st.chat_message("user"):

            st.write(chat["question"])

        with st.chat_message("assistant"):

            st.markdown(chat["answer"])

            with st.expander(
                "🔍 View Retrieved Chunks and Similarity Scores"
            ):

                for index, item in enumerate(
                    chat["retrieved"],
                    start=1
                ):

                    chunk = item["chunk"]

                    st.markdown(
                        f"**Chunk {index} | Page {chunk['page']}**"
                    )

                    st.write(chunk["text"])

                    st.metric(
                        "Cosine Similarity",
                        f"{item['score']:.4f}"
                    )

                    st.markdown("---")


# ==========================================
# 9. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
