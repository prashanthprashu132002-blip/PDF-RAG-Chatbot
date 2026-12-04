import os
import uuid
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📚", layout="wide")
st.title("📚 PDF RAG Chatbot")
st.caption("Ask questions about your PDF and get answers grounded in its content.")

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    st.error("Gemini API key not found. Add GEMINI_API_KEY to your .env file.")
    st.stop()

client = genai.Client(api_key=API_KEY)
MODEL_NAME = "gemini-3.8-flash"
EMBEDDING_MODEL = "gemini-embedding-001"

DATA_DIR = Path("chroma_db")
chroma_client = chromadb.PersistentClient(path=str(DATA_DIR))


def extract_pages(pdf_file):
    reader = PdfReader(pdf_file)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": page_number, "text": text})
    return pages


def split_into_chunks(pages, chunk_size=1000, overlap=150):
    chunks = []
    for item in pages:
        text = " ".join(item["text"].split())
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append({
                    "text": chunk,
                    "page": item["page"]
                })
            if end == len(text):
                break
            start = end - overlap
    return chunks


def embed_texts(texts, batch_size=50):
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch
        )
        vectors.extend([item.values for item in response.embeddings])
    return vectors


def index_pdf(pdf_file):
    pages = extract_pages(pdf_file)
    if not pages:
        raise ValueError("No selectable text found. This may be a scanned PDF; OCR is needed.")

    chunks = split_into_chunks(pages)
    if not chunks:
        raise ValueError("Could not create text chunks from this PDF.")

    # Replace the previous document index so answers come only from the current PDF.
    try:
        chroma_client.delete_collection("pdf_knowledge")
    except Exception:
        pass
    collection = chroma_client.create_collection(
        name="pdf_knowledge",
        metadata={"hnsw:space": "cosine"}
    )

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts)

    collection.add(
        ids=[str(uuid.uuid4()) for _ in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"page": chunk["page"]} for chunk in chunks]
    )
    return len(chunks), len(pages)


def retrieve(question, top_k=4):
    collection = chroma_client.get_collection("pdf_knowledge")
    query_embedding = embed_texts([question])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    context_parts = []
    sources = []
    for document, metadata in zip(results["documents"][0], results["metadatas"][0]):
        page = metadata.get("page", "?")
        context_parts.append(f"[Page {page}]\n{document}")
        sources.append(page)
    return "\n\n".join(context_parts), sorted(set(sources))


def generate_answer(question, context):
    prompt = f"""
You are a helpful PDF question-answering assistant.
Answer the user's question using ONLY the context supplied below.
If the answer is not present in the context, say:
"I couldn't find that information in the uploaded PDF."
Do not invent facts. Keep the answer clear and explain technical terms when useful.

PDF CONTEXT:
{context}

USER QUESTION:
{question}
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )
    return response.text or "I couldn't generate an answer. Please try again."


with st.sidebar:
    st.header("1. Upload a PDF")
    uploaded_pdf = st.file_uploader("Choose a PDF file", type=["pdf"])
    if st.button("Process PDF", type="primary", disabled=uploaded_pdf is None):
        with st.spinner("Reading, chunking and indexing your PDF..."):
            try:
                chunk_count, page_count = index_pdf(uploaded_pdf)
                st.session_state["pdf_ready"] = True
                st.session_state["pdf_name"] = uploaded_pdf.name
                st.session_state["messages"] = []
                st.success(f"Processed {page_count} pages into {chunk_count} chunks.")
            except Exception as error:
                st.error(f"Could not process PDF: {error}")

    if st.session_state.get("pdf_ready"):
        st.success(f"Ready: {st.session_state.get('pdf_name', 'PDF')}")
    st.divider()
    st.caption("Tip: text-based PDFs work best. Scanned PDFs need OCR first.")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Ask something about your PDF..."):
    if not st.session_state.get("pdf_ready"):
        st.warning("Upload and process a PDF first.")
    else:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the PDF and generating an answer..."):
                try:
                    context, source_pages = retrieve(question)
                    answer = generate_answer(question, context)
                    st.markdown(answer)
                    st.caption("Sources: " + ", ".join(f"Page {p}" for p in source_pages))
                    full_answer = answer + "\n\n**Sources:** " + ", ".join(
                        f"Page {p}" for p in source_pages
                    )
                    st.session_state["messages"].append(
                        {"role": "assistant", "content": full_answer}
                    )
                except Exception as error:
                    st.error(f"Something went wrong: {error}")
