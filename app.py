"""
RAG Chatbot — PDF Question Answering with Claude AI
Streamlit app: upload PDFs → embed into ChromaDB → chat with Claude
"""

import os
import tempfile

import anthropic
import streamlit as st
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CHROMA_PERSIST_DIR = "./chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CLAUDE_MODEL = "claude-3-5-sonnet-20241022"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
MAX_TOKENS = 1024

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load (and cache) the local HuggingFace embedding model."""
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_vector_store(embeddings: HuggingFaceEmbeddings) -> Chroma:
    """Return (or create) the ChromaDB vector store."""
    return Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
    )


def process_pdfs(uploaded_files) -> int:
    """Chunk and embed uploaded PDF files into ChromaDB. Returns doc count."""
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    all_docs = []

    for uploaded_file in uploaded_files:
        # Write to a temp file so PyPDFLoader can read it
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        pages = loader.load()
        chunks = splitter.split_documents(pages)

        # Tag each chunk with the original filename
        for chunk in chunks:
            chunk.metadata["source_filename"] = uploaded_file.name

        all_docs.extend(chunks)
        os.unlink(tmp_path)

    if all_docs:
        vector_store.add_documents(all_docs)

    return len(all_docs)


def retrieve_context(query: str) -> str:
    """Similarity-search ChromaDB and return concatenated context passages."""
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)
    results = vector_store.similarity_search(query, k=TOP_K)
    if not results:
        return ""
    passages = []
    for doc in results:
        source = doc.metadata.get("source_filename", "unknown")
        passages.append(f"[Source: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(passages)


def chat_with_claude(user_query: str, context: str, history: list[dict]) -> str:
    """
    Call Claude with prompt caching on the system + context block.
    Returns the assistant's reply text.
    """
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    system_content = (
        "You are a helpful assistant that answers questions based on the provided "
        "document context. If the answer is not found in the context, say so clearly "
        "rather than guessing. Be concise and accurate.\n\n"
        f"## Document Context\n\n{context}"
    )

    # Build message list from history + current query
    messages: list[dict] = []
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_query})

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=MAX_TOKENS,
        system=[
            {
                "type": "text",
                "text": system_content,
                # Prompt caching — keeps context in cache between turns
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=messages,
    )

    return response.content[0].text


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="RAG Chatbot", page_icon="📚", layout="wide")
    st.title("📚 RAG Chatbot — Ask Your PDFs")
    st.caption("Upload PDF documents and ask questions in natural language.")

    # --- Sidebar: PDF upload & processing ---
    with st.sidebar:
        st.header("📄 Document Upload")
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            if st.button("⚙️ Process Documents", use_container_width=True):
                with st.spinner("Embedding documents into ChromaDB…"):
                    count = process_pdfs(uploaded_files)
                st.success(f"✅ {count} chunks stored in vector DB.")

        st.divider()
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # --- Main: chat interface ---
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render existing messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents…"):
        if not ANTHROPIC_API_KEY:
            st.error("ANTHROPIC_API_KEY is not set. Please add it to your .env file.")
            st.stop()

        # Show user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Retrieve context & call Claude
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                context = retrieve_context(prompt)
                if not context:
                    reply = (
                        "I couldn't find relevant information in the uploaded documents. "
                        "Please upload PDFs and click **Process Documents** first."
                    )
                else:
                    reply = chat_with_claude(
                        prompt, context, st.session_state.messages[:-1]
                    )
            st.markdown(reply)

        st.session_state.messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
