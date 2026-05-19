# RAG Chatbot — PDF Question Answering with Claude AI

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that lets users upload PDF documents and ask questions in natural language. Powered by Claude AI, LangChain, and ChromaDB.

## ✨ Features

- 📄 **PDF Upload** — Drag-and-drop or browse to upload one or more PDF files
- 🔍 **Semantic Search** — Documents are chunked, embedded, and stored in a local ChromaDB vector store
- 🤖 **Claude-Powered Q&A** — Answers grounded in your documents using Anthropic's Claude API
- 💬 **Conversational Memory** — Full chat history displayed in a clean Streamlit UI
- ⚡ **Prompt Caching** — Uses Claude's prompt caching for low latency and reduced cost on repeated context
- 🔄 **Multi-document** — Query across multiple uploaded PDFs simultaneously

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | [Anthropic Claude](https://www.anthropic.com/) (`claude-3-5-sonnet-20241022`) |
| Orchestration | [LangChain](https://python.langchain.com/) |
| Vector Store | [ChromaDB](https://www.trychroma.com/) |
| Frontend | [Streamlit](https://streamlit.io/) |
| PDF Parsing | [PyPDF](https://pypdf.readthedocs.io/) |
| Embeddings | HuggingFace `sentence-transformers` (local, no API key required) |

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- An [Anthropic API key](https://console.anthropic.com/)

### Installation

```bash
# 1. Clone this repository
git clone <your-repo-url>
cd rag-chatbot

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### Running the App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## 📖 Usage

1. **Upload PDFs** — Use the sidebar file uploader to add one or more PDF files.
2. **Process Documents** — Click **"Process Documents"** to chunk and embed them into the vector store.
3. **Ask Questions** — Type any question in the chat input and get answers grounded in your documents.
4. **Clear History** — Use the **"Clear Chat"** button to start a fresh conversation.

## 🖼 Screenshots

> _Screenshots coming soon_

<!-- Replace with actual screenshots:
![Upload Screen](docs/screenshot-upload.png)
![Chat Interface](docs/screenshot-chat.png)
-->

## 🗂 Project Structure

```
rag-chatbot/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore
└── README.md
```

## ⚙️ Configuration

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | ✅ Yes | Your Anthropic API key |
| `OPENAI_API_KEY` | ❌ Optional | Only needed if you switch embeddings to OpenAI |

## 📝 License

MIT License — feel free to use this as a starting point for your own projects.
