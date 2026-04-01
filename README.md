# 🧠 Lumina: Your Intelligent Study Agent

Lumina is an end-to-end, multimodal AI study assistant designed to transform passive content consumption into an active, interactive learning experience. Whether you provide a YouTube video, a web article, or a 50-page PDF, Lumina instantly digests the material to provide executive summaries, interactive self-assessments, and a context-aware tutor to answer your questions.

## ✨ Core Features

* **Multimodal Ingestion Engine:** Seamlessly processes content from YouTube links, web articles, direct PDF links, and local file uploads (PDF, TXT, MD, CSV, and ZIP archives).
* **Bring Your Own Key (BYOK):** Secure, session-based API key integration supporting Google Gemini, OpenAI, and Anthropic.
* **Lightning-Fast Local Embeddings:** Uses `FastEmbed` to generate high-quality vector embeddings locally, completely eliminating the need for heavy PyTorch dependencies and saving API costs.
* **Instant Executive Summarization:** Extracts the core themes and outputs top-level key takeaways using token-optimized LLM prompts.
* **Interactive Knowledge Check:** Dynamically generates and grades a customized multiple-choice quiz based strictly on the ingested content.
* **Context-Aware Chatbot (RAG):** Features a built-in tutor that uses Retrieval-Augmented Generation to answer deep-dive questions without hallucinating beyond the source material.

---

## 🏗️ System Architecture

Lumina is built using a highly optimized, two-tier processing philosophy designed for hackathon-winning usability and speed:

1. **The Ingestion Router (`ingestion.py`):** Acts as the gateway. It identifies the source type (URL vs. Upload) and dynamically routes it to the correct LangChain document loader. It handles temporary file storage for uploads and safely extracts files from compressed `.zip` directories.
   
2. **The Fast Brain RAG Engine (`fast_brain.py`):**
   The core intelligence layer. It utilizes `BAAI/bge-small-en-v1.5` for blazing-fast local vectorization, storing chunks in an in-memory `ChromaDB`. It manages the LLM chains with strict contextual guardrails (e.g., retrieving only `k=3` chunks per query to optimize token usage).

3. **The Interactive UI (`app.py`):**
   A stateful Streamlit dashboard that manages user sessions, renders the dynamic JSON-based quiz form, and provides a native chat interface. It includes custom CSS injections to clean up native Streamlit UI quirks (like removing the "Press Enter" tooltips on forms).

### Tech Stack
* **Frontend/Routing:** Streamlit
* **AI Orchestration:** LangChain (`langchain-classic`, `langchain-text-splitters`)
* **Vector Database:** ChromaDB (Local)
* **Embeddings:** FastEmbed (ONNX Runtime, No PyTorch)
* **LLM Providers:** Google GenAI (`gemini-2.5-flash`), OpenAI, Anthropic

---

## 🚀 Getting Started

Follow these instructions to get Lumina running on your local machine.

### Prerequisites
* Python 3.9 or higher
* An API key from [Google AI Studio](https://aistudio.google.com/), [OpenAI](https://platform.openai.com/), or [Anthropic](https://console.anthropic.com/).

### 1. Clone & Set Up Environment
Create a new directory for the project and set up a virtual environment to keep dependencies clean.

```bash
mkdir lumina_app
cd lumina_app
python -m venv venv

# Activate the virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### 2. Install Dependencies

Install all required packages. Note: Lumina uses lightweight libraries to ensure installation takes seconds, not minutes.
Bash
```
pip install streamlit chromadb fastembed langchain langchain-community langchain-text-spl
```

### 3. Add Project Files

Ensure your project directory matches the following structure:
Plaintext
```
lumina_app/
│
├── ingestion.py      # Handles link scraping and file/ZIP parsing
├── fast_brain.py     # Manages vector DB, chunking, and LLM chains
└── app.py            # The Streamlit UI and state manager
```

### 4. Run the Application

Start the Streamlit server. This will automatically open Lumina in your default web browser.
Bash

`streamlit run app.py`