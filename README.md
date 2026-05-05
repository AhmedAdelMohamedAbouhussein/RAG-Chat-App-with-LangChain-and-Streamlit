#  Chat with Your Files (RAG Application)

A powerful Retrieval-Augmented Generation (RAG) application that allows you to have intelligent conversations with your documents. Built with **Python**, **LangChain**, and **Streamlit**, it leverages **OpenAI** embeddings to provide accurate, context-aware answers.

---

##  Features

- **Multi-Format Support**: Upload PDF, DOCX, TXT, Markdown, and CSV files.
- **Advanced Chunking**: Choose from multiple strategies (Recursive, Overlapping, Fixed, Token-based, or Semantic).
- **Intelligent Retrieval**: Uses OpenAI `text-embedding-3-small` and local ChromaDB for lightning-fast similarity search.
- **Conversational Memory**: Remembers chat context for follow-up questions.
- **Modern UI**: Sleek, dark-mode glassmorphism interface.
- **Database Flexibility**: Support for both local **ChromaDB** and cloud-based **MongoDB Atlas**.

---

##  Tech Stack

- **Framework**: LangChain
- **Frontend**: Streamlit
- **LLM**: OpenAI GPT-4o-mini
- **Embeddings**: OpenAI Text Embeddings 3 Small
- **Vector Store**: ChromaDB (Local) / MongoDB Atlas (Cloud)
- **Document Parsing**: PyPDF, Docx2txt, Unstructured

---

##  Setup & Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/AhmedAdelMohamedAbouhussein/RAG-Chat-App-with-LangChain-and-Streamlit
   cd rag-chat-docs
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**:
   Create a `.env` file based on `.env.example`:
   ```env
   OPENAI_API_KEY=sk-your-key-here
   ```

---

##  Usage

1. **Start the app**:
   ```bash
   streamlit run app.py
   ```
2. **Configure**: Enter your OpenAI API Key in the sidebar.
3. **Upload**: Drop your document into the uploader.
4. **Index**: Click "Process & Index Document".
5. **Chat**: Ask questions about your file in the chat interface!

---

##  Architecture

```mermaid
graph TD
    A[Upload File] --> B[Document Loader]
    B --> C[Text Chunker]
    C --> D[OpenAI Embeddings]
    D --> E[Vector Store: Chroma/MongoDB]
    E --> F[Retriever]
    F --> G[QA Chain with Memory]
    G --> H[Streamlit UI]
    H --> I[User Interaction]
    I --> G
```

---

##  License

This project is open-source and available under the [MIT License](LICENSE).
