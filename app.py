"""
app.py  –  Chat with Your Files  (Streamlit RAG Application)
─────────────────────────────────────────────────────────────
Pipeline:
  Upload file → Choose chunk strategy → Embed with OpenAI
  → Store in ChromaDB / MongoDB Atlas → Chat with the document
"""

import os
import streamlit as st
from dotenv import load_dotenv

from rag import (
    load_uploaded_file,
    SUPPORTED_EXTENSIONS,
    chunk_documents,
    get_strategy_description,
    get_embeddings,
    build_chroma_store,
    load_chroma_store,
    build_mongodb_store,
    load_mongodb_store,
    build_qa_chain,
)

# ── Load .env if present ──────────────────────────────────────────────────────
load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chat with Your Files",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Dark gradient background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #1a1a2e, #16213e);
        color: #e2e8f0;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(255,255,255,0.04);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    /* Chat message bubbles */
    .user-bubble {
        background: linear-gradient(135deg, #667eea, #764ba2);
        border-radius: 18px 18px 4px 18px;
        padding: 12px 18px;
        margin: 8px 0;
        max-width: 80%;
        margin-left: auto;
        color: white;
        font-size: 0.95rem;
        box-shadow: 0 4px 15px rgba(102,126,234,0.3);
    }

    .assistant-bubble {
        background: rgba(255,255,255,0.07);
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 18px 18px 18px 4px;
        padding: 12px 18px;
        margin: 8px 0;
        max-width: 80%;
        color: #e2e8f0;
        font-size: 0.95rem;
        backdrop-filter: blur(10px);
    }

    /* Source badge */
    .source-badge {
        display: inline-block;
        background: rgba(102,126,234,0.2);
        border: 1px solid rgba(102,126,234,0.4);
        color: #a5b4fc;
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.75rem;
        margin: 2px 3px;
    }

    /* Metric cards */
    .metric-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 14px 18px;
        text-align: center;
    }
    .metric-card .value {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #f093fb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card .label {
        font-size: 0.75rem;
        color: #94a3b8;
        margin-top: 2px;
    }

    /* Status bar */
    .status-bar {
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 8px;
        padding: 8px 14px;
        color: #6ee7b7;
        font-size: 0.85rem;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: 600;
        transition: all 0.2s;
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(102,126,234,0.4);
    }

    /* Input */
    .stTextInput > div > div > input,
    .stSelectbox > div > div,
    .stSlider {
        background: rgba(255,255,255,0.05) !important;
        border-color: rgba(255,255,255,0.15) !important;
        color: #e2e8f0 !important;
    }

    /* Section headers */
    .section-header {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #667eea;
        margin-bottom: 8px;
    }

    /* Hide Streamlit branding */
    #MainMenu, footer, header { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state defaults ────────────────────────────────────────────────────
def init_state():
    defaults = {
        "vectorstore": None,
        "qa_chain": None,
        "memory": None,
        "chat_history": [],      # list of {"role": "user"/"assistant", "content": ..., "sources": [...]}
        "num_chunks": 0,
        "num_docs": 0,
        "file_name": "",
        "db_ready": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        "<h1 style='font-size:1.5rem; font-weight:700; margin-bottom:4px;'>🧠 Chat with Files</h1>"
        "<p style='color:#94a3b8; font-size:0.82rem; margin-bottom:24px;'>RAG • LangChain • OpenAI</p>",
        unsafe_allow_html=True,
    )

    # ── API Keys ──────────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>🔑 API Keys</div>", unsafe_allow_html=True)
    openai_key = st.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        placeholder="sk-...",
        key="openai_key_input",
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Vector DB ─────────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>🗄️ Vector Database</div>", unsafe_allow_html=True)
    db_backend = st.selectbox(
        "Backend",
        options=["chroma", "mongodb"],
        format_func=lambda x: "🟢 ChromaDB (Local)" if x == "chroma" else "🍃 MongoDB Atlas",
        key="db_backend",
    )

    if db_backend == "mongodb":
        mongo_uri = st.text_input(
            "MongoDB URI",
            value=os.getenv("MONGODB_URI", ""),
            type="password",
            placeholder="mongodb+srv://...",
        )
        mongo_db = st.text_input("Database", value=os.getenv("MONGODB_DB_NAME", "rag_db"))
        mongo_col = st.text_input("Collection", value=os.getenv("MONGODB_COLLECTION", "rag_vectors"))
        mongo_idx = st.text_input("Index Name", value=os.getenv("MONGODB_INDEX_NAME", "vector_index"))
    st.markdown("<br>", unsafe_allow_html=True)

    # ── LLM Model ─────────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>🤖 LLM Model</div>", unsafe_allow_html=True)
    llm_model = st.selectbox(
        "Model",
        options=["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
        index=0,
        key="llm_model",
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Chunking Strategy ─────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>✂️ Chunk Strategy</div>", unsafe_allow_html=True)
    strategy = st.selectbox(
        "Strategy",
        options=["recursive", "overlapping", "fixed", "token", "semantic"],
        format_func=lambda s: {
            "recursive": "🔀 Recursive (Recommended)",
            "overlapping": "🔁 Overlapping",
            "fixed": "📐 Fixed Size",
            "token": "🪙 Token-based",
            "semantic": "🧬 Semantic (Slow)",
        }[s],
        key="chunk_strategy",
    )
    st.caption(get_strategy_description(strategy))

    chunk_size = st.slider("Chunk Size (chars)", 200, 4000, 1000, 100)
    chunk_overlap = st.slider(
        "Overlap (chars)",
        0, 800, 200, 50,
        disabled=(strategy in ["fixed", "semantic"]),
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Status indicator ──────────────────────────────────────────────────────
    if st.session_state.db_ready:
        st.markdown(
            f"<div class='status-bar'>✅ Ready — {st.session_state.file_name}<br>"
            f"<small>{st.session_state.num_chunks} chunks · {st.session_state.num_docs} pages</small></div>",
            unsafe_allow_html=True,
        )
    if st.session_state.db_ready:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑️ Clear & Reset"):
            for k in ["vectorstore","qa_chain","memory","chat_history",
                      "num_chunks","num_docs","file_name","db_ready"]:
                del st.session_state[k]
            init_state()
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN AREA
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    "<h1 style='font-size:2.2rem; font-weight:700; margin-bottom:4px;'>🧠 Chat with Your Files</h1>"
    "<p style='color:#94a3b8; margin-bottom:32px;'>Upload a document → embed it → ask anything about it</p>",
    unsafe_allow_html=True,
)

# ── Stats row ─────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(
        f"<div class='metric-card'><div class='value'>{st.session_state.num_docs}</div><div class='label'>Pages / Sections</div></div>",
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f"<div class='metric-card'><div class='value'>{st.session_state.num_chunks}</div><div class='label'>Chunks Indexed</div></div>",
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        f"<div class='metric-card'><div class='value'>{len(st.session_state.chat_history)}</div><div class='label'>Messages</div></div>",
        unsafe_allow_html=True,
    )
with col4:
    st.markdown(
        f"<div class='metric-card'><div class='value'>{'✅' if st.session_state.db_ready else '⏳'}</div><div class='label'>{'Ready' if st.session_state.db_ready else 'Awaiting File'}</div></div>",
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1 – FILE UPLOAD + PROCESSING
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.db_ready:
    st.markdown("### 📂 Step 1 — Upload Your Document")
    ext_list = ", ".join(SUPPORTED_EXTENSIONS.keys())
    uploaded = st.file_uploader(
        f"Supported formats: {ext_list}",
        type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
        key="file_uploader",
    )

    if uploaded:
        if not openai_key:
            st.error("⚠️ Please enter your OpenAI API key in the sidebar first.")
        else:
            if st.button("⚡ Process & Index Document"):
                with st.status("Processing document…", expanded=True) as status:

                    # 1. Load
                    st.write("📖 Loading document…")
                    docs = load_uploaded_file(uploaded)
                    st.write(f"   ✅ Loaded {len(docs)} page(s)/section(s)")

                    # 2. Chunk
                    st.write(f"✂️ Chunking with strategy: **{strategy}**…")
                    chunks = chunk_documents(
                        docs,
                        strategy=strategy,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        openai_api_key=openai_key,
                    )
                    st.write(f"   ✅ Created {len(chunks)} chunks")

                    # 3. Embed & store
                    st.write("🔢 Embedding chunks with OpenAI text-embedding-3-small…")
                    embeddings = get_embeddings(openai_key)

                    if db_backend == "chroma":
                        st.write("💾 Storing in ChromaDB (local)…")
                        vs = build_chroma_store(
                            chunks, embeddings,
                            persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"),
                        )
                    else:
                        st.write("☁️ Storing in MongoDB Atlas…")
                        vs = build_mongodb_store(
                            chunks, embeddings,
                            mongodb_uri=mongo_uri,
                            db_name=mongo_db,
                            collection_name=mongo_col,
                            index_name=mongo_idx,
                        )

                    st.write("🔗 Building QA chain with memory…")
                    chain, memory = build_qa_chain(vs, openai_key, model=llm_model)

                    # Save to session
                    st.session_state.vectorstore = vs
                    st.session_state.qa_chain = chain
                    st.session_state.memory = memory
                    st.session_state.num_chunks = len(chunks)
                    st.session_state.num_docs = len(docs)
                    st.session_state.file_name = uploaded.name
                    st.session_state.db_ready = True

                    status.update(label="✅ Document indexed! Start chatting →", state="complete")

                st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 – CHAT INTERFACE
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.markdown(f"### 💬 Chat — `{st.session_state.file_name}`")

    # Render history
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f"<div class='user-bubble'>🙋 {msg['content']}</div>",
                    unsafe_allow_html=True,
                )
            else:
                sources_html = ""
                for src in msg.get("sources", []):
                    sources_html += f"<span class='source-badge'>📄 {src}</span>"
                st.markdown(
                    f"<div class='assistant-bubble'>🧠 {msg['content']}"
                    + (f"<br><br>{sources_html}" if sources_html else "")
                    + "</div>",
                    unsafe_allow_html=True,
                )

    st.markdown("<br>", unsafe_allow_html=True)

    # Input
    with st.form(key="chat_form", clear_on_submit=True):
        user_input = st.text_input(
            "Ask something about the document…",
            placeholder="e.g. What is the main topic? Summarize chapter 2.",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Send ➤")

    if submitted and user_input.strip():
        with st.spinner("Thinking…"):
            result = st.session_state.qa_chain.invoke({"question": user_input})
            answer = result.get("answer", "")

            # Deduplicate source pages
            source_docs = result.get("source_documents", [])
            sources = list({
                f"p.{d.metadata.get('page', d.metadata.get('row', '?')) + 1}"
                if isinstance(d.metadata.get("page"), int)
                else d.metadata.get("source_filename", "doc")
                for d in source_docs
            })

        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.session_state.chat_history.append({"role": "assistant", "content": answer, "sources": sources})
        st.rerun()
