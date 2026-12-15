import html
import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from rag_core import (EmbeddingManager, RAGRetriever, VectorStore, load_pdf,
                      split_documents, stream_answer)

load_dotenv()

st.set_page_config(page_title="Ask your documents", page_icon="📚", layout="wide")

# ---------------------------------------------------------------- styling
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

:root{
  --ink:#1B1F3B; --muted:#6B7088; --line:#E3E5EF; --paper:#F5F6FA;
  --accent:#5B5BD6; --accent-soft:#ECECFB; --good:#1FA67A; --mid:#E0A100; --low:#C8CBD9;
}
html, body, [class*="css"], .stApp { font-family:'Manrope',system-ui,sans-serif; color:var(--ink); }
.stApp { background:var(--paper); }
#MainMenu, footer, header[data-testid="stHeader"] { visibility:hidden; height:0; }
.block-container { padding-top:1.6rem; max-width:980px; }

/* sidebar */
[data-testid="stSidebar"]{ background:#fff; border-right:1px solid var(--line); }
[data-testid="stSidebar"] h3{ font-size:.95rem; font-weight:700; margin:.4rem 0 .2rem; }
[data-testid="stFileUploaderDropzone"]{ border:1.5px dashed #BFC2DA; border-radius:14px; background:var(--paper); }

/* hero */
.hero{ background:var(--ink); color:#fff; border-radius:22px; padding:30px 34px; margin-bottom:18px; }
.hero h1{ font-size:2.1rem; font-weight:800; letter-spacing:-.02em; margin:0 0 6px; color:#fff; }
.hero p{ margin:0; color:#B9BDDA; font-size:1rem; max-width:560px; line-height:1.5; }
.stats{ display:flex; gap:10px; flex-wrap:wrap; margin-top:18px; }
.pill{ background:rgba(255,255,255,.09); border:1px solid rgba(255,255,255,.14);
       color:#E8EAFB; padding:6px 14px; border-radius:999px; font-size:.82rem; font-weight:600; }
.pill b{ color:#fff; }

/* empty state */
.empty{ background:#fff; border:1px solid var(--line); border-radius:18px; padding:26px 28px; }
.empty h3{ margin:0 0 8px; font-size:1.15rem; }
.empty ol{ margin:0; padding-left:1.2rem; color:var(--muted); line-height:1.9; }

/* chat */
[data-testid="stChatMessage"]{ background:#fff; border:1px solid var(--line); border-radius:18px; padding:16px 18px; }
[data-testid="stChatInput"] textarea{ font-family:'Manrope',sans-serif; }

/* sources */
.src-title{ font-size:.82rem; font-weight:700; color:var(--muted); margin:14px 0 8px; }
.src{ border:1px solid var(--line); border-radius:14px; padding:12px 14px; margin-bottom:8px; background:#FCFCFE; }
.src-head{ display:flex; align-items:center; gap:10px; font-size:.84rem; font-weight:700; }
.src-n{ background:var(--accent-soft); color:var(--accent); width:22px; height:22px; border-radius:7px;
        display:inline-flex; align-items:center; justify-content:center; font-size:.76rem; flex:none; }
.src-meta{ color:var(--muted); font-weight:500; }
.bar{ margin-left:auto; display:flex; align-items:center; gap:8px; font-size:.78rem; font-weight:700; }
.bar-track{ width:84px; height:6px; background:#ECEEF5; border-radius:99px; overflow:hidden; }
.bar-fill{ height:100%; border-radius:99px; }
.src-text{ margin-top:8px; color:#4A4F68; font-size:.85rem; line-height:1.55; }

/* buttons */
.stButton>button{ border-radius:12px; border:1px solid var(--line); font-weight:600; font-family:'Manrope',sans-serif; }
.stButton>button[kind="primary"]{ background:var(--accent); border-color:var(--accent); color:#fff; }
.stButton>button:focus-visible{ outline:2px solid var(--accent); outline-offset:2px; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Loading embedding model…")
def get_embedder():
    return EmbeddingManager()


@st.cache_resource
def get_store():
    return VectorStore()


embedder = get_embedder()
store = get_store()
retriever = RAGRetriever(store, embedder)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Your documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True, label_visibility="collapsed")

    chunk_size = st.session_state.get("chunk_size", 800)
    chunk_overlap = st.session_state.get("chunk_overlap", 150)

    if st.button("Add to knowledge base", type="primary", use_container_width=True, disabled=not files):
        with st.status("Indexing documents…", expanded=True) as status:
            for f in files:
                st.write(f"Reading {f.name}")
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(f.getbuffer())
                    tmp_path = tmp.name
                try:
                    pages = load_pdf(tmp_path, f.name)
                    chunks = split_documents(pages, chunk_size, chunk_overlap)
                    vectors = embedder.generate_embeddings([c.page_content for c in chunks])
                    store.add_documents(chunks, vectors)
                    st.write(f"✓ {f.name}: {len(pages)} pages, {len(chunks)} chunks")
                finally:
                    os.unlink(tmp_path)
            status.update(label="Knowledge base updated", state="complete", expanded=False)
        st.rerun()

    sources = store.list_sources()
    if sources:
        st.markdown("### Indexed files")
        for name, n in sources.items():
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"**{html.escape(name)}**  \n<span style='color:#6B7088;font-size:.8rem'>{n} chunks</span>",
                        unsafe_allow_html=True)
            if c2.button("✕", key=f"del_{name}", help=f"Remove {name}"):
                store.delete_source(name)
                st.rerun()

    st.markdown("### Answer settings")
    top_k = st.slider("Passages to retrieve", 1, 10, 4)
    threshold = st.slider("Minimum similarity", 0.0, 0.9, 0.2, 0.05,
                          help="Passages scoring below this are ignored.")
    temperature = st.slider("Creativity", 0.0, 1.0, 0.1, 0.05)

    with st.expander("Chunking & model"):
        st.session_state["chunk_size"] = st.number_input("Chunk size", 200, 2000, chunk_size, 50)
        st.session_state["chunk_overlap"] = st.number_input("Chunk overlap", 0, 500, chunk_overlap, 25)
        st.caption("Applies to files added from now on.")
        model_name = st.text_input("Groq model", "openai/gpt-oss-120b")
        api_key = st.text_input("Groq API key", value=os.getenv("GROQ_API_KEY", ""), type="password",
                                help="Or set GROQ_API_KEY in your .env file.")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if sources and st.button("Delete all documents", use_container_width=True):
        store.clear()
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------- hero
n_files, n_chunks = len(sources), store.count()
st.markdown(
    f"""
<div class="hero">
  <h1>Ask your documents</h1>
  <p>Upload PDFs, ask questions in plain language, and get answers with the exact passages they came from.</p>
  <div class="stats">
    <span class="pill"><b>{n_files}</b> files</span>
    <span class="pill"><b>{n_chunks}</b> passages indexed</span>
    <span class="pill">Embeddings: <b>all-MiniLM-L6-v2</b></span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- helpers
def score_color(s: float) -> str:
    return "var(--good)" if s >= 0.5 else "var(--mid)" if s >= 0.3 else "var(--low)"


def render_sources(docs):
    if not docs:
        return
    st.markdown(f'<div class="src-title">Sources ({len(docs)})</div>', unsafe_allow_html=True)
    for d in docs:
        m, s = d["metadata"], max(0.0, min(1.0, d["score"]))
        snippet = html.escape(d["content"][:420]) + ("…" if len(d["content"]) > 420 else "")
        st.markdown(
            f"""
<div class="src">
  <div class="src-head">
    <span class="src-n">{d['rank']}</span>
    <span>{html.escape(m['source_file'])} <span class="src-meta">· page {m['page']}</span></span>
    <span class="bar"><span class="bar-track"><span class="bar-fill" style="width:{s*100:.0f}%;background:{score_color(s)}"></span></span>{s:.0%} match</span>
  </div>
  <div class="src-text">{snippet}</div>
</div>""",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------- chat
if "messages" not in st.session_state:
    st.session_state.messages = []

if n_chunks == 0:
    st.markdown(
        """
<div class="empty">
  <h3>Start by adding a document</h3>
  <ol>
    <li>Upload one or more PDFs in the sidebar.</li>
    <li>Select <b>Add to knowledge base</b> and wait for indexing to finish.</li>
    <li>Ask a question below.</li>
  </ol>
</div>""",
        unsafe_allow_html=True,
    )
else:
    if not st.session_state.messages:
        st.caption("Try one of these")
        starters = ["Summarize the main points of these documents",
                    "What are the key terms or definitions?",
                    "List any dates, numbers, or deadlines mentioned"]
        cols = st.columns(len(starters))
        for col, q in zip(cols, starters):
            if col.button(q, use_container_width=True):
                st.session_state.pending = q
                st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "📚"):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"])

prompt = st.chat_input("Ask something about your documents…", disabled=(n_chunks == 0))
prompt = prompt or st.session_state.pop("pending", None)

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="📚"):
        if not api_key:
            answer, docs = "Add your Groq API key in **Chunking & model** (sidebar) or in a `.env` file.", []
            st.warning(answer)
        else:
            with st.spinner("Searching your documents…"):
                docs = retriever.retrieve(prompt, top_k=top_k, score_threshold=threshold)
            if not docs:
                answer = ("I couldn't find anything relevant in the uploaded documents. "
                          "Try rephrasing, or lower **Minimum similarity** in the sidebar.")
                st.markdown(answer)
            else:
                llm = ChatGroq(api_key=api_key, model=model_name, temperature=temperature, max_tokens=1000)
                try:
                    answer = st.write_stream(stream_answer(llm, prompt, docs))
                except Exception as e:
                    answer = f"The language model request failed: `{e}`"
                    st.error(answer)
                    docs = []
                render_sources(docs)
        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": docs})