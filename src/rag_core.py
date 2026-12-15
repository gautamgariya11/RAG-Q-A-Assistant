"""RAG backend: the same pipeline as loader.ipynb, packaged for the Streamlit app."""
import os
import uuid
from collections import Counter
from typing import Any, Dict, Iterator, List

import chromadb
import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


# ---------- Ingest ----------
def load_pdf(path: str, display_name: str) -> List[Document]:
    """Load one PDF (one Document per page) and tag it with a readable file name."""
    docs = PyPDFLoader(path).load()
    for d in docs:
        d.metadata = {
            "source_file": display_name,
            "page": int(d.metadata.get("page", 0)) + 1,  # 1-based for humans
        }
    return docs


def split_documents(documents: List[Document], chunk_size: int = 800, chunk_overlap: int = 150) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    counters: Dict[Any, int] = {}
    for c in chunks:
        key = (c.metadata["source_file"], c.metadata["page"])
        counters[key] = counters.get(key, 0) + 1
        c.metadata["chunk_index"] = counters[key]
    return chunks


# ---------- Embeddings ----------
class EmbeddingManager:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, texts: List[str], show_progress: bool = False) -> np.ndarray:
        return self.model.encode(texts, show_progress_bar=show_progress)


# ---------- Vector store ----------
class VectorStore:
    def __init__(self, collection_name: str = "rag_documents", persist_directory: str = "./data/vector_store"):
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_directory)
        # cosine space so that similarity = 1 - distance is a real cosine similarity
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self.collection.count()

    def add_documents(self, documents: List[Document], embeddings: np.ndarray) -> None:
        # Re-uploading a file replaces its old chunks instead of duplicating them
        for name in {d.metadata["source_file"] for d in documents}:
            self.collection.delete(where={"source_file": name})
        self.collection.add(
            ids=[f"doc_{uuid.uuid4().hex[:10]}_{i}" for i in range(len(documents))],
            embeddings=[e.tolist() for e in embeddings],
            metadatas=[dict(d.metadata) for d in documents],
            documents=[d.page_content for d in documents],
        )

    def list_sources(self) -> Dict[str, int]:
        """file name -> number of chunks"""
        if self.count() == 0:
            return {}
        metas = self.collection.get(include=["metadatas"])["metadatas"]
        return dict(Counter(m["source_file"] for m in metas))

    def delete_source(self, name: str) -> None:
        self.collection.delete(where={"source_file": name})

    def clear(self) -> None:
        ids = self.collection.get()["ids"]
        if ids:
            self.collection.delete(ids=ids)


# ---------- Retriever ----------
class RAGRetriever:
    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 4, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        if self.vector_store.count() == 0:
            return []
        q_emb = self.embedding_manager.generate_embeddings([query])[0]
        res = self.vector_store.collection.query(
            query_embeddings=[q_emb.tolist()],
            n_results=min(top_k, self.vector_store.count()),
        )
        out = []
        for i, (doc, meta, dist) in enumerate(zip(res["documents"][0], res["metadatas"][0], res["distances"][0])):
            score = 1 - dist
            if score >= score_threshold:
                out.append({"rank": i + 1, "content": doc, "metadata": meta, "score": score})
        return out


# ---------- Generation ----------
SYSTEM_PROMPT = (
    "You are a careful document assistant. Answer the question using ONLY the numbered context "
    "passages provided. Cite the passages you used like [1] or [2]. If the context does not contain "
    "the answer, say you could not find it in the uploaded documents. Be clear and concise; use short "
    "lists when they help."
)


def stream_answer(llm, query: str, docs: List[Dict[str, Any]]) -> Iterator[str]:
    context = "\n\n".join(
        f"[{d['rank']}] ({d['metadata']['source_file']}, p.{d['metadata']['page']})\n{d['content']}"
        for d in docs
    )
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", f"Context:\n{context}\n\nQuestion: {query}"),
    ]
    for chunk in llm.stream(messages):
        if chunk.content:
            yield chunk.content