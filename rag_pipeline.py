import os
import time
import hashlib
import json
import logging
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from sentence_transformers import CrossEncoder
from huggingface_hub import InferenceClient
from monitoring.monitor import log_qa

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

VECTOR_STORE_DIR = "vector_store"
DOCUMENTS_DIR    = "documents"
CACHE_FILE       = "monitoring/qa_cache.json"

# --- Cached singletons (loaded once, reused everywhere) ---
_embeddings_cache = None
_reranker_cache   = None


def get_embeddings():
    global _embeddings_cache
    if _embeddings_cache is None:
        logging.info("Loading embedding model (first time only)...")
        _embeddings_cache = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            encode_kwargs={"batch_size": 64},
        )
    return _embeddings_cache


def get_reranker():
    global _reranker_cache
    if _reranker_cache is None:
        logging.info("Loading reranker model (first time only)...")
        _reranker_cache = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker_cache


# --- 1. Load & split documents ---
def load_and_split_documents(pdf_paths):
    """Accepts either a single path (str) or a list of paths."""
    if isinstance(pdf_paths, str):
        pdf_paths = [pdf_paths]

    all_chunks = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,       # bigger chunks = fewer total chunks to embed/search
        chunk_overlap=70,
    )

    for pdf_path in pdf_paths:
        logging.info(f"Loading {pdf_path}")
        loader    = PyPDFLoader(pdf_path)
        documents = loader.load()

        for doc in documents:
            doc.metadata["source_file"] = os.path.basename(pdf_path)

        chunks = splitter.split_documents(documents)
        all_chunks.extend(chunks)
        logging.info(f"  → {len(chunks)} chunks from {pdf_path}")

    logging.info(f"Total: {len(all_chunks)} chunks from {len(pdf_paths)} document(s)")
    return all_chunks


# --- 2. Create / load vector store ---
def build_vector_store(chunks, persist_dir=VECTOR_STORE_DIR, force_rebuild=False):
    """Builds a new vector store, or loads the existing one if present and not forced."""
    if not force_rebuild and os.path.exists(persist_dir) and os.listdir(persist_dir):
        logging.info(f"Found existing vector store at {persist_dir}, loading it instead of rebuilding")
        return load_vector_store(persist_dir)

    embeddings = get_embeddings()
    vector_db  = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    logging.info(f"Vector store saved to {persist_dir}")
    return vector_db


def load_vector_store(persist_dir=VECTOR_STORE_DIR):
    embeddings = get_embeddings()
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)


# --- 3. LLM ---
def get_llm_client():
    return InferenceClient(
        token=os.environ.get("HF_TOKEN"),
    )


def ask_llm(client, prompt, max_tokens=200):
    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-72B-Instruct",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.3,
    )
    return response.choices[0].message.content


def rerank(question, docs, top_n=3):
    reranker_model = get_reranker()
    pairs  = [[question, doc.page_content] for doc in docs]
    scores = reranker_model.predict(pairs)
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, score in ranked[:top_n]]


# --- 4. Simple answer cache ---
def _cache_key(question):
    return hashlib.md5(question.lower().strip().encode()).hexdigest()


def get_cached_answer(question):
    if not os.path.exists(CACHE_FILE):
        return None
    with open(CACHE_FILE) as f:
        cache = json.load(f)
    return cache.get(_cache_key(question))


def set_cached_answer(question, result):
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            cache = json.load(f)
    cache[_cache_key(question)] = result
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)


# --- 5. RAG query ---
def query_rag(vector_db, client, question, k=6, top_n=3, use_reranker=True, use_cache=True):
    # Check cache first — instant return if we've answered this before
    if use_cache:
        cached = get_cached_answer(question)
        if cached:
            logging.info("Cache hit — returning instantly")
            return cached

    start = time.time()

    retriever     = vector_db.as_retriever(search_kwargs={"k": k})
    relevant_docs = retriever.invoke(question)

    if use_reranker and len(relevant_docs) > top_n:
        relevant_docs = rerank(question, relevant_docs, top_n=top_n)

    context = "\n\n".join([doc.page_content for doc in relevant_docs])

    prompt = f"""Answer the question based only on the context below. If the answer isn't in the context, say "I don't know based on the provided document."

Context:
{context}

Question: {question}"""

    answer  = ask_llm(client, prompt)
    sources = [
        f"{doc.metadata.get('source_file', 'unknown')} - page {doc.metadata.get('page', '?')}"
        for doc in relevant_docs
    ]
    latency = time.time() - start

    log_qa(question, answer, sources, latency, len(relevant_docs))

    result = {
        "answer": answer,
        "sources": sources,
        "context_used": context[:300] + "...",
    }

    if use_cache:
        set_cached_answer(question, result)

    return result


# --- 6. Main (test script) ---
if __name__ == "__main__":
    pdf_paths = [
        "documents/sample1.pdf",
        "documents/sample2.pdf",
    ]

    missing = [p for p in pdf_paths if not os.path.exists(p)]
    if missing:
        logging.error(f"Missing files: {missing}")
    else:
        chunks    = load_and_split_documents(pdf_paths)
        vector_db = build_vector_store(chunks)
        llm       = get_llm_client()

        question = "what is Ohm's law?"
        result   = query_rag(vector_db, llm, question)

        print(f"\nQuestion: {question}")
        print(f"Answer: {result['answer']}")
        print(f"Sources: {result['sources']}")