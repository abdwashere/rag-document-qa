import os
import shutil
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from rag_pipeline import (
    load_and_split_documents,
    build_vector_store,
    load_vector_store,
    get_llm_client,
    query_rag,
)

app = FastAPI(title="RAG Document Q&A")

UPLOAD_DIR = "documents"
VECTOR_STORE_DIR = "vector_store"

# Load LLM client once at startup (cheap, no model download)
llm_client = get_llm_client()

# Keep track of the currently loaded vector store + uploaded files in memory
current_vector_db = None
uploaded_files = []


@app.get("/")
def root():
    return {"message": "RAG Document Q&A API is running!"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/documents")
def list_documents():
    return {"uploaded_files": uploaded_files}


@app.post("/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    """Upload one or more PDFs, process them, and (re)build the vector store."""
    global current_vector_db, uploaded_files

    try:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        saved_paths = []

        for file in files:
            file_path = os.path.join(UPLOAD_DIR, file.filename)
            with open(file_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            saved_paths.append(file_path)
            if file.filename not in uploaded_files:
                uploaded_files.append(file.filename)

        chunks = load_and_split_documents(saved_paths)
        current_vector_db = build_vector_store(chunks, persist_dir=VECTOR_STORE_DIR)

        return JSONResponse({
            "message": f"{len(saved_paths)} document(s) processed successfully",
            "files": [os.path.basename(p) for p in saved_paths],
            "chunks_created": len(chunks),
            "total_documents_in_store": len(uploaded_files),
        })

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/ask")
async def ask_question(question: str = Form(...)):
    """Ask a question about the currently uploaded document(s)."""
    global current_vector_db

    if current_vector_db is None:
        try:
            current_vector_db = load_vector_store(VECTOR_STORE_DIR)
        except Exception:
            return JSONResponse(
                {"error": "No documents uploaded yet. Use /upload first."},
                status_code=400
            )

    try:
        result = query_rag(current_vector_db, llm_client, question)
        return JSONResponse({
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)