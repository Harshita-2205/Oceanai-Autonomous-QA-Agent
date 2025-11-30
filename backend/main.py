# backend/main.py
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import shutil
import json

# Import parsing helpers (Phase 1)
from file_parsers import (
    extract_text_from_pdf,
    extract_text_from_html,
    extract_text_from_json,
    extract_text_from_plain,
)

# Import HF embedding KB functions (Phase 2)
# These are the functions from embeddings_hf.py
from embeddings_hf import (
    build_kb_from_documents_hf as build_kb_from_documents,
    query_kb_hf as query_kb,
)

BASE_DIR = os.path.dirname(__file__)
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(title="Autonomous QA Agent - Backend")

# Allow CORS for local Streamlit / frontends (restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)


@app.get("/")
async def root():
    return {"status": "ok", "message": "QA Agent backend running"}


@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...)):
    """
    Accept multiple uploaded support documents and checkout.html.
    Saves files into backend/uploads/ and returns a text preview for each file.
    """
    summaries = []
    for upload in files:
        try:
            filename = os.path.basename(upload.filename)
            save_path = os.path.join(UPLOAD_DIR, filename)

            # Save uploaded file to disk
            with open(save_path, "wb") as f:
                content = await upload.read()
                f.write(content)

            # Extract text based on extension
            ext = filename.split(".")[-1].lower()
            if ext == "pdf":
                text = extract_text_from_pdf(save_path)
            elif ext in ("html", "htm"):
                text = extract_text_from_html(content)
            elif ext == "json":
                text = extract_text_from_json(content)
            else:
                text = extract_text_from_plain(content)

            preview = text[:1000].strip()
            summaries.append({
                "filename": filename,
                "saved_path": save_path,
                "num_chars": len(text),
                "preview": preview
            })
        except Exception as e:
            summaries.append({
                "filename": getattr(upload, "filename", "unknown"),
                "error": str(e)
            })

    return {"status": "done", "files_processed": len(summaries), "summaries": summaries}


@app.get("/files")
async def list_files():
    """List uploaded files (filenames only)."""
    files = sorted(os.listdir(UPLOAD_DIR))
    return {"files": files}


@app.post("/build_kb")
async def build_kb_from_uploads(chunk_size: int = 600, overlap: int = 100):
    """
    Build the KB by reading all files in backend/uploads/.
    Uses file_parsers to extract text and then calls build_kb_from_documents (HF pipeline).
    """
    docs = []

    # read all files saved in UPLOAD_DIR
    for fname in os.listdir(UPLOAD_DIR):
        path = os.path.join(UPLOAD_DIR, fname)
        ext = fname.split(".")[-1].lower()
        try:
            with open(path, "rb") as fh:
                raw = fh.read()

            if ext == "pdf":
                text = extract_text_from_pdf(path)
            elif ext in ("html", "htm"):
                text = extract_text_from_html(raw)
            elif ext == "json":
                text = extract_text_from_json(raw)
            else:
                text = extract_text_from_plain(raw)

            docs.append({"source": fname, "text": text})
        except Exception as e:
            # continue but record an error doc entry
            docs.append({"source": fname, "text": f"[ERROR reading file] {str(e)}"})

    if not docs:
        raise HTTPException(status_code=400, detail="No documents found in uploads/ to build KB")

    result = build_kb_from_documents(docs, chunk_size=chunk_size, overlap=overlap)
    return result


@app.post("/query_kb")
async def query_kb_endpoint(payload: dict):
    """
    Query the KB. Expects JSON body:
    { "query": "your question here", "top_k": 5 }
    """
    query = payload.get("query")
    if not query:
        raise HTTPException(status_code=400, detail="Missing 'query' in request body")
    top_k = int(payload.get("top_k", 5))

    results = query_kb(query, top_k=top_k)
    return {"query": query, "top_k": top_k, "results": results}


@app.post("/clear_kb")
async def clear_kb():
    """
    Utility: clears KB index and metadata files from embeddings_hf.KB_DIR.
    Useful if you change embedding model or want to rebuild from scratch.
    """
    # embeddings_hf stores index and metadata in kb_store within backend/
    kb_store = os.path.join(BASE_DIR, "kb_store")
    removed = []
    errors = []
    if os.path.exists(kb_store):
        for fname in os.listdir(kb_store):
            path = os.path.join(kb_store, fname)
            try:
                if os.path.isfile(path):
                    os.remove(path)
                    removed.append(fname)
                else:
                    shutil.rmtree(path)
                    removed.append(fname)
            except Exception as e:
                errors.append({"file": fname, "error": str(e)})
    else:
        return {"status": "ok", "message": "No kb_store present"}

    return {"status": "ok", "removed": removed, "errors": errors}


# add near other imports
from test_agent import generate_test_cases

# then the endpoint
@app.post("/generate_test_cases")
async def generate_test_cases_endpoint(payload: dict):
    """
    Expects JSON body: { "query": "...", "top_k": 6, "max_cases": 20 }
    """
    query = payload.get("query")
    if not query:
        raise HTTPException(status_code=400, detail="Missing 'query' in request body")
    top_k = int(payload.get("top_k", 6))
    max_cases = int(payload.get("max_cases", 20))

    result = generate_test_cases(query=query, top_k=top_k, max_cases=max_cases)
    return result

# add import at top of main.py
from script_agent import generate_selenium_script_for_testcase

# new endpoint
@app.post("/generate_script")
async def generate_script_endpoint(payload: dict):
    """
    Expects JSON body:
    {
      "testcase": { ... }   # one test case object from generate_test_cases(parsed)
    }
    """
    testcase = payload.get("testcase")
    if not testcase:
        raise HTTPException(status_code=400, detail="Missing 'testcase' in request body")

    uploads_dir = UPLOAD_DIR  # uses same uploads dir as ingestion
    result = generate_selenium_script_for_testcase(testcase, uploads_dir)
    return result


@app.get("/health")
async def health():
    """Simple health check endpoint."""
    # optionally check existence of KB files and uploaded files
    kb_store = os.path.join(BASE_DIR, "kb_store")
    has_kb = os.path.exists(os.path.join(kb_store, "faiss.index")) and os.path.exists(os.path.join(kb_store, "metadata.jsonl"))
    uploaded = sorted(os.listdir(UPLOAD_DIR))
    return {"ok": True, "has_kb": has_kb, "uploads": uploaded}
