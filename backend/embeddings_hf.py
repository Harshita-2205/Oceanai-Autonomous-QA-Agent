# backend/embeddings_hf.py
import os
import json
from typing import List, Dict
import numpy as np
from transformers import AutoTokenizer, AutoModel
import faiss
from tqdm import tqdm
import torch

KB_DIR = os.path.join(os.path.dirname(__file__), "kb_store")
os.makedirs(KB_DIR, exist_ok=True)

INDEX_PATH = os.path.join(KB_DIR, "faiss.index")
META_PATH = os.path.join(KB_DIR, "metadata.jsonl")

# Choose HF model here:
HF_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # change if you want larger
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load tokenizer + model once
tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_NAME, use_fast=True)
model = AutoModel.from_pretrained(HF_MODEL_NAME).to(DEVICE)
model.eval()

# model output dimension (we infer it from the model)
# To avoid importing sentence-transformers, we'll compute embedding dim from a dummy forward pass
def _infer_dim() -> int:
    t = tokenizer("hello world", return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        out = model(**t, return_dict=True)
    # many sentence-transformer models put embeddings in last_hidden_state; we'll pool below
    hidden = out.last_hidden_state  # (1, seq_len, hidden_dim)
    return hidden.size(-1)

EMB_DIM = _infer_dim()


def _mean_pooling(model_output, attention_mask):
    """
    Mean pooling as used by sentence-transformers:
    - take token embeddings (last_hidden_state)
    - multiply by attention mask
    - sum and divide by number of valid tokens
    """
    token_embeddings = model_output.last_hidden_state  # (batch, seq_len, dim)
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = input_mask_expanded.sum(dim=1)
    sum_mask[sum_mask == 0] = 1e-9
    return sum_embeddings / sum_mask


def embed_texts_hf(texts: List[str], batch_size: int = 32) -> np.ndarray:
    """
    Embed a list of texts using HF model + mean pooling.
    Returns numpy array of shape (n, EMB_DIM) dtype float32, normalized to unit length.
    """
    if not texts:
        return np.zeros((0, EMB_DIM), dtype="float32")

    all_embs = []
    n = len(texts)
    for i in tqdm(range(0, n, batch_size), desc="Embedding batches"):
        batch_texts = texts[i : i + batch_size]
        encoded = tokenizer(batch_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        input_ids = encoded["input_ids"].to(DEVICE)
        attention_mask = encoded["attention_mask"].to(DEVICE)

        with torch.no_grad():
            model_output = model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            embeddings = _mean_pooling(model_output, attention_mask)  # (batch, dim)
            # convert to cpu numpy float32
            emb_np = embeddings.cpu().numpy().astype("float32")
            # normalize
            norms = np.linalg.norm(emb_np, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            emb_np = emb_np / norms
            all_embs.append(emb_np)

    if all_embs:
        all_embs = np.vstack(all_embs)
    else:
        all_embs = np.zeros((0, EMB_DIM), dtype="float32")

    return all_embs


# The rest of the file can reuse earlier FAISS helpers (create index, save/load, metadata)
def _init_faiss_index(dim: int = EMB_DIM) -> faiss.IndexFlatIP:
    return faiss.IndexFlatIP(dim)

def _save_index(index: faiss.Index, path: str = INDEX_PATH):
    faiss.write_index(index, path)

def _load_index(path: str = INDEX_PATH) -> faiss.Index:
    return faiss.read_index(path)

def _append_metadata(rows: List[Dict], path: str = META_PATH):
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

def _load_metadata(path: str = META_PATH) -> List[Dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
    return rows


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def build_kb_from_documents_hf(docs: List[Dict], chunk_size: int = 600, overlap: int = 100) -> Dict:
    texts = []
    metadatas = []
    for doc in docs:
        src = doc.get("source", "unknown")
        text = doc.get("text", "") or ""
        start = 0
        for chunk in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
            end = start + len(chunk)
            texts.append(chunk)
            metadatas.append({
                "source": src,
                "start_char": start,
                "end_char": end,
                "text": chunk
            })
            start += len(chunk) - overlap if len(chunk) > overlap else len(chunk)

    if not texts:
        return {"status": "no_chunks", "num_chunks": 0}

    embeddings = embed_texts_hf(texts)

    # load or create index
    if os.path.exists(INDEX_PATH):
        index = _load_index(INDEX_PATH)
    else:
        index = _init_faiss_index(EMB_DIM)

    index.add(embeddings.astype("float32"))
    _save_index(index, INDEX_PATH)

    # persist metadata
    existing_count = 0
    if os.path.exists(META_PATH):
        with open(META_PATH, "r", encoding="utf-8") as fh:
            for _ in fh:
                existing_count += 1

    rows_to_write = []
    for idx, meta in enumerate(metadatas):
        row_id = existing_count + idx
        row = {"id": row_id, **meta}
        rows_to_write.append(row)

    _append_metadata(rows_to_write, META_PATH)

    return {"status": "ok", "added_chunks": len(texts), "total_chunks": existing_count + len(texts)}


def query_kb_hf(query: str, top_k: int = 5) -> List[Dict]:
    if not os.path.exists(INDEX_PATH):
        return []

    index = _load_index(INDEX_PATH)
    q_emb = embed_texts_hf([query])  # returns (1, dim)
    D, I = index.search(q_emb.astype("float32"), top_k)
    D = D[0].tolist()
    I = I[0].tolist()

    metadata = _load_metadata()
    results = []
    for score, idx in zip(D, I):
        if idx < 0:
            continue
        if idx < len(metadata):
            meta = metadata[idx].copy()
            meta["score"] = float(score)
            results.append(meta)
        else:
            results.append({"id": idx, "score": float(score)})
    return results
