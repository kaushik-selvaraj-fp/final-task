"""
embedder.py  —  BGE-M3 embedding for corpus and queries.

BGE-M3 is a single model that produces THREE vector types simultaneously:
  dense_vecs      → 1024-dim float vector  (semantic similarity)
  lexical_weights → sparse dict {token_id: weight}  (exact term matching)
  colbert_vecs    → multi-vector  (token-level interaction)  ← not used in POC

For our hybrid RAG pipeline we use:
  corpus  → encode_corpus()  → dense + sparse
  query   → encode_queries() → dense + sparse
  (BGE-M3 uses different internal logic for queries vs documents)

Install:
  pip install FlagEmbedding
  pip install torch   (CPU version is fine for POC)
"""

import json
import os
from pathlib import Path
from FlagEmbedding import BGEM3FlagModel


# ── CONFIG ────────────────────────────────────────────────────────────────────

MODEL_NAME  = "BAAI/bge-m3"   # downloads ~2.2GB on first run, cached after
BATCH_SIZE  = 8                # keep low for CPU / Kaggle free tier
MAX_LENGTH  = 512              # 10-Q chunks are rarely longer than this
USE_FP16    = False            # True only if you have a GPU


# ── SINGLETON MODEL LOADER ────────────────────────────────────────────────────
# Load once, reuse everywhere — avoids re-downloading on every call

_model = None

def get_model() -> BGEM3FlagModel:
    """
    Return the BGE-M3 model, loading it only on the first call.
    Subsequent calls return the cached instance.
    """
    global _model
    if _model is None:
        print(f"Loading BGE-M3 model: {MODEL_NAME} ...")
        _model = BGEM3FlagModel(
            MODEL_NAME,
            use_fp16=USE_FP16,   # fp16 = faster on GPU, keep False on CPU
        )
        print("Model loaded.\n")
    return _model


# ── SPARSE VECTOR CONVERTER ───────────────────────────────────────────────────

def lexical_weights_to_sparse(lexical_weights: dict) -> dict:
    """
    Convert BGE-M3 lexical_weights output to Milvus Lite sparse format.

    BGE-M3 returns:  { "token_id_str": weight_float, ... }
    Milvus needs:    { "indices": [int, ...], "values": [float, ...] }
    """
    indices = [int(k)   for k in lexical_weights.keys()]
    values  = [float(v) for v in lexical_weights.values()]
    return {"indices": indices, "values": values}


# ── CORPUS EMBEDDER ───────────────────────────────────────────────────────────

def embed_corpus(texts: list, is_table: bool = False) -> list[dict]:
    """
    Embed a list of document chunks (corpus side).

    Uses encode_corpus() — BGE-M3 treats documents differently from queries
    internally (no instruction prefix added for documents).

    Returns list of:
      {
        "dense":  [float, ...]        # 1024-dim vector
        "sparse": {"indices": [...],  # token ids
                   "values":  [...]}  # term weights
      }
    """
    if is_table:
        # Serialize each table to a JSON string so the full structure is
        # embedded as one unit without splitting rows/columns.
        texts = [
            json.dumps(t, ensure_ascii=False) if isinstance(t, (dict, list)) else str(t)
            for t in texts
        ]

    model = get_model()

    print(f"  Embedding {len(texts)} {'table' if is_table else 'text'} chunks "
          f"(batch_size={BATCH_SIZE}) ...")

    output = model.encode_corpus(
        texts,
        batch_size          = BATCH_SIZE,
        max_length          = MAX_LENGTH,
        return_dense        = True,
        return_sparse       = True,
        return_colbert_vecs = False,   # not needed for POC
    )

    dense_vecs      = output["dense_vecs"]       # np.ndarray (N, 1024)
    lexical_weights = output["lexical_weights"]  # list of dicts

    results = []
    for i in range(len(texts)):
        results.append({
            "dense":  dense_vecs[i].tolist(),
            "sparse": lexical_weights_to_sparse(lexical_weights[i]),
        })

    print(f"  Done. Dense dim={len(results[0]['dense'])}  "
          f"Sparse tokens={len(results[0]['sparse']['indices'])}\n")

    return results


# ── QUERY EMBEDDER ────────────────────────────────────────────────────────────

def embed_query(query: str) -> dict:
    """
    Embed a single user query (query side).

    Uses encode_queries() — BGE-M3 adds an internal instruction prefix
    for queries to improve retrieval quality.

    Returns:
      {
        "dense":  [float, ...]        # 1024-dim vector
        "sparse": {"indices": [...],
                   "values":  [...]}
      }
    """
    model = get_model()

    output = model.encode_queries(
        [query],                       # always pass as list
        batch_size          = 1,
        max_length          = 512,
        return_dense        = True,
        return_sparse       = True,
        return_colbert_vecs = False,
    )

    dense_vecs      = output["dense_vecs"]
    lexical_weights = output["lexical_weights"]

    return {
        "dense":  dense_vecs[0].tolist(),
        "sparse": lexical_weights_to_sparse(lexical_weights[0]),
    }


def create_embedding():
    output_dir = r"C:\mycode\interview-task\output"
    text_documents = []
    table_documents = []

    for filename in os.listdir(output_dir):
        if not filename.endswith(".json"):
            continue

        filepath = os.path.join(output_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        metadata = data.get("metadata", {})
        texts: list[str] = []
        tables: list = []

        for element in data.get("elements", []):
            if element.get("type") == "text":
                texts.append(element.get("content", ""))
            elif element.get("type") == "table":
                tables.append(element.get("content", {}))

        text_corpus_embeddings = embed_corpus(texts) if texts else []
        table_corpus_embeddings = embed_corpus(tables, is_table=True) if tables else []

        for content, emb in zip(texts, text_corpus_embeddings):
            text_documents.append({
                "content": content,
                "embedding": emb,
                "year": metadata.get("year"),
                "quarter": metadata.get("quarter"),
                "ticker": metadata.get("ticker"),
            })

        for content, emb in zip(tables, table_corpus_embeddings):
            table_documents.append({
                "content": content,
                "embedding": emb,
                "year": metadata.get("year"),
                "quarter": metadata.get("quarter"),
                "ticker": metadata.get("ticker"),
            })

    return text_documents, table_documents


if __name__ == "__main__":
    create_embedding()