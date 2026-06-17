import json
import shutil
from pathlib import Path
from pymilvus import DataType, MilvusClient
from embedder import create_embedding, embed_query
from pymilvus import DataType, Function, FunctionType, MilvusClient
from pymilvus import AnnSearchRequest

DB_PATH = "./demo.db"
DENSE_DIM = 1024


def _build_schema():
    schema = MilvusClient.create_schema(auto_id=True)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("content", DataType.VARCHAR, max_length=65535, enable_analyzer=True, enable_match=True)
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=DENSE_DIM)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("metadata", DataType.JSON)
    return schema


def _build_index_params(client):
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="dense",
        index_type="IVF_FLAT",
        metric_type="COSINE",
        params={"nlist": 128},
    )
    index_params.add_index(
        field_name="sparse",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
        params={},
    )
    return index_params


def _sparse_to_dict(sparse: dict) -> dict:
    return {int(idx): float(val) for idx, val in zip(sparse["indices"], sparse["values"])}


def setup_collections(name: str, client: MilvusClient) -> MilvusClient:
    schema = MilvusClient.create_schema(auto_id=True)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("year", DataType.INT64)
    schema.add_field("quarter", DataType.VARCHAR, max_length=10)
    schema.add_field("ticker", DataType.VARCHAR, max_length=20)
    schema.add_field("content", DataType.VARCHAR, max_length=65535, enable_analyzer=True, enable_match=True)
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=DENSE_DIM)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)

    client.create_collection(name, schema=schema)

    sparse_params = client.prepare_index_params()
    sparse_params.add_index(
        field_name="sparse",
        index_name=f"{name}_sparse_index",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
        params={},
    )
    client.create_index(name, sparse_params)

    dense_params = client.prepare_index_params()
    dense_params.add_index(
        field_name="dense",
        index_name=f"{name}_dense_index",
        index_type="AUTOINDEX",
        metric_type="IP",
    )
    client.create_index(name, dense_params)

    client.load_collection(name)
    return client

def insert_documents(client: MilvusClient, text_documents: list, table_documents: list):
    text_rows = [
        {
            "content": doc["content"],
            "dense": doc["embedding"]["dense"],
            "sparse": _sparse_to_dict(doc["embedding"]["sparse"]),
            "year": int(doc["year"]),
            "quarter": doc["quarter"],
            "ticker": doc["ticker"],
        }
        for doc in text_documents
    ]

    table_rows = [
        {
            "content": json.dumps(doc["content"], ensure_ascii=False) if isinstance(doc["content"], (dict, list)) else str(doc["content"]),
            "dense": doc["embedding"]["dense"],
            "sparse": _sparse_to_dict(doc["embedding"]["sparse"]),
            "year": int(doc["year"]),
            "quarter": doc["quarter"],
            "ticker": doc["ticker"],
        }
        for doc in table_documents
    ]

    if text_rows:
        client.insert("text_chunks", text_rows)
        print(f"Inserted {len(text_rows)} text rows into text_chunks")

    if table_rows:
        client.insert("table_chunks", table_rows)
        print(f"Inserted {len(table_rows)} table rows into table_chunks")

def perform_search(client: MilvusClient, query_text: str, collection_name: str, top_k: int = 5):
    client.load_collection(collection_name)
    query_embedding = embed_query(query_text)
    query_dense_vector = query_embedding["dense"]
    query_sparse_vector = _sparse_to_dict(query_embedding["sparse"])

    # semantic search (dense)
    search_param_1 = {
        "data": [query_dense_vector],
        "anns_field": "dense",
        "param": {"nprobe": 10},
        "limit": top_k,
    }
    request_1 = AnnSearchRequest(**search_param_1)

    # lexical search (sparse BGE-M3)
    search_param_2 = {
        "data": [query_text],
        "anns_field": "sparse",
        "param": {},
        "limit": top_k,
    }
    request_2 = AnnSearchRequest(**search_param_2)

    ranker = Function(
        name="rrf",
        input_field_names=[], # Must be an empty list
        function_type=FunctionType.RERANK,
        params={
            "reranker": "rrf", 
            "k": 100  # Optional
        }
    )

    res = client.hybrid_search(
        collection_name=collection_name,
        reqs=[request_1, request_2],
        ranker=ranker,
        limit=top_k,
        output_fields=["content", "year", "quarter", "ticker"],
    )

    hits = res[0] if res else []

    # Sort by year desc then quarter desc (Q4 > Q3 > Q2 > Q1 sorts correctly as strings).
    hits.sort(
        key=lambda h: (
            h.get("entity", {}).get("year", 0) if isinstance(h, dict) else h.entity.get("year", 0),
            h.get("entity", {}).get("quarter", "") if isinstance(h, dict) else h.entity.get("quarter", ""),
        ),
        reverse=True,
    )

    return hits

if __name__ == "__main__":
    # Close any lingering handle then wipe stale .tmp files left by prior runs.
    # On Windows os.rename cannot overwrite an existing file, so Milvus Lite
    # fails with WinError 183 if the db folder is reused without cleanup.
    db = Path(DB_PATH)
    # if db.exists():
    #     tmp_client = MilvusClient(DB_PATH)
    #     tmp_client.close()
    #     shutil.rmtree(db)

    client = MilvusClient(DB_PATH)
    # setup_collections("text_chunks", client)
    # setup_collections("table_chunks", client)

    # text_documents, table_documents = create_embedding()
    # insert_documents(client, text_documents, table_documents)
    # client.load_collection("text_chunks")
    perform_search(client, "What was Apple's revenue in Q1 2023?", "table_chunks", top_k=5)

    # res = client.query(
    #     collection_name="text_chunks",
    #     filter="id >= 0", 
    #     output_fields=["id", "content"]
    # )
    # client.release_collection("text_chunks")
    # print(res)


