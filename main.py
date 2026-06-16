

import json
import os

def embed_corpus(texts: list[str], is_table: bool = False) -> list[dict]:
    results = []
    return results


def create_embedding():
    output_dir = r"C:\mycode\interview-task\output"
    documents = []

    for filename in os.listdir(output_dir):
        metadata = {}
        if filename.endswith(".json"):
            filepath = os.path.join(output_dir, filename)
            with open(filepath, "r") as f:
                data = json.load(f)
                metadata = data.get("metadata", {})
                texts: list[str] = []
                tables: list[str] = []
                for element in data.get("elements", []):
                    if element.get("type") == "text":
                        text = element.get("content", "")
                        texts.append(text)
                    if element.get("type") == "table":
                        table = element.get("content", {})
                        tables.append(table)
                
                embed_corpus(texts)
                embed_corpus(tables, is_table=True)

    return documents