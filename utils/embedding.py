from openai import OpenAI
from config.config import OPEN_AI_API_KEY
from config.db import collection
from concurrent.futures import ThreadPoolExecutor, as_completed


def split_text(text, chunk_size=1000, overlap_size=20):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap_size

    return chunks


def get_open_ai_embeddings(text):
    client = OpenAI(api_key=OPEN_AI_API_KEY)
    response = client.embeddings.create(input=text, model="text-embedding-3-small")
    embedding = response.data[0].embedding
    return embedding


def process_chunk_with_embedding(chunk_data):
    index, chunk = chunk_data
    try:
        embedding = get_open_ai_embeddings(chunk)
        result = {
            "id": str(index),
            "text": chunk,
            "embedding": embedding,
        }
        return result
    except Exception as e:
        print(f"Error processing chunk {index}: {e}")
        return None


def create_embedding(text, max_workers=5):
    chunks = split_text(text)
    doc = []

    chunk_data = [(index, chunk) for index, chunk in enumerate(chunks)]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(process_chunk_with_embedding, chunk_info): chunk_info[0]
            for chunk_info in chunk_data
        }

        for future in as_completed(future_to_index):
            result = future.result()
            if result is not None:
                doc.append(result)
            else:
                print(f"Failed to process chunk {future_to_index[future]}")

    doc.sort(key=lambda x: int(x["id"]))

    insert_into_chroma(doc)


def insert_into_chroma(doc):
    for item in doc:
        collection.upsert(
            ids=[item.get("id")],
            documents=[item.get("text")],
            embeddings=[item.get("embedding")],
        )


def get_embedding(text, n_results=2):
    query_embedding = get_open_ai_embeddings(text)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents"],
    )

    relevant_chunks = []
    if results["documents"] and results["documents"][0]:
        for i, doc in enumerate(results["documents"][0]):
            relevant_chunks.append({"chunk_id": results["ids"][0][i], "content": doc})

    return relevant_chunks
