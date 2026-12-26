"""Steps 2-5: load .txt files -> chunk -> embed -> store in S3 Vectors."""
from pathlib import Path

from aws_clients import BUCKET, INDEX, embed, s3v
import re

KB_DIR = Path("knowledge-base")
CHUNK_SIZE = 800
OVERLAP = 100


def load_documents():
    """Step 2: Document loading."""
    docs = []
    for f in KB_DIR.glob("*.txt"):
        text = f.read_text(encoding="utf-8")
        text = re.sub(r"\[\d+\]", "", text)  # remove Wikipedia refs like [55]
        text = re.sub(r"\n{3,}", "\n\n", text)  # collapse extra blank lines
        docs.append({"source": f.name, "text": text})
    return docs


def chunk_text(text: str) -> list[str]:
    """Step 3: Chunking (fixed size with overlap)."""
    chunks = []
    for start in range(0, len(text), CHUNK_SIZE - OVERLAP):
        chunk = text[start : start + CHUNK_SIZE].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def main():
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")

    vectors = []
    for doc in docs:
        chunks = chunk_text(doc["text"])
        for i, chunk in enumerate(chunks):
            # Step 4: Create embeddings
            vectors.append(
                {
                    "key": f"{doc['source']}#{i}",
                    "data": {"float32": embed(chunk)},
                    "metadata": {"source": doc["source"], "text": chunk},
                }
            )
        print(f"{doc['source']}: {len(chunks)} chunks embedded")

    # Step 5: Store in vector DB (max 500 vectors per put_vectors call)
    for i in range(0, len(vectors), 500):
        s3v.put_vectors(vectorBucketName=BUCKET, indexName=INDEX, vectors=vectors[i : i + 500])
    print(f"Stored {len(vectors)} vectors in {BUCKET}/{INDEX}")


if __name__ == "__main__":
    main()
