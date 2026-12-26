"""Steps 6-10: query -> embed -> retrieve -> LLM -> answer.

Usage: python query.py "What does masala chai cost?"
"""
import os
import sys

from aws_clients import BUCKET, INDEX, bedrock, embed, s3v
MAX_DISTANCE = 0.8  # chunks further than this are ignored
TOP_K = 4

def main():
    # Step 6: Create query
    question = " ".join(sys.argv[1:])
    if not question:
        sys.exit('Pass a question: python query.py "your question"')

    # Step 7: Create embedding for the query (same model as ingest!)
    query_vector = embed(question)

    # Step 8: Retrieve relevant chunks
    res = s3v.query_vectors(
        vectorBucketName=BUCKET,
        indexName=INDEX,
        queryVector={"float32": query_vector},
        topK=TOP_K,
        returnMetadata=True,
        returnDistance=True,
    )
    chunks = res.get("vectors", [])
    print("\nRetrieved chunks:")
    for c in chunks:
        d = c.get("distance", 1)
        mark = "✓ used" if d <= MAX_DISTANCE else "✗ dropped"
        print(f"- {c['key']} (distance {d:.3f}) {mark}")

    chunks = [c for c in chunks if c.get("distance", 1) <= MAX_DISTANCE]
    if not chunks:
        print("\nAnswer:\nI don't know based on the knowledge base.")
        return

    context = "\n\n".join(
        f"<source id=\"{i}\" file=\"{c['metadata']['source']}\">\n{c['metadata']['text']}\n</source>"
        for i, c in enumerate(chunks, 1)
    )

    # Step 9: Pass chunks + query into the LLM
    prompt = f"""Answer the question using ONLY the context below.
After each fact, cite its source id like (Source 1).
Do not cite sources when you don't know.
If the answer is not in the context, say "I don't know based on the knowledge base."

Context:
{context}

Question: {question}"""

    out = bedrock.converse(
        modelId=os.environ["LLM_MODEL_ID"],
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 500, "temperature": 0.2},
    )

    # Step 10: Final response
    print("\nAnswer:\n" + out["output"]["message"]["content"][0]["text"])

    print("\nSources:")
    for i, c in enumerate(chunks, 1):
        print(f"[{i}] {c['metadata']['source']} (chunk {c['key'].split('#')[1]}, distance {c['distance']:.3f})")


if __name__ == "__main__":
    main()
