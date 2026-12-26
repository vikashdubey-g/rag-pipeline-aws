from aws_clients import BUCKET, INDEX, embed, s3v

QUESTIONS = [
    "What is Worldcoin?",
    "When did Sam Altman co-found Tools For Humanity?",
    "What does masala chai cost?",
    "What was Sam Altman's role at OpenAI?",
    "Do you sell pizza?",
]

for q in QUESTIONS:
    res = s3v.query_vectors(
        vectorBucketName=BUCKET, indexName=INDEX,
        queryVector={"float32": embed(q)},
        topK=1, returnMetadata=True, returnDistance=True,
    )
    top = res["vectors"][0]
    print(f"{top['distance']:.3f}  {top['key']:<22}  {q}")