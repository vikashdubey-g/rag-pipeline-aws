import sys
sys.stdout.reconfigure(encoding="utf-8")
from aws_clients import BUCKET, INDEX, s3v

res = s3v.list_vectors(
    vectorBucketName=BUCKET,
    indexName=INDEX,
    returnData=True,
    returnMetadata=True,
)
for v in res["vectors"]:
    print("Key:     ", v["key"])
    print("Source:  ", v["metadata"]["source"])
    print("Text:    ", v["metadata"]["text"][:80], "...")
    print("Vector:  ", v["data"]["float32"][:5], f"... ({len(v['data']['float32'])} numbers)")
    print("-" * 60)