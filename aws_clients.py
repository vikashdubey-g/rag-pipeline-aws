"""Shared AWS clients + embedding helper (Bedrock Titan Text Embeddings V2)."""
import json
import os

import boto3
from dotenv import load_dotenv

load_dotenv()

REGION = os.environ["AWS_REGION"]
BUCKET = os.environ["VECTOR_BUCKET"]
INDEX = os.environ["VECTOR_INDEX"]
DIMENSION = 1024

bedrock = boto3.client("bedrock-runtime", region_name=REGION)
s3v = boto3.client("s3vectors", region_name=REGION)


def embed(text: str) -> list[float]:
    """Steps 4 & 7: turn text into a 1024-number vector."""
    res = bedrock.invoke_model(
        modelId=os.environ["EMBED_MODEL_ID"],
        contentType="application/json",
        accept="application/json",
        body=json.dumps({"inputText": text, "dimensions": DIMENSION, "normalize": True}),
    )
    return json.loads(res["body"].read())["embedding"]
