"""One-time: create the S3 vector bucket and index (replaces Qdrant account + cluster)."""
from botocore.exceptions import ClientError

from aws_clients import BUCKET, DIMENSION, INDEX, s3v


def create(fn, label, **kwargs):
    try:
        fn(**kwargs)
        print(f"Created {label}")
    except ClientError as e:
        if e.response["Error"]["Code"] != "ConflictException":
            raise
        print(f"{label} already exists")


create(s3v.create_vector_bucket, f"vector bucket {BUCKET}", vectorBucketName=BUCKET)
create(
    s3v.create_index,
    f"index {INDEX}",
    vectorBucketName=BUCKET,
    indexName=INDEX,
    dataType="float32",
    dimension=DIMENSION,
    distanceMetric="cosine",
    # chunk text can be long, so keep it as non-filterable metadata
    metadataConfiguration={"nonFilterableMetadataKeys": ["text"]},
)
