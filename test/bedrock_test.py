import os
import json
import boto3

from botocore.config import Config
from botocore.exceptions import ClientError

client = boto3.client(
    "bedrock-runtime",
    region_name="us-east-1",
    config=Config(
        retries={
            "mode": "standard",
            "total_max_attempts": 3
        }
    )
)

model_id = os.getenv("BEDROCK_EMBED_MODEL")

print("Testing model:", model_id)

try:
    response = client.invoke_model(
        modelId=model_id,
        body=json.dumps({
            "inputText": "Hello Amazon Bedrock",
            "dimensions": 1024,
            "normalize": True
        }),
        contentType="application/json",
        accept="application/json"
    )

    data = json.loads(response["body"].read())

    print("SUCCESS!")
    print("Embedding dimension:", len(data["embedding"]))

except ClientError as e:
    print("AWS Error:", e.response["Error"]["Code"])
    print("Message:", e.response["Error"]["Message"])