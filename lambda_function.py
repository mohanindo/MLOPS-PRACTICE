"""Run the training pipeline when a CSV is uploaded to S3."""

from urllib.parse import unquote_plus

from main import run_pipeline


def lambda_handler(event, context):
    results = []

    for record in event.get("Records", []):
        bucket = record["s3"]["bucket"]["name"]
        key = unquote_plus(record["s3"]["object"]["key"])

        if not key.lower().endswith(".csv"):
            continue
        if key.startswith("transformed/"):
            continue

        run_id = record.get("eventID", context.aws_request_id)
        results.append(
            run_pipeline(
                bucket=bucket,
                key=key,
                run_id=run_id,
            )
        )

    return {
        "statusCode": 200,
        "processed_files": len(results),
        "results": results,
    }

