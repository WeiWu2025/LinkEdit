"""Run the LinkEdit graph crawler."""
import argparse
import json
import os
from pathlib import Path

from .pipeline import crawl_cases


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="graph_crawler",
        description="Build local knowledge graphs from MQuAKE edit records.",
        epilog="Final graphs: OUTPUT/recovery/raw/cases. Training views: OUTPUT/recovery/views/cases.",
    )
    parser.add_argument("--input", type=Path, required=True, help="JSON array of MQuAKE cases")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the crawl and its artifacts")
    parser.add_argument("--model", required=True, help="Model ID served by the inference endpoint")
    parser.add_argument("--model-revision", help="Optional checkpoint revision for the manifest")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible inference endpoint URL")
    parser.add_argument("--api-key-env", default="GRAPH_CRAWLER_API_KEY", help="Name of the API key environment variable")
    parser.add_argument("--workers", type=int, default=8, help="Number of cases to process concurrently")
    args = parser.parse_args()
    key = os.environ.get(args.api_key_env)
    if not key:
        parser.error(f"set the {args.api_key_env} environment variable")
    if args.workers < 1:
        parser.error("--workers must be positive")
    result = crawl_cases(args.input, args.output, model_name=args.model, model_revision=args.model_revision,
                         base_url=args.base_url, api_key=key, workers=args.workers)
    print(json.dumps({"total": result["total"], "completed": len(result["completed"]),
                      "failed": len(result["failures"]), "output": str(args.output)}))
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
