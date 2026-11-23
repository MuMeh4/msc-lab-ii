"""
Run Relatio (OpenIE + SRL) on the news articles used for the LLM extraction
comparison and persist the extracted roles.

Usage (inside the Relatio environment):

    .relatio.venv/bin/python -m src.relatio_news_compare \
        --input output/news_triplets_mistral_10.json \
        --indices 54683 102993 81075 \
        --output output/relatio_news_roles.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from relatio import SRL, extract_roles

USED_ROLES = ["ARG0", "B-V", "B-ARGM-NEG", "B-ARGM-MOD", "ARG1", "ARG2"]
MODEL_URL = "https://storage.googleapis.com/allennlp-public-models/openie-model.2020.03.26.tar.gz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("output/news_triplets_mistral_10.json"))
    parser.add_argument("--indices", type=int, nargs="+", default=[54683, 102993, 81075])
    parser.add_argument("--output", type=Path, default=Path("output/relatio_news_roles.json"))
    args = parser.parse_args()

    with args.input.open(encoding="utf-8") as handle:
        articles = {item["index"]: item for item in json.load(handle)}
    texts = [articles[index]["text"] for index in args.indices]

    srl = SRL(path=MODEL_URL, batch_size=10, cuda_device=-1)
    result = srl(texts, progress_bar=False)
    roles, sentence_index = extract_roles(
        result,
        used_roles=USED_ROLES,
        only_triplets=True,
        progress_bar=False,
    )

    payload = {
        "indices": args.indices,
        "roles": roles,
        "sentence_index": [int(index) for index in sentence_index],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=1)

    print(f"Saved {len(roles)} roles from {len(texts)} articles to {args.output}")


if __name__ == "__main__":
    main()
