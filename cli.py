from __future__ import annotations

import argparse
import json
from pathlib import Path

from model import AdmissionsScreeningModel, DISCLAIMER_TEXT

DEFAULT_ESSAY_FILE = Path("text.txt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read an essay from text.txt and print the screening result."
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print a human-friendly summary instead of raw JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    essay_file = DEFAULT_ESSAY_FILE

    if not essay_file.exists():
        raise SystemExit(f"File not found: {essay_file}. Create text.txt and put the essay inside it.")

    essay_text = essay_file.read_text(encoding="utf-8").strip()
    if not essay_text:
        raise SystemExit("text.txt is empty.")

    screening_model = AdmissionsScreeningModel()
    screening_model.load()
    result = screening_model.screen_candidate(essay_text)

    if args.pretty:
        print(f"Essay file: {essay_file}")
        print(f"Primary zero-shot model: {result.model_versions.primary_zero_shot}")
        print(f"Evidence reranker: {result.model_versions.evidence_reranker}")
        print(f"Baseline model: {result.model_versions.baseline_zero_shot}")
        print(f"Total score: {result.total_score:.4f}")
        print("Detailed scores:")
        for category, score in result.detailed_scores.items():
            print(f"  - {category}: {score:.4f}")
        print("Top signals:")
        for signal in result.strongest_signals:
            print(f"  - {signal.category}: {signal.score:.4f}")
            print(f"    rationale: {signal.rationale}")
            print(f"    evidence: {signal.evidence}")
        print("Evidence spans:")
        for category, spans in result.evidence_spans.items():
            print(f"  - {category}:")
            for span in spans:
                print(f"    relevance: {span.relevance_score:.4f}")
                print(f"    text: {span.text}")
        print("Explanation:")
        print(result.explanation)
        print("Disclaimer:")
        print(DISCLAIMER_TEXT)
        return

    payload = {
        "essay_file": str(essay_file),
        "total_score": result.total_score,
        "detailed_scores": result.detailed_scores,
        "evidence_spans": {
            category: [
                {
                    "category": span.category,
                    "text": span.text,
                    "relevance_score": span.relevance_score,
                }
                for span in spans
            ]
            for category, spans in result.evidence_spans.items()
        },
        "strongest_signals": [
            {
                "category": signal.category,
                "score": signal.score,
                "rationale": signal.rationale,
                "evidence": signal.evidence,
            }
            for signal in result.strongest_signals
        ],
        "explanation": result.explanation,
        "disclaimer": DISCLAIMER_TEXT,
        "model_name": result.model_name,
        "model_versions": {
            "primary_zero_shot": result.model_versions.primary_zero_shot,
            "evidence_reranker": result.model_versions.evidence_reranker,
            "baseline_zero_shot": result.model_versions.baseline_zero_shot,
        },
        "authenticity_risk": result.authenticity_risk,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
