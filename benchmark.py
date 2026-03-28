from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from model import AdmissionsScreeningModel, CATEGORY_ORDER


DATASET_PATH = Path("evaluation.jsonl")


def load_dataset(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(
            "evaluation.jsonl not found. Create it with one JSON object per line "
            "containing essay_text and optional human_scores."
        )
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON on line {line_number}: {exc}") from exc
    if not rows:
        raise SystemExit("evaluation.jsonl is empty.")
    return rows


def weighted_total(scores: dict[str, float]) -> float:
    weights = {
        "leadership": 0.25,
        "growth": 0.25,
        "motivation": 0.20,
        "initiative": 0.15,
        "community": 0.15,
    }
    return sum(scores[category] * weights[category] for category in CATEGORY_ORDER)


def main() -> None:
    dataset = load_dataset(DATASET_PATH)
    screening_model = AdmissionsScreeningModel()
    screening_model.load()
    screening_model.load_baseline()

    comparisons = []
    for row in dataset:
        essay_text = row.get("essay_text", "").strip()
        if not essay_text:
            continue
        comparisons.append(screening_model.compare_with_baseline(essay_text))

    if not comparisons:
        raise SystemExit("No valid essays found in evaluation.jsonl.")

    avg_primary = mean(item["primary_total_score"] for item in comparisons)
    avg_baseline = mean(item["baseline_total_score"] for item in comparisons)
    avg_delta = mean(item["delta_total_score"] for item in comparisons)

    print("Benchmark summary")
    print(f"Samples: {len(comparisons)}")
    print(f"Primary model: {screening_model.model_name}")
    print(f"Baseline model: {screening_model.baseline_model_name}")
    print(f"Average total score (primary): {avg_primary:.4f}")
    print(f"Average total score (baseline): {avg_baseline:.4f}")
    print(f"Average delta: {avg_delta:.4f}")
    print("Per-category average deltas:")

    for category in CATEGORY_ORDER:
        avg_category_delta = mean(
            item["primary_detailed_scores"][category] - item["baseline_detailed_scores"][category]
            for item in comparisons
        )
        print(f"  - {category}: {avg_category_delta:.4f}")

    labeled_rows = [row for row in dataset if isinstance(row.get("human_scores"), dict)]
    if not labeled_rows:
        print("No human_scores found, so no alignment metrics were computed.")
        return

    primary_category_errors = {category: [] for category in CATEGORY_ORDER}
    baseline_category_errors = {category: [] for category in CATEGORY_ORDER}
    primary_total_errors = []
    baseline_total_errors = []

    for row in labeled_rows:
        essay_text = row["essay_text"].strip()
        human_scores = row["human_scores"]
        comparison = screening_model.compare_with_baseline(essay_text)
        normalized_human_scores = {
            category: float(human_scores.get(category, 0.0))
            for category in CATEGORY_ORDER
        }

        for category in CATEGORY_ORDER:
            primary_category_errors[category].append(
                abs(comparison["primary_detailed_scores"][category] - normalized_human_scores[category])
            )
            baseline_category_errors[category].append(
                abs(comparison["baseline_detailed_scores"][category] - normalized_human_scores[category])
            )

        human_total = weighted_total(normalized_human_scores)
        primary_total_errors.append(abs(comparison["primary_total_score"] - human_total))
        baseline_total_errors.append(abs(comparison["baseline_total_score"] - human_total))

    print("Human-labeled alignment (MAE, lower is better)")
    print(f"Labeled samples: {len(labeled_rows)}")
    print(f"Primary total-score MAE: {mean(primary_total_errors):.4f}")
    print(f"Baseline total-score MAE: {mean(baseline_total_errors):.4f}")
    print("Per-category MAE:")
    for category in CATEGORY_ORDER:
        print(
            f"  - {category}: primary={mean(primary_category_errors[category]):.4f}, "
            f"baseline={mean(baseline_category_errors[category]):.4f}"
        )


if __name__ == "__main__":
    main()
