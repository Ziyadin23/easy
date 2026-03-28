# AI Candidate Screening MVP

This project is a FastAPI backend for assistive university admissions screening built for the inVision U hackathon use case. It uses an auditable model stack:

- `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` for primary scoring
- `BAAI/bge-reranker-v2-m3` for evidence selection
- `facebook/bart-large-mnli` kept as the baseline for hackathon benchmarking

The service scores essays on:

- leadership
- growth
- motivation
- initiative
- community impact

The service is assistive only. It does not make final admissions decisions, and it avoids using sensitive structured attributes such as gender, race, income, or location.

## File structure

- `main.py`: FastAPI app and API endpoints
- `model.py`: model loading, scoring logic, baseline comparison, and explainability
- `cli.py`: terminal entrypoint for reading an essay from `text.txt`
- `benchmark.py`: compares the upgraded model against the BART baseline on `evaluation.jsonl`

## Local run

```bash
pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Notes:

- The first startup may take time because Hugging Face will download the primary scoring model and reranker if they are not already cached.
- Default server URL: `http://127.0.0.1:8000`
- Interactive docs: `http://127.0.0.1:8000/docs`

## Terminal usage

Put the essay into `text.txt` in the project folder, then run:

```bash
python cli.py
```

For a more readable terminal summary:

```bash
python cli.py --pretty
```

The CLI reads only from `text.txt`, runs the model, and prints the result directly in the terminal.

## API endpoints

- `POST /screen`
- `POST /screen/batch`

The response includes:

- `total_score`
- `detailed_scores`
- `strongest_signals`
- `evidence_spans`
- `model_versions`
- `authenticity_risk` set to `null` in v1

Use the API when you want to submit essay text directly over HTTP.

## Benchmarking

To compare the upgraded model against the original BART baseline, create `evaluation.jsonl` with one JSON object per line:

```json
{"essay_text":"Essay text here","human_scores":{"leadership":0.9,"growth":0.8,"motivation":0.7,"initiative":0.9,"community":0.6}}
```

Then run:

```bash
python benchmark.py
```

This prints average score deltas between the primary model and baseline. If you include `human_scores`, it also prints MAE-based alignment metrics for each model.

## Scoring formula

```text
total_score =
    leadership * 0.25 +
    growth * 0.25 +
    motivation * 0.20 +
    initiative * 0.15 +
    community * 0.15
```

## Design notes

- The final score is assistive only and must support human admissions review.
- Sensitive attributes are redacted before scoring.
- Evidence spans are selected with a reranker to make explanations easier to audit.
- AI-generated-text detection is intentionally not part of the admission score in v1.
