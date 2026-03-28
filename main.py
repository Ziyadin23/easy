from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model import (
    AdmissionsScreeningModel,
    DISCLAIMER_TEXT,
    EvidenceSpan,
    ModelVersions,
    ScreeningResult,
    StrongSignal,
)


screening_model = AdmissionsScreeningModel()


@asynccontextmanager
async def lifespan(_: FastAPI):
    screening_model.load()
    yield


app = FastAPI(
    title="AI Candidate Screening MVP",
    description=(
        "Assistive FastAPI service for evaluating university admissions essays with "
        "an auditable zero-shot scoring model and reranker-based evidence selection. "
        "The system does not use sensitive structured attributes and must not make "
        "final admissions decisions."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


class CandidateRequest(BaseModel):
    essay_text: str = Field(
        ...,
        min_length=20,
        description="Candidate essay text to evaluate.",
    )


class StrongSignalResponse(BaseModel):
    category: str
    score: float
    evidence: str
    rationale: str


class EvidenceSpanResponse(BaseModel):
    category: str
    text: str
    relevance_score: float


class ModelVersionsResponse(BaseModel):
    primary_zero_shot: str
    evidence_reranker: str
    baseline_zero_shot: str


class ScreeningResponse(BaseModel):
    total_score: float
    detailed_scores: Dict[str, float]
    strongest_signals: List[StrongSignalResponse]
    evidence_spans: Dict[str, List[EvidenceSpanResponse]]
    explanation: str
    disclaimer: str
    model_name: str
    model_versions: ModelVersionsResponse
    authenticity_risk: Optional[str] = None


class BatchCandidateRequest(BaseModel):
    candidate_id: Optional[str] = Field(
        default=None,
        description="Optional external identifier for the candidate.",
    )
    essay_text: str = Field(
        ...,
        min_length=20,
        description="Candidate essay text to evaluate.",
    )


class BatchScreenRequest(BaseModel):
    candidates: List[BatchCandidateRequest] = Field(
        ...,
        min_length=1,
        description="List of candidates to score and rank.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        description="How many top-ranked candidates to return in top_candidates.",
    )


class RankedCandidateResponse(ScreeningResponse):
    candidate_id: str
    rank: int


class BatchScreenResponse(BaseModel):
    total_candidates: int
    ranked_candidates: List[RankedCandidateResponse]
    top_candidates: List[RankedCandidateResponse]
    disclaimer: str


@app.get("/")
def root() -> Dict[str, object]:
    return {
        "service": "AI Candidate Screening MVP",
        "model_name": screening_model.model_name,
        "reranker_model_name": screening_model.reranker_model_name,
        "baseline_model_name": screening_model.baseline_model_name,
        "assistive_only": True,
        "available_endpoints": [
            "/health",
            "/screen",
            "/screen/batch",
        ],
    }


@app.get("/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "model_name": screening_model.model_name,
        "reranker_model_name": screening_model.reranker_model_name,
        "baseline_model_name": screening_model.baseline_model_name,
        "model_loaded": screening_model.is_loaded,
        "assistive_only": True,
    }


@app.post("/screen", response_model=ScreeningResponse)
def screen_candidate(payload: CandidateRequest) -> ScreeningResponse:
    try:
        result = screening_model.screen_candidate(payload.essay_text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {exc}") from exc

    return _to_screening_response(result)


@app.post("/screen/batch", response_model=BatchScreenResponse)
def screen_batch(payload: BatchScreenRequest) -> BatchScreenResponse:
    ranked_candidates: List[RankedCandidateResponse] = []

    try:
        for index, candidate in enumerate(payload.candidates, start=1):
            candidate_id = candidate.candidate_id or f"candidate-{index}"
            result = screening_model.screen_candidate(candidate.essay_text)
            ranked_candidates.append(
                RankedCandidateResponse(
                    candidate_id=candidate_id,
                    rank=0,
                    **_to_screening_response(result).model_dump(),
                )
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch scoring failed: {exc}") from exc

    ranked_candidates.sort(key=lambda candidate: candidate.total_score, reverse=True)
    for rank, candidate in enumerate(ranked_candidates, start=1):
        candidate.rank = rank

    disclaimer = (
        "Assistive scoring only. Admissions teams must use human review and should not "
        "treat this output as a final decision."
    )

    return BatchScreenResponse(
        total_candidates=len(ranked_candidates),
        ranked_candidates=ranked_candidates,
        top_candidates=ranked_candidates[: min(payload.top_k, len(ranked_candidates))],
        disclaimer=disclaimer,
    )


def _to_screening_response(result: ScreeningResult) -> ScreeningResponse:
    return ScreeningResponse(
        total_score=result.total_score,
        detailed_scores=result.detailed_scores,
        strongest_signals=[
            _to_signal_response(signal) for signal in result.strongest_signals
        ],
        evidence_spans={
            category: [_to_evidence_span_response(span) for span in spans]
            for category, spans in result.evidence_spans.items()
        },
        explanation=result.explanation,
        disclaimer=DISCLAIMER_TEXT,
        model_name=result.model_name,
        model_versions=_to_model_versions_response(result.model_versions),
        authenticity_risk=result.authenticity_risk,
    )


def _to_signal_response(signal: StrongSignal) -> StrongSignalResponse:
    return StrongSignalResponse(
        category=signal.category,
        score=signal.score,
        evidence=signal.evidence,
        rationale=signal.rationale,
    )


def _to_evidence_span_response(span: EvidenceSpan) -> EvidenceSpanResponse:
    return EvidenceSpanResponse(
        category=span.category,
        text=span.text,
        relevance_score=span.relevance_score,
    )


def _to_model_versions_response(model_versions: ModelVersions) -> ModelVersionsResponse:
    return ModelVersionsResponse(
        primary_zero_shot=model_versions.primary_zero_shot,
        evidence_reranker=model_versions.evidence_reranker,
        baseline_zero_shot=model_versions.baseline_zero_shot,
    )
