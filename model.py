from __future__ import annotations

import os
import re
from dataclasses import dataclass
from threading import Lock
from typing import Dict, List

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)
from transformers.pipelines import Pipeline

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


PRIMARY_MODEL_NAME = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0"
BASELINE_MODEL_NAME = "facebook/bart-large-mnli"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
DISCLAIMER_TEXT = (
    "Assistive scoring only. Sensitive attributes such as gender, race, income, "
    "and location should not be used for admissions decisions."
)


CATEGORY_CONFIG = {
    "leadership": {
        "label": "leadership",
        "display_name": "leadership",
        "weight": 0.25,
        "rationale": "ability to guide others, coordinate teams, and influence outcomes",
        "evidence_query": "evidence of leadership",
    },
    "growth": {
        "label": "growth and learning ability",
        "display_name": "growth",
        "weight": 0.25,
        "rationale": "evidence of learning, resilience, and improvement over time",
        "evidence_query": "evidence of growth and learning ability",
    },
    "motivation": {
        "label": "motivation",
        "display_name": "motivation",
        "weight": 0.20,
        "rationale": "clear ambition, persistence, and drive to pursue opportunities",
        "evidence_query": "evidence of motivation",
    },
    "initiative": {
        "label": "initiative",
        "display_name": "initiative",
        "weight": 0.15,
        "rationale": "proactive problem solving and willingness to act without being prompted",
        "evidence_query": "evidence of initiative",
    },
    "community": {
        "label": "community impact",
        "display_name": "community impact",
        "weight": 0.15,
        "rationale": "contributions that benefit peers, schools, or the broader community",
        "evidence_query": "evidence of community impact",
    },
}

CATEGORY_ORDER = list(CATEGORY_CONFIG.keys())
LABEL_TO_CATEGORY = {
    config["label"]: category for category, config in CATEGORY_CONFIG.items()
}

SENSITIVE_PATTERNS = [
    re.compile(r"\b(male|female|man|woman|gender|nonbinary|transgender)\b", re.IGNORECASE),
    re.compile(
        r"\b(asian|black|white|latino|latina|hispanic|african american|indigenous|native american|race|ethnicity)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(low-income|high-income|income|salary|poverty|wealthy|affluent|working class|middle class|socioeconomic|financial hardship)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(my hometown|my city|my state|my country|my neighborhood|my village)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(from|born in|grew up in|live in|living in|moved to|located in|studying in)\s+[A-Z][A-Za-z' -]*(?=[,.!?;]|$)"
    ),
]


@dataclass(frozen=True)
class EvidenceSpan:
    category: str
    text: str
    relevance_score: float


@dataclass(frozen=True)
class StrongSignal:
    category: str
    score: float
    evidence: str
    rationale: str


@dataclass(frozen=True)
class ModelVersions:
    primary_zero_shot: str
    evidence_reranker: str
    baseline_zero_shot: str


@dataclass(frozen=True)
class ScreeningResult:
    total_score: float
    detailed_scores: Dict[str, float]
    strongest_signals: List[StrongSignal]
    evidence_spans: Dict[str, List[EvidenceSpan]]
    explanation: str
    model_name: str
    model_versions: ModelVersions
    authenticity_risk: str | None
    sanitized_text: str


class AdmissionsScreeningModel:
    def __init__(
        self,
        model_name: str = PRIMARY_MODEL_NAME,
        baseline_model_name: str = BASELINE_MODEL_NAME,
        reranker_model_name: str = RERANKER_MODEL_NAME,
    ) -> None:
        self.model_name = model_name
        self.baseline_model_name = baseline_model_name
        self.reranker_model_name = reranker_model_name
        self._classifier: Pipeline | None = None
        self._baseline_classifier: Pipeline | None = None
        self._reranker_tokenizer = None
        self._reranker_model = None
        self._device = 0 if torch.cuda.is_available() else -1
        self._load_lock = Lock()
        self._inference_lock = Lock()
        self._reranker_lock = Lock()

    @property
    def is_loaded(self) -> bool:
        return (
            self._classifier is not None
            and self._reranker_tokenizer is not None
            and self._reranker_model is not None
        )

    def load(self) -> None:
        self._get_classifier()
        self._get_reranker()

    def load_baseline(self) -> None:
        self._get_baseline_classifier()

    def screen_candidate(self, essay_text: str) -> ScreeningResult:
        cleaned_text = essay_text.strip()
        if not cleaned_text:
            raise ValueError("essay_text must not be empty.")

        sanitized_text = self._sanitize_text(cleaned_text)
        segments = self._build_segments(sanitized_text)
        sentence_candidates = self._extract_sentences(sanitized_text)
        segment_scores = [self._score_text(segment) for segment in segments]
        total_weight = sum(max(len(segment), 1) for segment in segments)

        detailed_scores: Dict[str, float] = {}
        for category in CATEGORY_ORDER:
            weighted_score = sum(
                score_map[category] * max(len(segment), 1)
                for segment, score_map in zip(segments, segment_scores)
            )
            detailed_scores[category] = round(weighted_score / total_weight, 4)

        total_score = round(
            sum(
                detailed_scores[category] * CATEGORY_CONFIG[category]["weight"]
                for category in CATEGORY_ORDER
            ),
            4,
        )
        evidence_spans = self._build_evidence_spans(sentence_candidates, detailed_scores)
        strongest_signals = self._build_strongest_signals(detailed_scores, evidence_spans)
        explanation = self._build_explanation(strongest_signals, total_score)

        return ScreeningResult(
            total_score=total_score,
            detailed_scores=detailed_scores,
            strongest_signals=strongest_signals,
            evidence_spans=evidence_spans,
            explanation=explanation,
            model_name=self.model_name,
            model_versions=ModelVersions(
                primary_zero_shot=self.model_name,
                evidence_reranker=self.reranker_model_name,
                baseline_zero_shot=self.baseline_model_name,
            ),
            authenticity_risk=None,
            sanitized_text=sanitized_text,
        )

    def compare_with_baseline(self, essay_text: str) -> Dict[str, object]:
        result = self.screen_candidate(essay_text)
        baseline_scores = self._score_with_classifier(
            essay_text=result.sanitized_text,
            classifier=self._get_baseline_classifier(),
        )
        baseline_total = round(
            sum(
                baseline_scores[category] * CATEGORY_CONFIG[category]["weight"]
                for category in CATEGORY_ORDER
            ),
            4,
        )
        return {
            "primary_model": self.model_name,
            "baseline_model": self.baseline_model_name,
            "primary_total_score": result.total_score,
            "baseline_total_score": baseline_total,
            "delta_total_score": round(result.total_score - baseline_total, 4),
            "primary_detailed_scores": result.detailed_scores,
            "baseline_detailed_scores": baseline_scores,
        }

    def _get_classifier(self) -> Pipeline:
        if self._classifier is None:
            with self._load_lock:
                if self._classifier is None:
                    self._classifier = pipeline(
                        task="zero-shot-classification",
                        model=self.model_name,
                        device=self._device,
                    )
        return self._classifier

    def _get_baseline_classifier(self) -> Pipeline:
        if self._baseline_classifier is None:
            with self._load_lock:
                if self._baseline_classifier is None:
                    self._baseline_classifier = pipeline(
                        task="zero-shot-classification",
                        model=self.baseline_model_name,
                        device=self._device,
                    )
        return self._baseline_classifier

    def _get_reranker(self):
        if self._reranker_model is None or self._reranker_tokenizer is None:
            with self._load_lock:
                if self._reranker_model is None or self._reranker_tokenizer is None:
                    self._reranker_tokenizer = AutoTokenizer.from_pretrained(
                        self.reranker_model_name
                    )
                    self._reranker_model = AutoModelForSequenceClassification.from_pretrained(
                        self.reranker_model_name
                    )
                    if self._device >= 0:
                        self._reranker_model.to("cuda")
                    self._reranker_model.eval()
        return self._reranker_tokenizer, self._reranker_model

    def _score_text(self, text: str) -> Dict[str, float]:
        classifier = self._get_classifier()
        return self._score_with_classifier(text, classifier)

    def _score_with_classifier(self, essay_text: str, classifier: Pipeline) -> Dict[str, float]:
        candidate_labels = [CATEGORY_CONFIG[category]["label"] for category in CATEGORY_ORDER]

        with self._inference_lock:
            result = classifier(
                essay_text,
                candidate_labels,
                multi_label=True,
                hypothesis_template="This essay demonstrates {}.",
            )

        scores = {category: 0.0 for category in CATEGORY_ORDER}
        for label, score in zip(result["labels"], result["scores"]):
            category = LABEL_TO_CATEGORY[label]
            scores[category] = round(float(score), 4)

        return scores

    def _build_segments(self, text: str, max_chars: int = 420) -> List[str]:
        raw_sentences = self._extract_sentences(text)

        if not raw_sentences:
            return [text]

        normalized_sentences: List[str] = []
        for sentence in raw_sentences:
            normalized_sentences.extend(self._split_long_text(sentence, max_chars=max_chars))

        segments: List[str] = []
        current_segment: List[str] = []
        current_length = 0

        for sentence in normalized_sentences:
            sentence_length = len(sentence)
            if current_segment and current_length + sentence_length + 1 > max_chars:
                segments.append(" ".join(current_segment).strip())
                current_segment = [sentence]
                current_length = sentence_length
            else:
                current_segment.append(sentence)
                current_length += sentence_length + (1 if current_segment[:-1] else 0)

        if current_segment:
            segments.append(" ".join(current_segment).strip())

        return segments or [text]

    def _extract_sentences(self, text: str) -> List[str]:
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
            if sentence.strip()
        ]
        return sentences or [text]

    def _split_long_text(self, text: str, max_chars: int) -> List[str]:
        if len(text) <= max_chars:
            return [text]

        parts = [part.strip() for part in re.split(r"(?<=[,;:])\s+", text) if part.strip()]
        if len(parts) == 1:
            words = text.split()
            chunks: List[str] = []
            current_words: List[str] = []
            current_length = 0
            for word in words:
                projected_length = current_length + len(word) + (1 if current_words else 0)
                if current_words and projected_length > max_chars:
                    chunks.append(" ".join(current_words))
                    current_words = [word]
                    current_length = len(word)
                else:
                    current_words.append(word)
                    current_length = projected_length
            if current_words:
                chunks.append(" ".join(current_words))
            return chunks

        chunks: List[str] = []
        current_chunk: List[str] = []
        current_length = 0
        for part in parts:
            projected_length = current_length + len(part) + (1 if current_chunk else 0)
            if current_chunk and projected_length > max_chars:
                chunks.append(" ".join(current_chunk))
                current_chunk = [part]
                current_length = len(part)
            else:
                current_chunk.append(part)
                current_length = projected_length

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def _sanitize_text(self, text: str) -> str:
        sanitized = text
        for pattern in SENSITIVE_PATTERNS:
            sanitized = pattern.sub("[REDACTED]", sanitized)
        return re.sub(r"\s+", " ", sanitized).strip()

    def _build_evidence_spans(
        self,
        sentences: List[str],
        detailed_scores: Dict[str, float],
        top_k_categories: int = 3,
        top_k_spans: int = 3,
    ) -> Dict[str, List[EvidenceSpan]]:
        categories = sorted(
            CATEGORY_ORDER,
            key=lambda category: detailed_scores[category],
            reverse=True,
        )[:top_k_categories]
        evidence_spans: Dict[str, List[EvidenceSpan]] = {}
        for category in categories:
            scored_sentences = self._rerank_sentences(
                query=CATEGORY_CONFIG[category]["evidence_query"],
                sentences=sentences,
            )
            top_spans = [
                EvidenceSpan(
                    category=category,
                    text=self._clip_text(sentence),
                    relevance_score=round(score, 4),
                )
                for sentence, score in scored_sentences[:top_k_spans]
            ]
            evidence_spans[category] = top_spans
        return evidence_spans

    def _rerank_sentences(self, query: str, sentences: List[str]) -> List[tuple[str, float]]:
        tokenizer, reranker = self._get_reranker()
        scored_pairs: List[tuple[str, float]] = []

        for sentence in sentences:
            with self._reranker_lock:
                encoded = tokenizer(
                    query,
                    sentence,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                )
                if self._device >= 0:
                    encoded = {key: value.to("cuda") for key, value in encoded.items()}
                with torch.no_grad():
                    logits = reranker(**encoded).logits
                score = float(torch.sigmoid(logits.squeeze()).detach().cpu().item())
            scored_pairs.append((sentence, score))

        scored_pairs.sort(key=lambda item: item[1], reverse=True)
        return scored_pairs

    def _build_strongest_signals(
        self,
        detailed_scores: Dict[str, float],
        evidence_spans: Dict[str, List[EvidenceSpan]],
    ) -> List[StrongSignal]:
        strongest_categories = sorted(
            detailed_scores,
            key=detailed_scores.get,
            reverse=True,
        )[:3]

        strongest_signals: List[StrongSignal] = []
        for category in strongest_categories:
            evidence = evidence_spans.get(category, [])
            best_evidence = evidence[0].text if evidence else "No supporting excerpt found."
            strongest_signals.append(
                StrongSignal(
                    category=category,
                    score=round(detailed_scores[category], 4),
                    evidence=best_evidence,
                    rationale=CATEGORY_CONFIG[category]["rationale"],
                )
            )

        return strongest_signals

    def _build_explanation(
        self,
        strongest_signals: List[StrongSignal],
        total_score: float,
    ) -> str:
        signal_summaries = [
            (
                f"{CATEGORY_CONFIG[signal.category]['display_name']} "
                f"({signal.score:.2f}) because the essay includes evidence such as: "
                f"\"{signal.evidence}\""
            )
            for signal in strongest_signals
        ]
        return (
            "Top signals: "
            + "; ".join(signal_summaries)
            + f". Final normalized score: {total_score:.2f}. "
            + "This tool is assistive only and should support, not replace, human admissions review."
        )

    @staticmethod
    def _clip_text(text: str, max_chars: int = 220) -> str:
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."
