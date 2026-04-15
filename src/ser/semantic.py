"""Rule-based semantic flags from transcript (Korean-focused keywords)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SemanticResult:
    complaint: bool = False
    cancellation: bool = False
    escalation: bool = False
    risk_keyword: bool = False
    positive_phrase: bool = False
    matched_terms: list[str] = field(default_factory=list)
    text_sentiment_hint: float = 0.0  # -1 neg .. +1 pos (crude)


_COMPLAINT = [
    "민원",
    "불만",
    "환불",
    "짜증",
    "실망",
    "최악",
    "불쾌",
    "문제",
    "하자",
    "불량",
]
_CANCELLATION = ["해지", "취소", "탈퇴", "더 이상", "안 쓰", "이용 안"]
_ESCALATION = ["소비자원", "공정위", "변호사", "고소", "신고", "언론", "기자"]
_RISK = ["죽", "자살", "위협", "폭력", "죽여"]
_POSITIVE = ["감사", "좋", "만족", "훌륭", "최고", "괜찮"]


def _find_matches(text: str, words: list[str]) -> list[str]:
    t = text.lower()
    out: list[str] = []
    for w in words:
        if w.lower() in t:
            out.append(w)
    return out


def analyze_transcript(text: str) -> SemanticResult:
    text = text.strip()
    if not text:
        return SemanticResult()
    matched: list[str] = []
    complaint = bool(_find_matches(text, _COMPLAINT))
    cancellation = bool(_find_matches(text, _CANCELLATION))
    escalation = bool(_find_matches(text, _ESCALATION))
    risk = bool(_find_matches(text, _RISK))
    positive = bool(_find_matches(text, _POSITIVE))
    for bucket in (_COMPLAINT, _CANCELLATION, _ESCALATION, _RISK, _POSITIVE):
        matched.extend(_find_matches(text, bucket))
    matched = list(dict.fromkeys(matched))
    hint = 0.0
    if positive and not (complaint or escalation or risk):
        hint += 0.5
    if complaint or cancellation:
        hint -= 0.4
    if escalation or risk:
        hint -= 0.5
    hint = max(-1.0, min(1.0, hint))
    return SemanticResult(
        complaint=complaint,
        cancellation=cancellation,
        escalation=escalation,
        risk_keyword=risk,
        positive_phrase=positive,
        matched_terms=matched,
        text_sentiment_hint=hint,
    )


def semantic_to_dict(s: SemanticResult) -> dict:
    return {
        "complaint": s.complaint,
        "cancellation": s.cancellation,
        "escalation": s.escalation,
        "risk_keyword": s.risk_keyword,
        "positive_phrase": s.positive_phrase,
        "matched_terms": s.matched_terms,
        "text_sentiment_hint": s.text_sentiment_hint,
    }
