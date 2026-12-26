"""Transparent heuristic quality metrics for research reporting."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from modules.planner import REQUIRED_SECTIONS


class ItineraryEvaluator:
    def evaluate(self, itinerary: str, trip: dict[str, Any], previous_itineraries: list[str] | None = None) -> dict[str, float]:
        normalized = itinerary.lower()
        coverage = 100 * sum(section.lower() in normalized for section in REQUIRED_SECTIONS) / len(REQUIRED_SECTIONS)
        budget_terms = {"low": ["free", "budget", "affordable", "public transport"], "mid-range": ["moderate", "mid-range", "value"], "luxury": ["premium", "luxury", "private"]}
        budget_match = self._term_score(normalized, budget_terms.get(trip["budget"].lower(), []))
        interest_match = self._term_score(normalized, [str(x).lower() for x in trip["interests"]])
        sentences = [s for s in re.split(r"[.!?]+", itinerary) if s.strip()]
        average_length = sum(len(s.split()) for s in sentences) / max(len(sentences), 1)
        readability = max(0.0, min(100.0, 100 - abs(average_length - 18) * 3))
        duplicate = self._duplicate_score(itinerary, previous_itineraries or [])
        overall = 0.30 * coverage + 0.20 * budget_match + 0.20 * interest_match + 0.15 * readability + 0.15 * (100 - duplicate)
        return {"coverage_score": round(coverage, 2), "budget_match_score": round(budget_match, 2),
                "interest_match_score": round(interest_match, 2), "readability_score": round(readability, 2),
                "duplicate_score": round(duplicate, 2), "overall_quality_score": round(overall, 2)}

    @staticmethod
    def _term_score(text: str, terms: list[str]) -> float:
        return round(100 * sum(term in text for term in terms) / max(len(terms), 1), 2)

    @staticmethod
    def _duplicate_score(itinerary: str, previous: list[str]) -> float:
        if not previous:
            return 0.0
        return max(SequenceMatcher(None, itinerary[:10000], item[:10000]).ratio() * 100 for item in previous)
