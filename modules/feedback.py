"""Feedback validation service."""
from __future__ import annotations


class FeedbackService:
    @staticmethod
    def validate(personalization: int, practicality: int, ease_of_use: int, overall: int) -> None:
        for rating in (personalization, practicality, ease_of_use, overall):
            if not 1 <= int(rating) <= 5:
                raise ValueError("All ratings must be between 1 and 5.")
