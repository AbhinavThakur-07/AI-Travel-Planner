"""Groq-powered itinerary generation and prompt construction."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from textwrap import dedent
from typing import Any

from groq import Groq


DEFAULT_MODEL = "openai/gpt-oss-20b"
REQUIRED_SECTIONS = ["Destination Overview", "Best Time to Visit", "Budget Summary", "Packing Checklist",
                     "Transportation", "Accommodation", "Day-wise Itinerary", "Restaurants", "Hidden Gems",
                     "Local Foods", "Shopping", "Safety Tips", "Emergency Contacts", "Travel Tips"]


@dataclass(frozen=True)
class GenerationResult:
    itinerary: str
    prompt: str
    response_time_seconds: float
    model: str


class TravelPlanner:
    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_MODEL)

    def build_prompt(self, trip: dict[str, Any]) -> str:
        interests = ", ".join(trip["interests"])
        sections = "\n".join(f"{i}. {name}" for i, name in enumerate(REQUIRED_SECTIONS, 1))
        destination = trip.get("canonical_destination") or trip["destination"]
        return dedent(f"""
        Create an evidence-aware, realistic travel itinerary in Markdown, only for this VERIFIED
        destination: {destination}. Never substitute a similarly named place, and never invent or
        assume a different city, state, or country than the one given above. Do not claim live
        prices, opening hours, or reservations. Flag information that should be verified locally.

        Traveller profile:
        - Destination: {destination}
        - Duration: {trip['duration_days']} days
        - Budget: {trip['budget']}
        - Travel style: {trip['travel_style']}
        - Accommodation preference: {trip['accommodation']}
        - Interests: {interests}
        - Travel pace: {trip['travel_pace']}

        Use clear H2 headings for every required section below. In Day-wise Itinerary, provide a
        separate H3 heading for each of the {trip['duration_days']} days with morning, afternoon,
        evening, local food, transit guidance, and a practical pacing note. Give budget ranges in
        local currency where reasonable, but label them estimates.

        Required sections:
        {sections}
        """).strip()

    def generate(self, trip: dict[str, Any]) -> GenerationResult:
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is missing. Add it to .env or enter it in the sidebar.")
        prompt = self.build_prompt(trip)
        started = time.perf_counter()
        client = Groq(api_key=self.api_key)
        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a careful expert travel planner. Prioritize safety, realism, and concise useful detail. Never fabricate or substitute geography: only ever describe the single verified destination given to you."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.4,
                    max_tokens=3500,
                )
                text = (response.choices[0].message.content or "").strip()
                if text:
                    return GenerationResult(text, prompt, time.perf_counter() - started, self.model)
                last_error = RuntimeError("Groq returned an empty itinerary.")
                time.sleep(3 * attempt)
            except Exception as exc:
                last_error = exc
                if getattr(exc, "status_code", None) == 429 and attempt < 3:
                    time.sleep(10 * attempt)
                    continue
                if attempt == 3:
                    break
        raise RuntimeError(f"Groq could not generate the itinerary after retries: {last_error}") from last_error
        return GenerationResult(text.strip(), prompt, time.perf_counter() - started, self.model)
