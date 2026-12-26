"""SQLite persistence and CSV research-dataset export."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TravelDatabase:
    def __init__(self, database_path: Path | str | None = None) -> None:
        self.database_path = Path(database_path or PROJECT_ROOT / "database" / "travel_planner.db")
        self.csv_path = PROJECT_ROOT / "exports" / "itineraries.csv"
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.database_path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connection() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS itineraries (
              id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
              destination TEXT NOT NULL, canonical_destination TEXT, duration_days INTEGER NOT NULL, budget TEXT NOT NULL,
              travel_style TEXT NOT NULL, accommodation TEXT NOT NULL, interests TEXT NOT NULL,
              travel_pace TEXT NOT NULL, prompt TEXT NOT NULL, itinerary TEXT NOT NULL,
              model TEXT NOT NULL, response_time_seconds REAL NOT NULL,
              coverage_score REAL, budget_match_score REAL, interest_match_score REAL,
              readability_score REAL, duplicate_score REAL, overall_quality_score REAL
            );
            CREATE TABLE IF NOT EXISTS feedback (
              id INTEGER PRIMARY KEY AUTOINCREMENT, itinerary_id INTEGER, created_at TEXT NOT NULL,
              personalization_rating INTEGER NOT NULL CHECK(personalization_rating BETWEEN 1 AND 5),
              practicality_rating INTEGER NOT NULL CHECK(practicality_rating BETWEEN 1 AND 5),
              ease_of_use_rating INTEGER NOT NULL CHECK(ease_of_use_rating BETWEEN 1 AND 5),
              overall_rating INTEGER NOT NULL CHECK(overall_rating BETWEEN 1 AND 5), comments TEXT,
              FOREIGN KEY(itinerary_id) REFERENCES itineraries(id) ON DELETE SET NULL
            );
            CREATE INDEX IF NOT EXISTS idx_itineraries_destination ON itineraries(destination);
            CREATE INDEX IF NOT EXISTS idx_feedback_itinerary ON feedback(itinerary_id);
            """)
            # Migration for databases created before destination verification existed.
            existing_columns = {row["name"] for row in conn.execute("PRAGMA table_info(itineraries)")}
            if "canonical_destination" not in existing_columns:
                conn.execute("ALTER TABLE itineraries ADD COLUMN canonical_destination TEXT")

    def save_itinerary(self, trip: Mapping[str, Any], prompt: str, itinerary: str,
                       response_time_seconds: float, model: str, evaluation: Mapping[str, float]) -> int:
        interests = trip.get("interests", [])
        with self.connection() as conn:
            cur = conn.execute("""INSERT INTO itineraries
              (created_at,destination,canonical_destination,duration_days,budget,travel_style,accommodation,interests,travel_pace,prompt,itinerary,model,response_time_seconds,coverage_score,budget_match_score,interest_match_score,readability_score,duplicate_score,overall_quality_score)
              VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
              datetime.now(timezone.utc).isoformat(), str(trip["destination"]).strip(),
              str(trip.get("canonical_destination") or trip["destination"]).strip(), int(trip["duration_days"]),
              trip["budget"], trip["travel_style"], trip["accommodation"], json.dumps(interests), trip["travel_pace"],
              prompt, itinerary, model, round(float(response_time_seconds), 3), evaluation.get("coverage_score"),
              evaluation.get("budget_match_score"), evaluation.get("interest_match_score"), evaluation.get("readability_score"),
              evaluation.get("duplicate_score"), evaluation.get("overall_quality_score")))
            record_id = int(cur.lastrowid)
        self.export_csv()
        return record_id

    def save_feedback(self, itinerary_id: int | None, personalization: int, practicality: int,
                      ease_of_use: int, overall: int, comments: str) -> int:
        with self.connection() as conn:
            cur = conn.execute("""INSERT INTO feedback (itinerary_id,created_at,personalization_rating,practicality_rating,ease_of_use_rating,overall_rating,comments)
              VALUES (?,?,?,?,?,?,?)""", (itinerary_id, datetime.now(timezone.utc).isoformat(), personalization,
              practicality, ease_of_use, overall, comments.strip()))
            return int(cur.lastrowid)

    def itineraries(self, limit: int | None = None) -> pd.DataFrame:
        query = "SELECT * FROM itineraries ORDER BY created_at DESC" + (" LIMIT ?" if limit else "")
        with self.connection() as conn:
            frame = pd.read_sql_query(query, conn, params=(limit,) if limit else ())
        if not frame.empty:
            frame["interests"] = frame["interests"].map(self._decode_interests)
        return frame

    def feedback(self) -> pd.DataFrame:
        with self.connection() as conn:
            return pd.read_sql_query("SELECT * FROM feedback ORDER BY created_at DESC", conn)

    def research_dataset(self) -> pd.DataFrame:
        with self.connection() as conn:
            frame = pd.read_sql_query("""SELECT i.*, f.personalization_rating, f.practicality_rating,
              f.ease_of_use_rating, f.overall_rating, f.comments AS feedback_comments
              FROM itineraries i LEFT JOIN feedback f ON f.itinerary_id=i.id ORDER BY i.created_at DESC""", conn)
        if not frame.empty:
            frame["interests"] = frame["interests"].map(self._decode_interests)
        return frame

    def get_itinerary(self, itinerary_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM itineraries WHERE id=?", (itinerary_id,)).fetchone()
        if not row:
            return None
        result = dict(row); result["interests"] = self._decode_interests(result["interests"])
        return result

    def export_csv(self) -> Path:
        self.research_dataset().to_csv(self.csv_path, index=False, encoding="utf-8-sig")
        return self.csv_path

    @staticmethod
    def _decode_interests(value: str) -> str:
        try:
            return ", ".join(json.loads(value))
        except (TypeError, json.JSONDecodeError):
            return str(value)
