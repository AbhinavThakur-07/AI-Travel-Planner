"""
Paired ablation experiment for the AI Travel Planner.

Condition A (structured):
  Uses the SAME prompt construction as the current app.

Condition B (unstructured):
  Uses the SAME seven traveler inputs, but removes the explicit
  14-section checklist and structured-output instruction.

The model is held constant: openai/gpt-oss-20b.

The script is resume-safe and saves after every successful call.
It never includes or writes an API key.
"""

import json
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from groq import Groq, RateLimitError

MODEL = "openai/gpt-oss-20b"
ROOT = Path(__file__).resolve().parent
INPUT_CSV = ROOT / "input_main_study.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_JSON = OUTPUT_DIR / "ablation_structured_v2_3500.json"
OUTPUT_CSV = OUTPUT_DIR / "ablation_structured_v2_3500.csv"

# Conservative settings to reduce Groq rate-limit problems.
TEMPERATURE = 0.4
MAX_TOKENS = 3500  # MUST match the live app; old ablation used 2200
MAX_RETRIES = 12
EMPTY_RETRIES = 4
BASE_WAIT = 30
MAX_WAIT = 120

SYSTEM_PROMPT = (
    "You are a careful expert travel planner. Prioritize safety, realism, "
    "and concise useful detail. Never fabricate or substitute geography: "
    "only ever describe the single verified destination given to you."
)

REQUIRED_SECTIONS = [
    "Destination Overview", "Best Time to Visit", "Budget Summary",
    "Packing Checklist", "Transportation", "Accommodation",
    "Day-wise Itinerary", "Restaurants", "Hidden Gems", "Local Foods",
    "Shopping", "Safety Tips", "Emergency Contacts", "Travel Tips",
]


def clean(x):
    if pd.isna(x):
        return ""
    return str(x).strip()


def interests_text(x):
    s = clean(x)
    # App exports Python-list-like strings; keep them readable if present.
    if s.startswith("[") and s.endswith("]"):
        try:
            import ast
            vals = ast.literal_eval(s)
            if isinstance(vals, list):
                return ", ".join(map(str, vals))
        except Exception:
            pass
    return s


def structured_prompt(row):
    destination = clean(row["canonical_destination"]) or clean(row["destination"])
    interests = interests_text(row["interests"])
    sections = "\n".join(
        f"{i}. {name}" for i, name in enumerate(REQUIRED_SECTIONS, 1)
    )
    return f"""Create an evidence-aware, realistic travel itinerary in Markdown, only for this VERIFIED
destination: {destination}. Never substitute a similarly named place, and never invent or
assume a different city, state, or country than the one given above. Do not claim live
prices, opening hours, or reservations. Flag information that should be verified locally.

Traveller profile:
- Destination: {destination}
- Duration: {clean(row["duration_days"])} days
- Budget: {clean(row["budget"])}
- Travel style: {clean(row["travel_style"])}
- Accommodation preference: {clean(row["accommodation"])}
- Interests: {interests}
- Travel pace: {clean(row["travel_pace"])}

Use clear H2 headings for every required section below. In Day-wise Itinerary, provide a
separate H3 heading for each of the {clean(row["duration_days"])} days with morning, afternoon,
evening, local food, transit guidance, and a practical pacing note. Give budget ranges in
local currency where reasonable, but label them estimates.

Required sections:
{sections}
""".strip()


def unstructured_prompt(row):
    destination = clean(row["canonical_destination"]) or clean(row["destination"])
    interests = interests_text(row["interests"])
    # Same seven inputs; no persona, no 14-section list, no forced heading checklist.
    return f"""Create a personalized travel itinerary based on these traveler details.

Destination: {destination}
Trip duration: {clean(row["duration_days"])} days
Budget: {clean(row["budget"])}
Travel style: {clean(row["travel_style"])}
Accommodation: {clean(row["accommodation"])}
Interests: {interests}
Pace: {clean(row["travel_pace"])}

Please give useful travel recommendations and a practical day-wise itinerary
for this traveler. Include relevant information that would help the traveler
plan the trip.
""".strip()


def call_model(client, prompt):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            started = time.perf_counter()
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            text = (response.choices[0].message.content or "").strip()
            if text:
                return text, time.perf_counter() - started

            if attempt <= EMPTY_RETRIES:
                print(f"  EMPTY RESPONSE - waiting 20s ({attempt}/{EMPTY_RETRIES})...")
                time.sleep(20)
            else:
                return None, None

        except RateLimitError as exc:
            wait = min(BASE_WAIT * attempt, MAX_WAIT)
            print(f"  RATE LIMIT (429) - waiting {wait}s ({attempt}/{MAX_RETRIES})...")
            time.sleep(wait)

        except Exception as exc:
            print(f"  ERROR {type(exc).__name__}: {exc}")
            if attempt == MAX_RETRIES:
                return None, None
            time.sleep(20)

    return None, None


def load_results():
    if not OUTPUT_JSON.exists():
        return {}
    try:
        data = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        return {f'{x["case_id"]}:{x["condition"]}': x for x in data}
    except Exception:
        return {}


def save_results(results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(results.values())
    rows.sort(key=lambda x: (int(x["case_id"]), x["condition"]))
    OUTPUT_JSON.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(rows).to_csv(
        OUTPUT_CSV, index=False, encoding="utf-8-sig"
    )


def run_condition(client, df, condition, results):
    prompt_fn = structured_prompt if condition == "structured" else unstructured_prompt

    for _, row in df.iterrows():
        case_id = int(row["id"])
        key = f"{case_id}:{condition}"

        if key in results:
            print(f"[{condition:11}] {case_id:02d}/{len(df)} SKIP (already saved)")
            continue

        destination = clean(row["canonical_destination"]) or clean(row["destination"])
        print(f"[{condition:11}] {case_id:02d}/{len(df)} {destination}")

        text, seconds = call_model(client, prompt_fn(row))

        if not text:
            print("  FAILED - no response. Run again later to resume.")
            continue

        results[key] = {
            "case_id": case_id,
            "condition": condition,
            "model": MODEL,
            "destination": destination,
            "duration_days": clean(row["duration_days"]),
            "budget": clean(row["budget"]),
            "travel_style": clean(row["travel_style"]),
            "accommodation": clean(row["accommodation"]),
            "interests": interests_text(row["interests"]),
            "travel_pace": clean(row["travel_pace"]),
            "response_time_seconds": round(seconds, 3),
            "generated_text": text,
        }
        save_results(results)
        print(f"  SAVED case {case_id}")
        time.sleep(3)


def main():
    load_dotenv(ROOT.parent / ".env")
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Put it in .env before running.")

    df = pd.read_csv(INPUT_CSV)
    print("=" * 70)
    print("GPT-OSS 20B PAIRED ABLATION")
    print("=" * 70)
    print(f"Cases: {len(df)}")
    print(f"Model: {MODEL}")
    print("Condition: STRUCTURED ONLY (V2, max_tokens=3500)")
    print()

    client = Groq(api_key=api_key)
    results = load_results()

    # IMPORTANT:
    # This V2 script intentionally runs ONLY the structured condition.
    # It writes to separate V2 files, so the old 2200-token results and
    # existing unstructured results are never overwritten.
    run_condition(client, df, "structured", results)

    save_results(results)

    complete = sum(
        1 for case_id in df["id"]
        if f"{int(case_id)}:structured" in results
    )

    print()
    print("=" * 70)
    print(f"STRUCTURED V2 COMPLETE: {complete}/{len(df)}")
    print(f"OUTPUT: {OUTPUT_CSV}")
    print(f"OUTPUT JSON: {OUTPUT_JSON}")
    print("=" * 70)


if __name__ == "__main__":
    main()
