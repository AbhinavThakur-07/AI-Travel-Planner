"""
Evaluate ablation generations using the SAME heuristic definitions
used by the current application.

Run:
    python evaluate_ablation.py

It produces:
    outputs/ablation_scored.csv
    outputs/ablation_summary.txt
"""

import ast
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "outputs" / "ablation_generations.csv"
OUT = ROOT / "outputs" / "ablation_scored.csv"
SUMMARY = ROOT / "outputs" / "ablation_summary.txt"

SECTIONS = [
    "Destination Overview", "Best Time to Visit", "Budget Summary",
    "Packing Checklist", "Transportation", "Accommodation",
    "Day-wise Itinerary", "Restaurants", "Hidden Gems", "Local Foods",
    "Shopping", "Safety Tips", "Emergency Contacts", "Travel Tips",
]


def term_score(text, terms):
    text = text.lower()
    return round(100 * sum(t.lower() in text for t in terms) / max(len(terms), 1), 2)


def readability(text):
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    avg = sum(len(s.split()) for s in sentences) / max(len(sentences), 1)
    return round(max(0.0, min(100.0, 100 - abs(avg - 18) * 3)), 2)


def interests_list(s):
    try:
        x = ast.literal_eval(str(s))
        if isinstance(x, list):
            return [str(v).lower() for v in x]
    except Exception:
        pass
    return [x.strip().lower() for x in str(s).split(",") if x.strip()]


def score_row(row):
    text = str(row["generated_text"])
    norm = text.lower()

    coverage = 100 * sum(s.lower() in norm for s in SECTIONS) / len(SECTIONS)

    budget_terms = {
        "low": ["free", "budget", "affordable", "public transport"],
        "mid-range": ["moderate", "mid-range", "value"],
        "luxury": ["premium", "luxury", "private"],
    }
    budget = term_score(norm, budget_terms.get(str(row["budget"]).lower(), []))
    interest = term_score(norm, interests_list(row["interests"]))
    read = readability(text)

    # Duplicate is not part of the paired ablation score because duplicate
    # depends on the order of unrelated generations. We report it separately
    # if needed, but use the same core quality formula with duplicate=0.
    quality = (
        0.30 * coverage
        + 0.20 * budget
        + 0.20 * interest
        + 0.15 * read
        + 0.15 * 100
    )

    return pd.Series({
        "coverage_score": round(coverage, 2),
        "budget_match_score": budget,
        "interest_match_score": interest,
        "readability_score": read,
        "duplicate_score": 0.0,
        "overall_quality_score_ablation": round(quality, 2),
    })


def ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    m = np.mean(x)
    se = stats.sem(x)
    h = stats.t.ppf(0.975, n - 1) * se
    return m - h, m + h


def cohen_dz(diff):
    diff = np.asarray(diff, dtype=float)
    return np.mean(diff) / np.std(diff, ddof=1)


def main():
    df = pd.read_csv(INPUT)
    scored = pd.concat(
        [df, df.apply(score_row, axis=1)],
        axis=1,
    )
    scored.to_csv(OUT, index=False, encoding="utf-8-sig")

    metrics = [
        "coverage_score",
        "budget_match_score",
        "interest_match_score",
        "readability_score",
        "overall_quality_score_ablation",
    ]

    wide_parts = []
    for m in metrics:
        p = scored.pivot(index="case_id", columns="condition", values=m)
        p = p.rename(columns={
            "structured": f"{m}_structured",
            "unstructured": f"{m}_unstructured",
        })
        wide_parts.append(p)

    wide = pd.concat(wide_parts, axis=1).dropna()

    lines = []
    lines.append("GPT-OSS 20B PAIRED ABLATION RESULTS")
    lines.append("=" * 60)
    lines.append(f"Paired cases: {len(wide)}")
    lines.append("")

    for m in metrics:
        a = wide[f"{m}_structured"].to_numpy()
        b = wide[f"{m}_unstructured"].to_numpy()
        d = a - b
        lo, hi = ci95(d)

        # Paired t-test
        t, p_t = stats.ttest_rel(a, b)

        # Wilcoxon can fail when all differences are zero.
        try:
            w, p_w = stats.wilcoxon(a, b)
        except ValueError:
            w, p_w = np.nan, 1.0

        d_z = cohen_dz(d)

        lines.append(m)
        lines.append("-" * 60)
        lines.append(f"Structured mean:   {np.mean(a):.2f}")
        lines.append(f"Unstructured mean: {np.mean(b):.2f}")
        lines.append(f"Mean paired diff:  {np.mean(d):.2f}")
        lines.append(f"95% CI of diff:    [{lo:.2f}, {hi:.2f}]")
        lines.append(f"Paired t-test:     t={t:.3f}, p={p_t:.6g}")
        lines.append(f"Wilcoxon:          W={w}, p={p_w:.6g}")
        lines.append(f"Cohen's dz:        {d_z:.3f}")
        lines.append("")

    SUMMARY.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved: {OUT}")
    print(f"Saved: {SUMMARY}")


if __name__ == "__main__":
    main()
