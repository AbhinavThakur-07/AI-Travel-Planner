# GPT-OSS 20B Paired Ablation Package

This package is prepared from the uploaded AI Travel Planner codebase.

## Purpose

The ablation tests whether the **structured prompting design** improves itinerary
quality compared with a simpler prompt.

The two conditions keep the same:
- destination
- trip duration
- budget
- travel style
- accommodation
- interests
- travel pace
- model: `openai/gpt-oss-20b`
- system safety instruction

The main difference is the prompt structure.

### Structured condition

Uses the application's current prompt:
- evidence-aware travel instruction
- verified destination instruction
- traveler profile
- explicit 14-section checklist
- H2/H3 formatting instruction
- day-wise morning/afternoon/evening requirements

### Unstructured condition

Uses the same seven traveler inputs but removes:
- explicit persona/structured formatting instruction
- 14-section checklist
- forced section headings
- detailed day-part formatting requirement

This is the experimental control.

## Important

No API key is included in this package.

Create or use your existing `.env` in the project containing:

```text
GROQ_API_KEY=your_key_here
```

## Step 1 — Install dependencies

From the `ablation` folder:

```powershell
python -m pip install pandas scipy python-dotenv groq
```

## Step 2 — Run the paired generation

```powershell
python run_ablation.py
```

The script is resume-safe.

If Groq gives a 429, you can stop with Ctrl+C and run the same command later.
Already saved cases are skipped.

Outputs:

```text
outputs/ablation_generations.csv
outputs/ablation_generations.json
```

## Step 3 — Score the results

After both conditions have enough paired cases:

```powershell
python evaluate_ablation.py
```

Outputs:

```text
outputs/ablation_scored.csv
outputs/ablation_summary.txt
```

The summary includes:
- structured mean
- unstructured mean
- mean paired difference
- 95% confidence interval
- paired t-test
- Wilcoxon signed-rank test
- Cohen's dz effect size

## Research reporting rule

Do not change the numbers to make the result look better.

If the unstructured condition performs similarly or better, report that honestly.
The value of the ablation is that it tests the hypothesis rather than assuming it.

## One methodological note

The app's duplicate score depends on the order of previously stored itineraries.
For a paired prompt ablation, the evaluation script therefore reports the core
quality score without allowing generation order to create an artificial advantage.

The original app's evaluator remains unchanged.
