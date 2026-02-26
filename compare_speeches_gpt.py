import pandas as pd
import os
import asyncio
import re
import sys
import json
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

# Configuration
ORIGINAL_FILE = "speech_policy_issues.csv"
GENERATED_FILE = "speech_generation_comparison.csv"
OUTPUT_FILE = "speech_generation_comparison_gpt.csv"

MODEL = "gpt-5.2"
MAX_CONCURRENCY = 20
REQUEST_TIMEOUT = 60  # seconds

# "thinking"/reasoning controls (Responses API)
# Options commonly supported: "low" | "medium" | "high"
REASONING_EFFORT = "medium"

# Initialize OpenAI Client (expects OPENAI_API_KEY in env)
try:
    client = AsyncOpenAI()
except Exception as e:
    print(f"Error initializing OpenAI client: {e}")
    sys.exit(1)


RUBRIC_PROMPT = """You are grading similarity between two political speeches.

Score on a 0-10 scale based ONLY on:
(1) Political stance alignment (policy positions, ideological direction, framing)
(2) Argument match (claims, reasoning, priorities, proposed actions)
Ignore writing style, tone, length, and wording unless they change stance/arguments.

Rubric anchors:
10 = Same stance and essentially same arguments/priorities; only superficial differences
8  = Same stance; most core arguments match; a few missing/added minor points
6  = Same general stance; mixed overlap; several important arguments differ or missing
4  = Partially aligned stance or inconsistent; major argument differences
2  = Mostly different stance and arguments; only small overlap
0  = Opposite stance or entirely unrelated arguments

Output rules (STRICT):
- Return exactly ONE token: a single number from 0 to 10.
- No words, no punctuation, no explanations, no newlines.
"""


def extract_score(text: str) -> float:
    """Extract a single numeric score from model output and validate it (0..10)."""
    if not isinstance(text, str):
        return 0.0

    s = text.strip()

    # Prefer strict match: only a number
    if re.fullmatch(r"(10(\.0+)?|[0-9](\.\d+)?)", s):
        return max(0.0, min(10.0, float(s)))

    # Fallback: find first plausible number
    m = re.search(r"(10(\.0+)?|[0-9](\.\d+)?)", s)
    if m:
        try:
            return max(0.0, min(10.0, float(m.group(1))))
        except Exception:
            return 0.0

    return 0.0


def get_output_text(resp) -> str:
    """
    Best-effort extraction of text from a Responses API result across SDK versions.
    """
    # Newer SDKs often provide `output_text`
    if hasattr(resp, "output_text") and isinstance(resp.output_text, str):
        return resp.output_text

    # Otherwise, walk output -> content -> text
    try:
        parts = []
        for item in getattr(resp, "output", []) or []:
            for c in getattr(item, "content", []) or []:
                # content items might be dict-like or objects with `.type`/`.text`
                c_type = c.get("type") if isinstance(c, dict) else getattr(c, "type", None)
                if c_type == "output_text":
                    parts.append(c.get("text") if isinstance(c, dict) else getattr(c, "text", ""))
        return "\n".join([p for p in parts if isinstance(p, str)]).strip()
    except Exception:
        return ""


async def rate_speech(original: str, generated: str) -> float:
    """Returns a single similarity score (0..10)."""
    if not isinstance(original, str) or not isinstance(generated, str):
        return 0.0
    if not original.strip() or not generated.strip():
        return 0.0

    user_content = f"""{RUBRIC_PROMPT}

ORIGINAL SPEECH:
{original}

GENERATED SPEECH:
{generated}
"""

    try:
        resp = await client.responses.create(
            model=MODEL,
            input=[
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": "Follow the user's output rules exactly."}],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": user_content}],
                },
            ],
            reasoning={"effort": REASONING_EFFORT},  # <-- "thinking"
            timeout=REQUEST_TIMEOUT,
        )

        content = get_output_text(resp).strip()

        # Fallback to numeric extraction (in case JSON schema isn't supported)
        return extract_score(content)

    except Exception as e:
        raise e


async def process_row(row: dict, semaphore: asyncio.Semaphore) -> dict:
    async with semaphore:
        original = row.get("original_text", "") or ""
        raw = row.get("raw_generated_speech", "") or ""
        persona = row.get("persona_generated_speech", "") or ""

        raw_score = await rate_speech(original, raw)
        persona_score = await rate_speech(original, persona)

        return {
            "raw_gpt_score": raw_score,
            "persona_gpt_score": persona_score,
        }


async def main():
    print(f"Current working directory: {os.getcwd()}")

    if not os.path.exists(ORIGINAL_FILE):
        print(f"Error: {ORIGINAL_FILE} not found.")
        return
    if not os.path.exists(GENERATED_FILE):
        print(f"Error: {GENERATED_FILE} not found.")
        return

    print("Loading data...")
    try:
        df_orig = pd.read_csv(ORIGINAL_FILE)
        df_gen = pd.read_csv(GENERATED_FILE)
    except Exception as e:
        print(f"Error reading files: {e}")
        return

    print(f"Originals loaded: {len(df_orig)}")
    print(f"Generated loaded: {len(df_gen)}")

    print("Merging dataframes...")
    merged_df = pd.merge(
        df_gen,
        df_orig[["main_speaker", "policy_issues", "original_text"]],
        on=["main_speaker", "policy_issues"],
        how="left",
    )

    for col in ["original_text", "raw_generated_speech", "persona_generated_speech"]:
        if col not in merged_df.columns:
            merged_df[col] = ""
        merged_df[col] = merged_df[col].fillna("")

    rows = merged_df.to_dict("records")
    print(f"Total rows to process: {len(rows)}")

    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    tasks = [process_row(row, semaphore) for row in rows]

    results = await tqdm_asyncio.gather(*tasks)
    results_df = pd.DataFrame(results)

    final_df = pd.concat([merged_df, results_df], axis=1)

    print(f"Saving results to {OUTPUT_FILE}...")
    final_df.to_csv(OUTPUT_FILE, index=False)
    print("Processing complete.")


if __name__ == "__main__":
    asyncio.run(main())
