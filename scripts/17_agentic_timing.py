"""Stage 17: wall-clock timing of the agentic run, read from the git history
(reviewer request, RRPR 2026 camera-ready).

Every stage of the 2 May 2026 run ended in a commit by the agent, so the commit
timestamps (UTC) bound each stage: a stage starts at the previous boundary
commit and ends at its own. The times include the human reviewer-in-the-loop
and the agent's waiting for API calls; they are elapsed time, not compute time.

Writes results/agentic_timing.csv.
"""
from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

START = "10379e4"  # agent instructions committed: the run begins
# (stage, commit that closes it)
STAGES = [
    ("Reproduction plan", "fccfa67"),
    ("Reproduction pipeline (data, LUAR, statistics, figures)", "9ffda6d"),
    ("Extension 1: leakage-free LLM mimics (Opus 4.7, GPT-5.5)", "ca3be12"),
    ("Assessment of reproduction and Extension 1", "8128270"),
    ("Paper draft", "cca7bde"),
    ("Extension 2: detection and diagnostics", "a9c1784"),
    ("Extension 3: adversarial rewriting", "ad3145a"),
]


def commit_time(rev: str) -> datetime:
    out = subprocess.check_output(
        ["git", "show", "-s", "--format=%cI", rev], cwd=REPO_ROOT, text=True
    ).strip()
    return datetime.fromisoformat(out.replace("Z", "+00:00"))


def main() -> None:
    prev = commit_time(START)
    rows = []
    for stage, rev in STAGES:
        end = commit_time(rev)
        rows.append(
            {"stage": stage, "commit": rev,
             "start_utc": prev.strftime("%H:%M"), "end_utc": end.strftime("%H:%M"),
             "minutes": round((end - prev).total_seconds() / 60)}
        )
        prev = end
    df = pd.DataFrame(rows)
    out = REPO_ROOT / "results" / "agentic_timing.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    paper = df["stage"] == "Paper draft"
    print(f"\nall stages: {df.minutes.sum()} min; experiments only: {df.minutes[~paper].sum()} min")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
