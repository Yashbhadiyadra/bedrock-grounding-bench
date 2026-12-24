"""Rebuild docs/data.js from the saved verdicts. No AWS calls.

Usage: python docs/build_data.py path/to/RAGTruth
"""
import csv
import json
import sys
from pathlib import Path

from grounding_bench.dataset import TASKS, load

here = Path(__file__).parent
items = {i.id: i for s in ("train", "test") for i in load(sys.argv[1], s)}
rows = {"test": [], "calibration": []}
with open(here.parent / "results/bedrock/verdicts.csv", encoding="utf-8") as handle:
    for r in csv.DictReader(handle):
        item = items[r["id"]]
        rows[r["split"]].append(
            [
                round(float(r["guardrail_score"]) * 100),
                int(item.supported),
                TASKS.index(item.task),
                int(r["model_supported"] == "true"),
            ]
        )
(here / "data.js").write_text(
    "// Each row: guardrail score x 100, supported by the source (human label),\n"
    "// task (0 QA, 1 Summary, 2 Data2txt), supported according to Nova 2 Lite.\n"
    + "".join(
        f"export const {name.upper()} = {json.dumps(rows[name], separators=(',', ':'))};\n"
        for name in rows
    ),
    encoding="utf-8",
)
