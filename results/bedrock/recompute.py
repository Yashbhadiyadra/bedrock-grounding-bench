"""Recompute the headline numbers from verdicts.csv. No AWS calls.

Usage: python results/bedrock/recompute.py path/to/RAGTruth
"""
import csv
import sys
from pathlib import Path

from grounding_bench.analysis import auc, counts, metrics
from grounding_bench.dataset import load

labels = {i.id: i.supported for s in ("train", "test") for i in load(sys.argv[1], s)}
with open(Path(__file__).with_name("verdicts.csv"), encoding="utf-8") as handle:
    rows = [r for r in csv.DictReader(handle) if r["split"] == "test"]
truth = [labels[r["id"]] for r in rows]
scores = [float(r["guardrail_score"]) for r in rows]


def show(name, predicted):
    m = metrics(counts(zip(truth, predicted)))
    print(f"{name:16}", "  ".join(f"{k} {v:.3f}" for k, v in m.items()))


for threshold in (0.5, 0.7, 0.8, 0.9, 0.95):
    show(f"guardrail {threshold}", [s >= threshold for s in scores])
show("model", [r["model_supported"] == "true" for r in rows])
print(f"guardrail AUC    {auc(list(zip(truth, scores))):.3f}")
