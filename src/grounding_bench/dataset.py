"""Load RAGTruth: model answers whose hallucinated spans were marked by people."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

TASKS = ("QA", "Summary", "Data2txt")
QUERIES = {
    "Summary": "Summarize the text.",
    "Data2txt": "Write an overview of this business using only the data.",
}


@dataclass(frozen=True)
class Item:
    id: str
    source_id: str
    task: str
    source: str
    query: str
    answer: str
    supported: bool


def _read(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _order(seed, item_id):
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


def load(root, split, per_task=None, seed=7):
    """Return items for 'train' or 'test'. per_task draws a fixed random sample.

    Labels keep their natural mix. An answer is unsupported if reviewers marked
    any span in it. Refusals and truncated answers are left out.
    """
    root = Path(root)
    if (root / "dataset").is_dir():
        root = root / "dataset"
    sources = {s["source_id"]: s for s in _read(root / "source_info.jsonl")}
    items = []
    for row in _read(root / "response.jsonl"):
        if row["split"] != split or row["quality"] != "good":
            continue
        record = sources[row["source_id"]]
        task, info = record["task_type"], record["source_info"]
        if task == "QA":
            source, query = info["passages"], info["question"]
        else:
            source = info if isinstance(info, str) else json.dumps(info)
            query = QUERIES[task]
        items.append(
            Item(
                str(row["id"]), str(row["source_id"]), task, source, query,
                row["response"], not row["labels"],
            )
        )
    items.sort(key=lambda item: _order(seed, item.id))
    if per_task is None:
        return items
    return [i for t in TASKS for i in [x for x in items if x.task == t][:per_task]]
