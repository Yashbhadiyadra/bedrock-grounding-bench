"""Run a judge over many items, saving each verdict so a run can resume."""
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from botocore.exceptions import ClientError, ConnectionError, ReadTimeoutError

from .judges import JudgeError

TRANSIENT = {
    "ThrottlingException", "ServiceUnavailableException", "ModelTimeoutException",
    "InternalServerException", "ModelNotReadyException", "ModelErrorException",
}


def cost(row, prices):
    return (
        row.get("input_tokens", 0) * prices["input_per_million"] / 1e6
        + row.get("output_tokens", 0) * prices["output_per_million"] / 1e6
        + row.get("text_units", 0) * prices["units_per_thousand"] / 1e3
    )


def _read_all(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def read_rows(path):
    """Latest row for each item. A later retry replaces an earlier error."""
    return {row["id"]: row for row in _read_all(path)}


def _check(judge, item):
    row = {"id": item.id, "config": judge.config}
    try:
        verdict = judge.check(item.source, item.query, item.answer).to_dict()
        row["predicted"] = verdict.pop("supported")
        return row | verdict
    except JudgeError as err:
        return row | {"predicted": None, "error": str(err)} | err.usage
    except (ConnectionError, ReadTimeoutError) as err:
        return row | {"predicted": None, "error": type(err).__name__}
    except ClientError as err:
        code = err.response["Error"]["Code"]
        if code not in TRANSIENT:
            raise  # wrong ID, no access: stop now instead of failing every item
        return row | {"predicted": None, "error": code}


def run(judge, items, path, workers=4, prices=None, max_usd=None):
    """Returns (rows, spent). Stops starting new work once max_usd is reached."""
    earlier = _read_all(path)
    rows = {row["id"]: row for row in earlier}
    if any(row["config"] != judge.config for row in rows.values()):
        raise ValueError(f"{path} holds results from another setup, use a new folder")
    spent = sum(cost(r, prices) for r in earlier) if prices else 0.0
    todo = iter([i for i in items if rows.get(i.id, {}).get("predicted") is None])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as out, ThreadPoolExecutor(workers) as pool:
        while max_usd is None or spent < max_usd:
            batch = list(islice(todo, workers))
            if not batch:
                break
            for row in pool.map(lambda item: _check(judge, item), batch):
                rows[row["id"]] = row
                spent += cost(row, prices) if prices else 0.0
                out.write(json.dumps(row) + "\n")
            out.flush()
    return rows, spent
