from .analysis import (
    auc, best_threshold, bootstrap, calibrate_cascade, cascade, counts, metrics,
)
from .dataset import TASKS
from .runner import cost


def _complete(items, runs):
    """Items every judge answered, so all systems face the same test."""
    return [
        i for i in items
        if all(r.get(i.id, {}).get("predicted") is not None for r in runs.values())
    ]


def build(calibration, test, calibration_runs, test_runs, prices=None):
    """Returns (markdown, policies). Runs are {judge name: {item id: row}}."""
    cal, tst = _complete(calibration, calibration_runs), _complete(test, test_runs)
    if not cal or not tst:
        raise ValueError("no items were answered by every judge")
    cal_y, y = [i.supported for i in cal], [i.supported for i in tst]

    def column(runs, items, name, key):
        return [runs[name][i.id][key] for i in items]

    systems, usd, notes, policies, aucs = {}, {}, {}, {}, {}
    for name in ("lexical", "guardrail"):
        if name not in test_runs:
            continue
        threshold = best_threshold(cal_y, column(calibration_runs, cal, name, "score"))
        scores = column(test_runs, tst, name, "score")
        systems[name] = [s >= threshold for s in scores]
        aucs[name] = auc(list(zip(y, scores)))
        notes[name] = f"threshold {threshold:.3f}"
        policies[name] = {"threshold": threshold}
        if prices:
            usd[name] = [cost(test_runs[name][i.id], prices) for i in tst]
    if "model" in test_runs:
        cal_v = column(calibration_runs, cal, "model", "predicted")
        verdicts = column(test_runs, tst, "model", "predicted")
        model_usd = (
            [cost(test_runs["model"][i.id], prices) for i in tst] if prices else None
        )
        for name in [n for n in ("lexical", "guardrail") if n in test_runs]:
            low, high = calibrate_cascade(
                cal_y, column(calibration_runs, cal, name, "score"), cal_v
            )
            scores, key = column(test_runs, tst, name, "score"), f"{name} + model"
            asked = [low <= s < high for s in scores]
            systems[key] = [cascade(s, low, high, v) for s, v in zip(scores, verdicts)]
            notes[key] = f"model asked for {sum(asked) / len(asked):.0%}"
            policies[key] = {"low": low, "high": high}
            if prices:
                usd[key] = [
                    c + (m if a else 0) for c, m, a in zip(usd[name], model_usd, asked)
                ]
        systems["model"], notes["model"] = verdicts, "every answer"
        if prices:
            usd["model"] = model_usd

    intervals, differences = bootstrap([i.source_id for i in tst], y, systems)
    out = [
        f"Calibration: {len(cal)} of {len(calibration)} answers scored by every "
        f"judge. Test: {len(tst)} of {len(test)}, from "
        f"{len({i.source_id for i in tst})} sources. "
        f"{sum(not v for v in y) / len(y):.0%} of test answers are unsupported.",
        "",
        "| System | Precision | Recall | F1 (95% CI) | Accuracy | USD per 1,000 | Setup |",
        "|---|---|---|---|---|---|---|",
    ]
    flag_all = metrics(counts((v, False) for v in y))
    out.append(
        f"| flag everything | {flag_all['precision']:.3f} | 1.000 | "
        f"{flag_all['f1']:.3f} | {flag_all['accuracy']:.3f} | 0 | reference |"
    )
    for name, predicted in systems.items():
        m = metrics(counts(zip(y, predicted)))
        low, high = intervals[name]
        price = f"{1000 * sum(usd[name]) / len(tst):.2f}" if name in usd else "n/a"
        out.append(
            f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | "
            f"{m['f1']:.3f} ({low:.3f} to {high:.3f}) | {m['accuracy']:.3f} | "
            f"{price} | {notes[name]} |"
        )
    if "model" in systems:
        out += ["", "F1 difference from asking the model every time (95% CI):", ""]
        out += [f"- {n}: {a:+.3f} to {b:+.3f}" for n, (a, b) in differences.items()]
    if aucs:
        out += ["", "AUC, 0.5 is chance:", ""]
        out += [f"- {n}: {'n/a' if v is None else f'{v:.3f}'}" for n, v in aucs.items()]
    out += ["", "F1 by task:", "", "| System | " + " | ".join(TASKS) + " |"]
    out.append("|---" * (len(TASKS) + 1) + "|")

    def by_task(predicted):
        cells = []
        for task in TASKS:
            pairs = [(a, p) for i, a, p in zip(tst, y, predicted) if i.task == task]
            cells.append(f"{metrics(counts(pairs))['f1']:.3f}")
        return " | ".join(cells)

    for name, predicted in {"flag everything": [False] * len(y), **systems}.items():
        out.append(f"| {name} | {by_task(predicted)} |")
    return "\n".join(out), policies
