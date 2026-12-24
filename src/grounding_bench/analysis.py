"""Metrics, calibration and confidence intervals.

The positive class is an UNSUPPORTED answer, because that is what we must catch.
Everything is tuned on the calibration split and reported on the test split.
"""
import random


def counts(pairs):
    """pairs: (label, predicted), True means supported. Returns tp, fp, fn, tn."""
    tp = fp = fn = tn = 0
    for label, predicted in pairs:
        if label:
            tn, fp = (tn + 1, fp) if predicted else (tn, fp + 1)
        else:
            fn, tp = (fn + 1, tp) if predicted else (fn, tp + 1)
    return tp, fp, fn, tn


def metrics(c):
    tp, fp, fn, tn = c
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "accuracy": (tp + tn) / sum(c) if sum(c) else 0.0,
    }


def f1(pairs):
    return metrics(counts(pairs))["f1"]


def auc(pairs):
    """Chance that a random supported answer outscores an unsupported one."""
    ordered = sorted((score, label) for label, score in pairs)
    positives = sum(label for _, label in ordered)
    negatives = len(ordered) - positives
    if not positives or not negatives:
        return None
    rank_sum, i = 0.0, 0
    while i < len(ordered):
        j = i
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        rank_sum += sum(label for _, label in ordered[i:j]) * (i + 1 + j) / 2
        i = j
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _grid(scores, steps):
    """Cut points at score quantiles, plus one above every score."""
    ordered = sorted(scores)
    picks = {ordered[round(k * (len(ordered) - 1) / steps)] for k in range(steps + 1)}
    return [0.0, *sorted(picks - {0.0}), ordered[-1] + 1e-6]


def best_threshold(labels, scores, steps=100):
    return max(
        _grid(scores, steps),
        key=lambda t: f1((y, s >= t) for y, s in zip(labels, scores)),
    )


def cascade(score, low, high, model_verdict):
    """Trust the cheap score at the extremes. Ask the model in between."""
    if score < low:
        return False
    return True if score >= high else model_verdict


def calibrate_cascade(labels, scores, verdicts, tolerance=0.01, steps=40):
    """Fewest model calls with calibration F1 within tolerance of model-only."""
    target = f1(zip(labels, verdicts)) - tolerance
    best = None
    grid = _grid(scores, steps)
    for i, low in enumerate(grid):
        for high in grid[i:]:
            pairs = [
                (y, cascade(s, low, high, v))
                for y, s, v in zip(labels, scores, verdicts)
            ]
            value = f1(pairs)
            if value < target:
                continue
            calls = sum(low <= s < high for s in scores)
            key = (calls, -value)
            if best is None or key < best[0]:
                best = (key, low, high)
    return best[1], best[2]


def bootstrap(clusters, labels, systems, draws=2000, seed=7):
    """95% F1 intervals, and intervals for each system minus the last one.

    Answers sharing a source are resampled together because they are related.
    """
    names, groups = list(systems), {}
    for i, cluster in enumerate(clusters):
        groups.setdefault(cluster, []).append(i)
    table = [
        [counts((labels[i], systems[n][i]) for i in idx) for n in names]
        for idx in groups.values()
    ]
    rng, samples = random.Random(seed), {n: [] for n in names}
    for _ in range(draws):
        chosen = rng.choices(table, k=len(table))
        for k, name in enumerate(names):
            total = [sum(col) for col in zip(*(row[k] for row in chosen))]
            samples[name].append(metrics(total)["f1"])

    def interval(values):
        ordered = sorted(values)
        return ordered[int(0.025 * draws)], ordered[int(0.975 * draws) - 1]

    reference = samples[names[-1]]
    return (
        {n: interval(v) for n, v in samples.items()},
        {
            n: interval([a - b for a, b in zip(v, reference)])
            for n, v in samples.items()
            if n != names[-1]
        },
    )
