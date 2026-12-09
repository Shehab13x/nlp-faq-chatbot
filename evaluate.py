#!/usr/bin/env python3
"""
Measure the chatbot on a hand-written test set it was never trained on, for both
matching modes, and write the confusion matrix for the default mode.

Reports accuracy on unseen utterances, accuracy on the training patterns (the
leakage check), per-intent precision and recall, and every misclassification.

Usage:
    python evaluate.py --test data/test_set.csv --out outputs
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from chatbot import DEFAULT_THRESHOLD, FaqBot


def run_mode(mode: str, intents: Path, rows: list[dict], threshold: float) -> dict:
    bot = FaqBot(intents, threshold=threshold, mode=mode)
    truths, preds, sources, errors = [], [], [], []
    for row in rows:
        result = bot.classify(row["utterance"])
        truths.append(row["tag"])
        preds.append(result["tag"])
        sources.append(result["source"])
        if result["tag"] != row["tag"]:
            errors.append({"utterance": row["utterance"], "expected": row["tag"],
                           "predicted": result["tag"], "score": result["score"]})

    train_preds = [bot.classify(pattern)["tag"] for pattern in bot.patterns]
    labels = sorted(set(truths) | set(preds))
    return {
        "mode": mode,
        "test_accuracy": round(float(accuracy_score(truths, preds)), 4),
        "train_accuracy": round(float(accuracy_score(bot.pattern_tags, train_preds)), 4),
        "answered_by": {s: sources.count(s) for s in sorted(set(sources))},
        "correct": int(sum(t == p for t, p in zip(truths, preds))),
        "total": len(rows),
        "per_intent": {
            label: {k: round(float(v), 3) for k, v in stats.items()}
            for label, stats in classification_report(
                truths, preds, labels=labels, zero_division=0, output_dict=True
            ).items()
            if isinstance(stats, dict)
        },
        "errors": errors,
        "_truths": truths,
        "_preds": preds,
        "_labels": labels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--intents", default="data/intents.json", type=Path)
    parser.add_argument("--test", default="data/test_set.csv", type=Path)
    parser.add_argument("--out", default="outputs", type=Path)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with args.test.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    results = {mode: run_mode(mode, args.intents, rows, args.threshold)
               for mode in ("classifier", "similarity")}

    default = results["classifier"]
    labels = default["_labels"]
    matrix = confusion_matrix(default["_truths"], default["_preds"], labels=labels, normalize="true")

    fig, ax = plt.subplots(figsize=(9, 7.6))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("predicted intent")
    ax.set_ylabel("true intent")
    ax.set_title(
        f"Confusion matrix, classifier mode, {default['total']} unseen messages\n"
        f"accuracy {default['test_accuracy']:.1%} (row-normalised)"
    )
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(args.out / "confusion_matrix.png")
    plt.close(fig)

    metrics = {
        "test_utterances": len(rows),
        "threshold": args.threshold,
        "comparison": {
            mode: {
                "test_accuracy": r["test_accuracy"],
                "train_accuracy": r["train_accuracy"],
                "correct": r["correct"],
                "total": r["total"],
                "answered_by": r["answered_by"],
                "errors": len(r["errors"]),
            }
            for mode, r in results.items()
        },
        "per_intent": default["per_intent"],
        "errors": default["errors"],
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"test utterances: {len(rows)}   threshold: {args.threshold}")
    for mode, r in results.items():
        print(f"{mode:<11} unseen accuracy {r['test_accuracy']:.1%} ({r['correct']}/{r['total']})"
              f"  |  training patterns {r['train_accuracy']:.1%}  |  answered by {r['answered_by']}")
    print("\nmisclassified (classifier mode):")
    for error in default["errors"]:
        print(f"  - {error['utterance']!r}: expected {error['expected']}, got {error['predicted']} ({error['score']})")


if __name__ == "__main__":
    main()
