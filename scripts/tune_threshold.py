#!/usr/bin/env python3
"""
Pick the confidence threshold on a dev split of the training patterns, so the
number used in evaluate.py is not tuned on the test set.

Five-fold split over the labelled patterns: train on four folds, score the
held-out fold at every candidate threshold, then average.

Usage:
    python scripts/tune_threshold.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chatbot import build_vectorizer  # noqa: E402

CANDIDATES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]


def main() -> None:
    data = json.loads(Path("data/intents.json").read_text(encoding="utf-8"))
    patterns, tags = [], []
    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            patterns.append(pattern)
            tags.append(intent["tag"])

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores: dict[float, list[float]] = {c: [] for c in CANDIDATES}

    for train_idx, dev_idx in folds.split(patterns, tags):
        vectorizer = build_vectorizer()
        matrix = vectorizer.fit_transform([patterns[i] for i in train_idx])
        model = LogisticRegression(C=10, max_iter=3000, class_weight="balanced")
        model.fit(matrix, [tags[i] for i in train_idx])

        dev_matrix = vectorizer.transform([patterns[i] for i in dev_idx])
        probabilities = model.predict_proba(dev_matrix)
        for threshold in CANDIDATES:
            hits = 0
            for row, index in zip(probabilities, dev_idx):
                predicted = model.classes_[int(row.argmax())] if row.max() >= threshold else "fallback"
                hits += predicted == tags[index]
            scores[threshold].append(hits / len(dev_idx))

    print(f"{'threshold':>9}  dev accuracy")
    for threshold in CANDIDATES:
        print(f"{threshold:>9.2f}  {np.mean(scores[threshold]):.3f} +/- {np.std(scores[threshold]):.3f}")
    best = max(CANDIDATES, key=lambda c: np.mean(scores[c]))
    print(f"\nbest threshold on dev: {best:.2f} ({np.mean(scores[best]):.3f})")


if __name__ == "__main__":
    main()
