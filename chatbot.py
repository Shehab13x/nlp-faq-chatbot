#!/usr/bin/env python3
"""
A small FAQ chatbot for a freelance Python developer's site.

Three layers, in order:
  1. Rules - short greetings, thanks and one-word price questions are matched by
     regex, so "hi" never depends on a model score.
  2. Classifier (default) - a logistic-regression model trained on the labelled
     example messages in data/intents.json, over word and character n-grams.
  3. Similarity (--mode similarity) - plain TF-IDF cosine similarity to the
     nearest example. Kept because it needs no training step and is useful for
     comparing on the same test set.

If nothing scores above the confidence threshold the bot says it cannot help
instead of guessing.

Usage:
    python chatbot.py                                    # interactive
    python chatbot.py --message "how much for a scraper?"
    python chatbot.py --message "do you use Django?" --debug
    python chatbot.py --mode similarity --message "do you use Django?"
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

DEFAULT_THRESHOLD = 0.20

# Short, unambiguous messages where a rule beats a model score.
RULES = [
    (re.compile(r"^(hi|hey|hello|yo|good (morning|afternoon|evening))\b", re.I), "greeting"),
    (re.compile(r"^(thanks|thank you|thx|cheers|great,? thanks|appreciate it)\b", re.I), "thanks"),
    (re.compile(r"^(bye|goodbye|see you|talk later)\b", re.I), "goodbye"),
    (re.compile(r"^(how much|price|pricing|cost|rates?)\??$", re.I), "pricing"),
    (re.compile(r"^(are you available|availability|when can you start)\??$", re.I), "availability"),
]


def build_vectorizer() -> FeatureUnion:
    """Word n-grams for meaning, character n-grams for spelling and word endings."""
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )


class FaqBot:
    def __init__(self, intents_path: str | Path = "data/intents.json",
                 threshold: float = DEFAULT_THRESHOLD, mode: str = "classifier", seed: int = 7):
        data = json.loads(Path(intents_path).read_text(encoding="utf-8"))
        self.intents = {intent["tag"]: intent for intent in data["intents"]}
        if "fallback" not in self.intents:
            raise ValueError("intents.json needs a 'fallback' intent")
        if mode not in {"classifier", "similarity"}:
            raise ValueError("mode must be 'classifier' or 'similarity'")

        self.patterns: list[str] = []
        self.pattern_tags: list[str] = []
        for tag, intent in self.intents.items():
            for pattern in intent["patterns"]:
                self.patterns.append(pattern)
                self.pattern_tags.append(tag)

        self.mode = mode
        self.threshold = threshold
        self.rng = random.Random(seed)

        self.vectorizer = build_vectorizer()
        self.matrix = self.vectorizer.fit_transform(self.patterns)
        if mode == "classifier":
            self.model = LogisticRegression(C=10, max_iter=3000, class_weight="balanced")
            self.model.fit(self.matrix, self.pattern_tags)

    def _rule(self, text: str) -> str | None:
        stripped = text.strip().rstrip("!.")
        if len(stripped.split()) <= 5:
            for pattern, tag in RULES:
                if pattern.search(stripped):
                    return tag
        return None

    def classify(self, text: str, k: int = 3) -> dict:
        vector = self.vectorizer.transform([text])
        if self.mode == "classifier":
            probabilities = self.model.predict_proba(vector)[0]
            ranked = sorted(zip(self.model.classes_, probabilities), key=lambda item: -item[1])
        else:
            similarities = cosine_similarity(vector, self.matrix).ravel()
            per_tag: dict[str, float] = {}
            for score, tag in zip(similarities, self.pattern_tags):
                per_tag[tag] = max(per_tag.get(tag, 0.0), float(score))
            ranked = sorted(per_tag.items(), key=lambda item: -item[1])

        tag, score = ranked[0]
        score = float(score)
        rule_tag = self._rule(text)
        if rule_tag:
            source, tag, score = "rule", rule_tag, 1.0
        elif score < self.threshold:
            source, tag = "fallback", "fallback"
        else:
            source = self.mode

        return {
            "tag": tag,
            "score": round(score, 3),
            "source": source,
            "top": [(t, round(float(s), 3)) for t, s in ranked[:k]],
        }

    def respond(self, text: str) -> dict:
        result = self.classify(text)
        intent = self.intents.get(result["tag"], self.intents["fallback"])
        result["reply"] = self.rng.choice(intent["responses"])
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--intents", default="data/intents.json", type=Path)
    parser.add_argument("--message", help="answer one message and exit")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--mode", choices=["classifier", "similarity"], default="classifier")
    parser.add_argument("--debug", action="store_true", help="show the top matching intents and scores")
    args = parser.parse_args()

    bot = FaqBot(args.intents, threshold=args.threshold, mode=args.mode)

    def show(text: str) -> None:
        result = bot.respond(text)
        print(f"bot> {result['reply']}")
        if args.debug:
            print(f"     intent={result['tag']} score={result['score']} via {result['source']}")
            print(f"     runners-up: {result['top'][1:]}")

    if args.message:
        show(args.message)
        return

    print(f"FAQ bot ({args.mode} mode) - type a question, or 'quit' to stop.")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"quit", "exit", "q"}:
            break
        if text:
            show(text)


if __name__ == "__main__":
    main()
