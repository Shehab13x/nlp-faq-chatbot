# nlp-faq-chatbot

A FAQ chatbot for a freelance Python developer's site: rules for the obvious messages, a trained text classifier for everything else, and an honest "I cannot help with that" when nothing is confident enough.

![Session](outputs/session.png)

## What it does

Three layers, in order:

1. **Rules** - short greetings, thanks and one-word price questions are matched by regex, so "hi" never depends on a model score.
2. **Classifier** (default) - logistic regression over word (1-2 gram) and character (3-5 gram) TF-IDF features, trained on the labelled example messages in `data/intents.json`.
3. **Similarity** (`--mode similarity`) - plain cosine similarity to the nearest example. Kept because it needs no training step and is worth comparing on the same test set.

If the top score is below the confidence threshold the bot answers with the `fallback` intent instead of guessing. Replies come from `data/intents.json`, so the content is editable without touching code.

## How to run

```bash
pip install -r requirements.txt
python chatbot.py                                    # interactive
python chatbot.py --message "how much for a scraper?" --debug
python chatbot.py --mode similarity --message "do you use Django?"
python evaluate.py                                   # accuracy + confusion matrix
python scripts/tune_threshold.py                     # threshold sweep on a dev split
python scripts/render_session.py                     # session.txt + session.png
```

## Results

18 intents, 270 labelled example messages, 67 hand-written test messages that are not in the training data.

| Mode | Unseen accuracy | Training-pattern accuracy |
| --- | --- | --- |
| **Classifier** (shipped default) | **76.1% (51/67)** | 100% |
| Similarity | 64.2% (43/67) | 100% |

Of the 67 test messages, 58 were answered by the classifier, 6 fell back to the "cannot help" reply, and 3 were caught by the rules.

The confidence threshold matters more than the model:

| Threshold | Classifier accuracy | Messages answered by the model |
| --- | --- | --- |
| 0.10 | 79.1% | 64 of 67 |
| 0.20 (shipped) | 76.1% | 58 of 67 |
| 0.30 | 71.6% | 51 of 67 |

A sweep on a dev split of the training patterns (`scripts/tune_threshold.py`, 5-fold) preferred 0.10, but at 0.10 the bot almost never admits it cannot help. 0.20 costs 3 points of accuracy and keeps a real hand-off path, which is the right trade for a client-facing bot.

![Confusion matrix](outputs/confusion_matrix.png)

Where it fails, from `outputs/metrics.json`:

- **Neighbouring intents.** "do you need money before starting" goes to `process` (0.58) instead of `payment`; "what if I want to add a feature later" goes to `support` instead of `revisions`. The topics genuinely overlap, and 15 examples per intent is not enough to separate them.
- **Vocabulary it has never seen.** "can I see some of your previous work" lands in `process`; "do you have a github I can look at" falls back. Neither phrase appears in the training patterns in any form.
- **Genuinely ambiguous questions.** "do you know django rest framework" is both a tech-stack and a Django question, and the labels disagree with each other, not with the model.

## What it demonstrates

- A hybrid design that uses each layer for what it is good at, instead of forcing a model to handle "hi".
- A real evaluation harness: unseen test set, training accuracy reported next to it as a leakage check, per-intent precision and recall, and every error listed with its score.
- Model selection on a dev split rather than on the test set, and a shipped threshold chosen for behaviour, not for the best number.
- Error analysis that names the cause instead of hiding behind an average.
- Content separated from code: `intents.json` is editable by the person who owns the business.

## Model path

The rules and the JSON file stay; the middle layer is meant to be swapped. `FaqBot.classify` returns `{tag, score, source, top}`, and `respond` turns a tag into a reply, so any matcher that produces a tag and a score drops in.

1. **Now:** TF-IDF + logistic regression. Milliseconds, no GPU, trains on 270 sentences.
2. **Next step:** sentence embeddings (`sentence-transformers`, `all-MiniLM-L6-v2`) with cosine similarity, which handles paraphrase much better than n-grams. Same interface, one dependency, a few hundred MB.
3. **If the data grows:** fine-tune a small transformer on a few thousand real customer messages, with a held-out test set and the same error analysis.

Each step is worth doing only after collecting real messages from the chat, which is also how the intent list should be corrected.

## Limits

- **English only.** No Arabic support yet. The intent layer is language-agnostic, but every pattern would need a counterpart.
- **No conversation memory.** Each message is classified on its own, so "and how long?" after a pricing question has no context.
- **Small and hand-written.** 270 patterns written by one person, and 67 test messages is a small test set: a 3-point accuracy difference here is two messages.
- **The prices and delivery times in the replies are placeholders** for the demo. Edit `data/intents.json` before using this on a real site.
- **Not connected to anything.** No live chat widget, no email hand-off, no logging. It is a CLI and a library.

## About this project

A portfolio demo built to practise and show NLP and evaluation work in Python. The conversation in the screenshot is a scripted run of the real code. It is not client work. Built with AI assistance.
