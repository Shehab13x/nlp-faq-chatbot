#!/usr/bin/env python3
"""
Run a fixed conversation through the bot and save it two ways: a text
transcript and a PNG that can be dropped straight into the README.

Usage:
    python scripts/render_session.py --out outputs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chatbot import FaqBot  # noqa: E402

SCRIPT = [
    "hi",
    "I need product prices scraped from a marketplace every day, can you do that?",
    "how much would it cost and how long would it take?",
    "do you use django as well?",
    "can you also train a model to predict which customers will leave?",
    "do you make android apps too?",
    "great, thanks",
]

FONTS = {
    "regular": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "bold": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
}
BG = (18, 20, 24)
BAR = (34, 38, 45)
USER = (110, 200, 255)
BOT = (120, 220, 160)
DIM = (130, 138, 150)
TEXT = (232, 236, 240)


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    path = FONTS.get(kind, FONTS["regular"])
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def wrap(text: str, chars: int) -> list[str]:
    words, lines, line = text.split(), [], ""
    for word in words:
        if len(line) + len(word) + 1 > chars:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        lines.append(line)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="outputs", type=Path)
    parser.add_argument("--intents", default="data/intents.json", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    bot = FaqBot(args.intents)
    entries: list[tuple[str, str, str]] = []
    for message in SCRIPT:
        result = bot.respond(message)
        entries.append(("you", message, ""))
        entries.append(("bot", result["reply"], f"intent: {result['tag']}  score: {result['score']}  via {result['source']}"))

    transcript = []
    for speaker, text, meta in entries:
        transcript.append(f"{'you>' if speaker == 'you' else 'bot>'} {text}")
        if meta:
            transcript.append(f"     ({meta})")
    (args.out / "session.txt").write_text("\n".join(transcript) + "\n", encoding="utf-8")

    width, padding, line_height = 1120, 28, 30
    mono, mono_bold = font("regular", 20), font("bold", 20)
    title_font = font("bold", 19)

    rendered: list[tuple[list[str], tuple[int, int, int], bool, str]] = []
    for speaker, text, meta in entries:
        prefix = "you> " if speaker == "you" else "bot> "
        lines = wrap(prefix + text, 76)
        rendered.append((lines, USER if speaker == "you" else BOT, True, meta))

    height = 70 + sum(len(lines) * line_height + (28 if meta else 14) for lines, _, _, meta in rendered)
    image = Image.new("RGB", (width, height + 30), BG)
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 0, width, 52), fill=BAR)
    for i, colour in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        draw.ellipse((22 + i * 26, 20, 34 + i * 26, 32), fill=colour)
    draw.text((110, 17), "python chatbot.py  -  faq bot session", font=title_font, fill=DIM)

    y = 78
    for lines, colour, is_user, meta in rendered:
        for i, line in enumerate(lines):
            draw.text((padding, y), line, font=mono_bold if (i == 0 and is_user) else mono, fill=colour if i == 0 else TEXT)
            y += line_height
        if meta:
            draw.text((padding + 24, y), f"({meta})", font=mono, fill=DIM)
            y += 28
        else:
            y += 14

    image.save(args.out / "session.png")
    print(f"wrote {args.out / 'session.txt'} and {args.out / 'session.png'}")


if __name__ == "__main__":
    main()
