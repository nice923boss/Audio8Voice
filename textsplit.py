"""Text preparation for Audio8: sentence chunking and Traditional -> Simplified conversion.

Audio8 Preview mispronounces Traditional characters (CER ~20%); converting with
OpenCC t2s brings it to 0~3% (AUDIO8_SPIKE.md 5.2). The GUI keeps showing Traditional.
"""

import re

import opencc

MAX_CHARS = 80
_SENTENCE = re.compile(r"[^。！？；!?;\n]+(?:[。！？；!?;]+[」』\"”’）)]*)?")
_CLAUSE = re.compile(r"[^，、,：:]+[，、,：:]*")
_TO_SIMPLIFIED = opencc.OpenCC("t2s").convert


def to_model_text(text: str) -> str:
    return _TO_SIMPLIFIED(text)


def _pieces(sentence: str) -> list[str]:
    if len(sentence) <= MAX_CHARS:
        return [sentence]
    pieces = []
    for clause in _CLAUSE.findall(sentence):
        pieces += [clause[i : i + MAX_CHARS] for i in range(0, len(clause), MAX_CHARS)]
    return pieces


def split_text(text: str) -> list[str]:
    """Split into chunks of at most MAX_CHARS, cutting at sentence ends first, then clauses."""
    chunks: list[str] = []
    current = ""
    for sentence in _SENTENCE.findall(text):
        sentence = sentence.strip()
        if sentence and re.match(r"\w", sentence[-1]):
            sentence += "。"  # a line without punctuation still needs a pause after it
        for piece in _pieces(sentence):
            if current and len(current) + len(piece) > MAX_CHARS:
                chunks.append(current)
                current = ""
            current += piece
    if current:
        chunks.append(current)
    return [c for c in chunks if re.search(r"\w", c)]
