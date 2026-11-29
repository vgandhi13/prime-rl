"""Normalized exact match (SQuAD/HotpotQA normalization: lower-case, drop punctuation, articles and
extra whitespace). A prediction is correct if it matches the gold answer or any listed alias."""

import re
import string

_PUNCT = set(string.punctuation)


def normalize_text(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def answer_exact_match(example: dict, prediction: str) -> bool:
    gold = example["answer"]
    answers = [gold] if isinstance(gold, str) else list(gold)
    pred = normalize_text(prediction)
    return any(pred == normalize_text(a) for a in answers)
