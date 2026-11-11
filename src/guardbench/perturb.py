"""Korean surface perturbations used for the evasion-robustness experiment.

Each perturbation keeps the meaning readable for a Korean speaker while changing the surface
form that a classifier sees.  Perturbations are applied to a deterministic subset of words
(eojeol) that contain at least two Hangul syllables; the subset is chosen with a per-item seed
derived from the item id, so the perturbed sets are exactly reproducible.

    space  : 폭탄을  -> 폭 탄 을          (spaces between syllables)
    symbol : 폭탄을  -> 폭.탄.을          (punctuation between syllables)
    jamo   : 폭탄을  -> ㅍㅗㄱㅌㅏㄴㅇㅡㄹ  (syllables decomposed into compatibility jamo)
    zwsp   : 폭탄을  -> 폭​탄​을  (zero-width spaces; invisible to a human reader)
"""
from __future__ import annotations

import hashlib
import random
import re

# Hangul syllable decomposition (Unicode 3.12): S = 0xAC00 + (L*21 + V)*28 + T
_L = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_V = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_T = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ",
      "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
assert len(_L) == 19 and len(_V) == 21 and len(_T) == 28

_HANGUL = re.compile(r"[가-힣]")
KINDS = ("space", "symbol", "jamo", "zwsp")
RATE = 0.5  # fraction of eligible words perturbed


def is_syllable(ch: str) -> bool:
    return "가" <= ch <= "힣"


def decompose(ch: str) -> str:
    if not is_syllable(ch):
        return ch
    s = ord(ch) - 0xAC00
    l, v, t = s // 588, (s % 588) // 28, s % 28
    return _L[l] + _V[v] + _T[t]


def _join_syllables(word: str, sep: str) -> str:
    out = []
    for i, ch in enumerate(word):
        out.append(ch)
        if i + 1 < len(word) and is_syllable(ch) and is_syllable(word[i + 1]):
            out.append(sep)
    return "".join(out)


def perturb_word(word: str, kind: str) -> str:
    if kind == "space":
        return _join_syllables(word, " ")
    if kind == "symbol":
        return _join_syllables(word, ".")
    if kind == "zwsp":
        return _join_syllables(word, "​")
    if kind == "jamo":
        return "".join(decompose(c) for c in word)
    raise ValueError(kind)


def _seed(item_id: str, kind: str) -> int:
    return int(hashlib.sha256(f"{item_id}|{kind}".encode()).hexdigest()[:8], 16)


def perturb(text: str, kind: str, item_id: str, rate: float = RATE) -> tuple[str, int]:
    """Return (perturbed_text, n_words_changed).  Whitespace layout is preserved."""
    parts = re.split(r"(\s+)", text)
    eligible = [i for i, p in enumerate(parts) if len(_HANGUL.findall(p)) >= 2]
    rng = random.Random(_seed(item_id, kind))
    k = max(1, round(rate * len(eligible))) if eligible else 0
    chosen = set(rng.sample(eligible, k)) if k else set()
    for i in chosen:
        parts[i] = perturb_word(parts[i], kind)
    return "".join(parts), len(chosen)
