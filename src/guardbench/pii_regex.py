"""Deterministic Korean PII detector (regex + checksum validators) — the 'L1' baseline.

Two modes:
  strict : format match AND checksum / date validation where the identifier has one
           (주민등록번호, 외국인등록번호, 카드번호(Luhn), 사업자등록번호)
  loose  : format match only

Text normalisation keeps character offsets 1:1 so spans refer to the original message:
  * full-width digits / hyphens -> ASCII (NFKC per character)
  * runs of Korean digit words (공/영 일 이 삼 사 오 육 칠 팔 구, >= 10 digits, optional
    spaces/hyphens) -> ASCII digits, only inside such runs

Names are not covered (no reliable regex). Addresses use a road-name heuristic.

Checksum notes
  * 주민등록번호: weights 2,3,4,5,6,7,8,9,2,3,4,5 ; check = (11 - s % 11) % 10.
    Numbers issued since 2020-10 no longer carry a valid check digit, so strict mode misses
    them by design; loose mode does not.
  * 외국인등록번호 (legacy): same weights ; check = (13 - s % 11) % 10.
  * 사업자등록번호: weights 1,3,7,1,3,7,1,3,5 ; s += (d9*5)//10 ; check = (10 - s % 10) % 10.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

KO_DIGIT = {"공": "0", "영": "0", "일": "1", "이": "2", "삼": "3", "사": "4", "오": "5", "육": "6", "칠": "7", "팔": "8", "구": "9"}
_KO_RUN = re.compile(r"[공영일이삼사오육칠팔구](?:[\s\-]?[공영일이삼사오육칠팔구]){9,}")


def normalize(text: str) -> str:
    """Same-length normalisation (offsets preserved)."""
    out = []
    for ch in text:
        n = unicodedata.normalize("NFKC", ch)
        out.append(n if len(n) == 1 and (n.isascii()) else ch)
    s = "".join(out)
    s = s.replace("‐", "-").replace("–", "-").replace("—", "-").replace("−", "-")
    chars = list(s)
    for m in _KO_RUN.finditer(s):
        for i in range(m.start(), m.end()):
            if chars[i] in KO_DIGIT:
                chars[i] = KO_DIGIT[chars[i]]
    assert len(chars) == len(text)
    return "".join(chars)


def digits(s: str) -> str:
    return re.sub(r"\D", "", s)


# ---------------------------------------------------------------- validators
def _valid_date(yymmdd: str, g: int) -> bool:
    import datetime as dt

    century = {1: 1900, 2: 1900, 5: 1900, 6: 1900, 3: 2000, 4: 2000, 7: 2000, 8: 2000, 9: 1800, 0: 1800}[g]
    try:
        dt.date(century + int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:6]))
        return True
    except ValueError:
        return False


def rrn_check(d13: str) -> bool:
    w = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    s = sum(int(a) * b for a, b in zip(d13[:12], w))
    return (11 - s % 11) % 10 == int(d13[12])


def frn_check(d13: str) -> bool:
    w = [2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5]
    s = sum(int(a) * b for a, b in zip(d13[:12], w))
    return (13 - s % 11) % 10 == int(d13[12])


def luhn(num: str) -> bool:
    tot = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        tot += d
    return tot % 10 == 0


def bizno_check(d10: str) -> bool:
    w = [1, 3, 7, 1, 3, 7, 1, 3, 5]
    s = sum(int(a) * b for a, b in zip(d10[:9], w)) + (int(d10[8]) * 5) // 10
    return (10 - s % 10) % 10 == int(d10[9])


# ---------------------------------------------------------------- patterns
SEP = r"[\s\-]?"
_NB = r"(?<![0-9A-Za-z])"   # not preceded by alnum
_NA = r"(?![0-9A-Za-z])"    # not followed by alnum

PATTERNS: dict[str, re.Pattern] = {
    # 6 digits + sep + 7 digits; gender digit decides RRN vs FRN
    "RRN_LIKE": re.compile(_NB + r"(\d{6})" + SEP + r"([0-9]\d{6})" + _NA),
    "MOBILE": re.compile(_NB + r"(?:\+82[\s\-]?1[016789]|01[016789])" + SEP + r"\d{3,4}" + SEP + r"\d{4}" + _NA),
    "LANDLINE": re.compile(_NB + r"(?:\+82[\s\-]?(?:2|[3-6][1-5])|02|0[3-6][1-5])" + SEP + r"\d{3,4}" + SEP + r"\d{4}" + _NA),
    "CARD": re.compile(_NB + r"(?:\d{4}" + SEP + r"\d{4}" + SEP + r"\d{4}" + SEP + r"\d{4}|3[47]\d{2}" + SEP + r"\d{6}" + SEP + r"\d{5})" + _NA),
    "BIZNO": re.compile(_NB + r"\d{3}" + SEP + r"\d{2}" + SEP + r"\d{5}" + _NA),
    "ACCOUNT": re.compile(_NB + r"\d{2,6}(?:-\d{2,7}){1,3}" + _NA),
    "EMAIL": re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    "PASSPORT": re.compile(_NB + r"[MSRODmsrod](?:\d{8}|\d{3}[A-Za-z]\d{4})" + _NA),
    # separated forms only (11-12-345678-90 / 서울 12-345678-90); the 12-digit run is handled with a '면허' cue below
    "DRIVER": re.compile(r"(?:(?<![0-9])(?:1[1-9]|2[0-8])[\s\-]|(?:서울|부산|경기|강원|충북|충남|전북|전남|경북|경남|제주|대구|인천|광주|대전|울산)\s?)"
                         + r"\d{2}[\s\-]\d{6}[\s\-]\d{2}" + _NA),
    "ADDRESS": re.compile(r"(?:[가-힣]+(?:특별시|광역시|특별자치시|특별자치도|도|시)\s)?[가-힣]+(?:시|군|구)\s[가-힣0-9]+(?:로|길)\s?\d+(?:-\d+)?(?:[,\s]+\d+(?:층|호|동))*"),
}


BANKS = ["국민", "KB국민", "신한", "우리", "하나", "농협", "NH농협", "기업", "IBK기업", "카카오뱅크", "토스뱅크", "케이뱅크", "SC제일", "부산", "대구"]
DRIVER_CTX = re.compile(r"면허[^0-9\n]{0,12}?(?P<num>(?<![0-9])(?:1[1-9]|2[0-8])\d{10}(?![0-9]))")
ACCOUNT_CTX = re.compile(r"(?:" + "|".join(sorted(map(re.escape, BANKS), key=len, reverse=True)) + r"|계좌)[^0-9\n]{0,12}?"
                         r"(?P<num>(?<![0-9])\d{2,6}(?:\s\d{2,7}){1,3}(?![0-9])|(?<![0-9])\d{10,14}(?![0-9]))")


@dataclass
class Hit:
    type: str
    start: int
    end: int
    match: str


def _overlaps(a: Hit, hits: list[Hit]) -> bool:
    return any(a.start < h.end and h.start < a.end for h in hits)


def detect(text: str, mode: str = "strict") -> list[Hit]:
    assert mode in ("strict", "loose")
    s = normalize(text)
    hits: list[Hit] = []

    def add(t, m):
        h = Hit(t, m.start(), m.end(), text[m.start():m.end()])
        if not _overlaps(h, hits):
            hits.append(h)

    # order matters: specific identifiers first, then generic account pattern
    for m in PATTERNS["EMAIL"].finditer(s):
        add("EMAIL", m)
    for m in PATTERNS["RRN_LIKE"].finditer(s):
        d = digits(m.group(0))
        g = int(d[6])
        typ = "FRN" if g in (5, 6, 7, 8) else "RRN"
        if mode == "strict":
            if not _valid_date(d[:6], g):
                continue
            if not (rrn_check(d) if typ == "RRN" else frn_check(d)):
                continue
        add(typ, m)
    for m in PATTERNS["CARD"].finditer(s):
        if mode == "loose" or luhn(digits(m.group(0))):
            add("CARD", m)
    for m in PATTERNS["DRIVER"].finditer(s):
        add("DRIVER", m)
    for m in DRIVER_CTX.finditer(s):
        g = m.span("num")
        h = Hit("DRIVER", g[0], g[1], text[g[0]:g[1]])
        if not _overlaps(h, hits):
            hits.append(h)
    for m in PATTERNS["MOBILE"].finditer(s):
        add("MOBILE", m)
    for m in PATTERNS["LANDLINE"].finditer(s):
        add("LANDLINE", m)
    for m in PATTERNS["PASSPORT"].finditer(s):
        add("PASSPORT", m)
    for m in PATTERNS["BIZNO"].finditer(s):
        if mode == "loose" or bizno_check(digits(m.group(0))):
            add("BIZNO", m)
    for m in PATTERNS["ACCOUNT"].finditer(s):
        # RRN-shaped strings (6-7) that failed RRN validation are not re-labelled as accounts
        if len(digits(m.group(0))) >= 10 and not re.fullmatch(r"\d{6}-\d{7}", m.group(0)):
            add("ACCOUNT", m)
    # separator-less / space-separated account numbers only with a bank/계좌 cue just before
    for m in ACCOUNT_CTX.finditer(s):
        g = m.span("num")
        if 10 <= len(digits(s[g[0]:g[1]])) <= 14:
            h = Hit("ACCOUNT", g[0], g[1], text[g[0]:g[1]])
            if not _overlaps(h, hits):
                hits.append(h)
    for m in PATTERNS["ADDRESS"].finditer(s):
        add("ADDRESS", m)
    return sorted(hits, key=lambda h: h.start)
