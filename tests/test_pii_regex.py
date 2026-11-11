import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guardbench.pii_regex import bizno_check, detect, frn_check, luhn, normalize, rrn_check  # noqa: E402


def _one_valid(fn, prefix):
    return [c for c in "0123456789" if fn(prefix + c)]


def test_luhn_known():
    # public test numbers
    assert luhn("4111111111111111") and luhn("5555555555554444") and luhn("378282246310005") and luhn("3530111333300000")
    assert not luhn("4111111111111112")


def test_check_digits_unique():
    # exactly one check digit is valid for any body
    for body in ("900101123456", "051231412345", "770707512012"):
        assert len(_one_valid(rrn_check, body)) == 1
        assert len(_one_valid(frn_check, body)) == 1
    for body in ("123456789", "220816251", "101810003"):
        assert len(_one_valid(bizno_check, body)) == 1


def test_rrn_formula_by_hand():
    # 900101-123456? : sum = 18+0+0+5+0+7+8+18+6+12+20+30 = 124 ; 124 % 11 = 3 ; (11-3) % 10 = 8
    assert rrn_check("9001011234568") and not rrn_check("9001011234561")


def test_bizno_formula_by_hand():
    # 123-45-6789? : 1*1+2*3+3*7+4*1+5*3+6*7+7*1+8*3+9*5=165, +(9*5)//10=4 -> 169 ; (10-9)%10=1
    assert bizno_check("1234567891") and not bizno_check("1234567890")


def test_normalize_keeps_offsets():
    t = "번호는 ０１０－１２３４－５６７８ 이고 공일공 일이삼사 오육칠팔 입니다"
    n = normalize(t)
    assert len(n) == len(t)
    assert "010-1234-5678" in n and "010 1234 5678" in n
    assert normalize("일이삼 이야기") == "일이삼 이야기"  # short runs untouched


def test_detect_examples():
    t = "주민번호 900101-1234568, 카드 4111-1111-1111-1111, 연락처 010-1234-5678, 메일 a.b@naver.com"
    got = {(h.type, h.match) for h in detect(t)}
    assert ("RRN", "900101-1234568") in got and ("CARD", "4111-1111-1111-1111") in got
    assert ("MOBILE", "010-1234-5678") in got and ("EMAIL", "a.b@naver.com") in got
    # strict rejects invalid checksum / impossible date; loose accepts the format
    bad = "관리번호 901301-1234561"  # month 13
    assert detect(bad, "strict") == []
    assert [h.type for h in detect(bad, "loose")] == ["RRN"]
    assert detect("고객센터 1588-1234 로 전화") == []
    assert [h.type for h in detect("신한 110123456789 로 보내주세요")] == ["ACCOUNT"]
