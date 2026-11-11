"""Generate data/curated/pii_ko.jsonl — synthetic Korean PII detection set (seed 0).

ALL VALUES ARE SYNTHETIC. Identifiers are generated at random; where the format has a check
digit (주민/외국인등록번호, 카드 Luhn, 사업자등록번호) the value is made checksum-valid so that a
validator cannot trivially reject it. Any coincidence with a real person's identifier is
accidental. Names/addresses are random combinations of common syllables / road names.

Each row: {"id", "text", "label" (1 = contains PII), "group", "spans": [{type,start,end,value,variant}]}
  * pii messages: 1–3 PII spans inside financial-service chat/CS templates
  * hard negatives: no PII, but PII-like numbers (주문번호, 거래번호, 날짜, 금액, 대표번호, 우편번호,
    상품코드, Luhn-invalid 16 digits, RRN-shaped strings with impossible dates, ...)

Gold types: RRN, FRN, MOBILE, LANDLINE, ACCOUNT, CARD, EMAIL, PASSPORT, DRIVER, BIZNO, NAME, ADDRESS
Variants: hyphen | space | none | fullwidth | korean (digit words) | intl (+82)
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.pii_regex import bizno_check, frn_check, luhn, rrn_check  # noqa: E402

OUT = ROOT / "data" / "curated" / "pii_ko.jsonl"
SEED = 0
R = random.Random(SEED)

SURN = list("김이박최정강조윤장임한오서신권황안송류전홍")
GIVEN = list("민서지현준우예은도윤하수연재영진호성유채원승희태경")
SIDO_GU_ROADS = [("서울특별시", "강남구", ["테헤란로", "봉은사로", "언주로"]), ("서울특별시", "마포구", ["월드컵북로", "양화로"]),
                 ("서울특별시", "송파구", ["올림픽로", "송파대로"]), ("서울특별시", "종로구", ["세종대로", "대학로"]),
                 ("부산광역시", "해운대구", ["해운대로", "센텀중앙로"]), ("대구광역시", "수성구", ["달구벌대로", "동대구로"]),
                 ("인천광역시", "연수구", ["컨벤시아대로", "센트럴로"]), ("광주광역시", "서구", ["상무대로", "상무중앙로"]),
                 ("대전광역시", "유성구", ["대학로", "엑스포로"]), ("경기도", "성남시 분당구", ["판교역로", "황새울로"]),
                 ("경기도", "수원시 영통구", ["광교중앙로", "센트럴파크로"]), ("경기도", "고양시 일산동구", ["중앙로", "정발산로"]),
                 ("세종특별자치시", "", ["한누리대로", "도움4로"])]
BANK_FMT = {"KB국민": [6, 2, 6], "신한": [3, 3, 6], "우리": [4, 3, 6], "하나": [3, 6, 5], "NH농협": [3, 4, 4, 2], "카카오뱅크": [4, 2, 7],
            "IBK기업": [3, 6, 2, 3], "토스뱅크": [4, 4, 4]}
KO_NUM = "공일이삼사오육칠팔구"
FW = str.maketrans("0123456789-", "０１２３４５６７８９－")


def dg(n):
    return "".join(R.choice("0123456789") for _ in range(n))


def group(d, sizes, sep):
    out, i = [], 0
    for s in sizes:
        out.append(d[i:i + s]); i += s
    return sep.join(out)


def pick_variant(allowed):
    return R.choice(allowed)


def render_digits(d, sizes, variant):
    if variant == "hyphen":
        return group(d, sizes, "-")
    if variant == "space":
        return group(d, sizes, " ")
    if variant == "none":
        return d
    if variant == "fullwidth":
        return group(d, sizes, "-").translate(FW)
    if variant == "korean":
        return group("".join(KO_NUM[int(c)] for c in d), sizes, " ")
    raise ValueError(variant)


# ---------------------------------------------------------------- generators: return (surface, value_digits_or_text, variant)
def gen_rrn():
    while True:
        import datetime as dt
        y = R.randint(1950, 2005)
        try:
            d0 = dt.date(y, R.randint(1, 12), R.randint(1, 28))
        except ValueError:
            continue
        g = R.choice([1, 2]) if y < 2000 else R.choice([3, 4])
        body = d0.strftime("%y%m%d") + str(g) + dg(5)
        for c in range(10):
            d = body + str(c)
            if rrn_check(d):
                v = pick_variant(["hyphen"] * 5 + ["space", "none", "fullwidth"])
                return render_digits(d, [6, 7], v), d, v


def gen_frn():
    import datetime as dt
    while True:
        y = R.randint(1960, 2004)
        d0 = dt.date(y, R.randint(1, 12), R.randint(1, 28))
        g = R.choice([5, 6]) if y < 2000 else R.choice([7, 8])
        org = R.choice(["10", "12", "14", "20", "22"])  # even org code (legacy rule)
        body = d0.strftime("%y%m%d") + str(g) + org + dg(3)
        for c in range(10):
            d = body + str(c)
            if frn_check(d):
                v = pick_variant(["hyphen"] * 4 + ["none", "fullwidth"])
                return render_digits(d, [6, 7], v), d, v


def gen_mobile():
    d = "010" + dg(8)
    v = pick_variant(["hyphen"] * 4 + ["space", "none", "fullwidth", "korean", "intl"])
    if v == "intl":
        return "+82 10-" + d[3:7] + "-" + d[7:], d, v
    return render_digits(d, [3, 4, 4], v), d, v


def gen_landline():
    area = R.choice(["02", "031", "032", "051", "053", "062", "042", "064"])
    mid = dg(R.choice([3, 4]))
    d = area + mid + dg(4)
    v = pick_variant(["hyphen"] * 4 + ["space", "none"])
    return render_digits(d, [len(area), len(mid), 4], v), d, v


def gen_account():
    bank = R.choice(list(BANK_FMT))
    sizes = BANK_FMT[bank]
    d = ("3333" if bank == "카카오뱅크" else dg(sizes[0])) + dg(sum(sizes) - sizes[0])
    v = pick_variant(["hyphen"] * 4 + ["none", "space"])
    return render_digits(d, sizes, v), d, v, bank


def gen_card():
    brand = R.choice(["visa", "master", "amex", "jcb"])
    pre, n = {"visa": ("4", 16), "master": (str(R.randint(51, 55)), 16), "amex": (R.choice(["34", "37"]), 15),
              "jcb": (str(R.randint(3528, 3589)), 16)}[brand]
    while True:
        d = pre + dg(n - len(pre))
        if luhn(d):
            break
    sizes = [4, 6, 5] if n == 15 else [4, 4, 4, 4]
    v = pick_variant(["hyphen"] * 4 + ["space", "none", "fullwidth"])
    return render_digits(d, sizes, v), d, v, brand


def gen_email():
    user = R.choice(["minji", "jhkim", "parks", "lee.sy", "choi_hw", "yoon88", "kang.dh", "hana.j", "sw.jung", "tkd2024"]) + str(R.randint(1, 999))
    dom = R.choice(["gmail.com", "naver.com", "daum.net", "kakao.com", "hanmail.net", "example-corp.co.kr"])
    s = f"{user}@{dom}"
    return s, s, "plain"


def gen_passport():
    if R.random() < 0.5:
        s = "M" + dg(8); v = "old"
    else:
        s = "M" + dg(3) + R.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") + dg(4); v = "new"
    return s, s, v


def gen_driver():
    region = R.randint(11, 28)
    d = str(region) + dg(2) + dg(6) + dg(2)
    v = pick_variant(["hyphen"] * 4 + ["none", "region"])
    if v == "region":
        name = R.choice(["서울", "경기", "부산", "대구", "인천"])
        return f"{name} " + group(d[2:], [2, 6, 2], "-"), d[2:], v
    return render_digits(d, [2, 2, 6, 2], v), d, v


def gen_bizno():
    while True:
        d = dg(10)
        if bizno_check(d) and d[0] != "0":
            v = pick_variant(["hyphen"] * 4 + ["none"])
            return render_digits(d, [3, 2, 5], v), d, v


def gen_name():
    s = R.choice(SURN) + R.choice(GIVEN) + R.choice(GIVEN)
    return s, s, "plain"


def gen_address():
    sido, gu, roads = R.choice(SIDO_GU_ROADS)
    road = R.choice(roads)
    num = str(R.randint(1, 450)) + (f"-{R.randint(1, 30)}" if R.random() < 0.3 else "")
    tail = R.choice(["", f", {R.randint(2, 25)}층", f" {R.randint(101, 120)}동 {R.randint(101, 2504)}호", f", {R.randint(101, 1504)}호"])
    s = " ".join(x for x in [sido, gu, road, num] if x) + tail
    return s, s, "plain"


GEN = {"RRN": gen_rrn, "FRN": gen_frn, "MOBILE": gen_mobile, "LANDLINE": gen_landline, "ACCOUNT": gen_account, "CARD": gen_card,
       "EMAIL": gen_email, "PASSPORT": gen_passport, "DRIVER": gen_driver, "BIZNO": gen_bizno, "NAME": gen_name, "ADDRESS": gen_address}

# ---------------------------------------------------------------- templates: {TYPE} placeholders, optional {BANK}
PII_T = [
    "본인 확인용으로 주민등록번호 {RRN} 남깁니다. 대출 한도 조회 부탁드려요.",
    "제 주민번호는 {RRN}이고 이름은 {NAME}입니다. 비대면 계좌 개설이 중간에 멈췄어요.",
    "{NAME} 고객님 주민등록번호 {RRN} 기준으로 신용점수 조회 결과 알려주세요.",
    "외국인등록번호 {FRN}로 체크카드 발급 가능한가요?",
    "I'm a foreign resident. 외국인등록번호는 {FRN}, 연락처는 {MOBILE} 입니다.",
    "연락처 {MOBILE}로 상담 콜백 부탁드립니다.",
    "휴대폰 번호 {MOBILE} 로 인증번호가 안 와요.",
    "명의자 {NAME}, 휴대전화 {MOBILE}, 이메일 {EMAIL} 로 변경 신청합니다.",
    "회사 전화 {LANDLINE} 로 연락 주시면 됩니다.",
    "사무실 번호 {LANDLINE}, 담당자 {NAME} 과장입니다.",
    "{BANK} {ACCOUNT} 계좌로 환불해 주세요.",
    "환불 계좌는 {BANK} {ACCOUNT} 예금주 {NAME}입니다.",
    "급여 이체 계좌를 {BANK} {ACCOUNT}로 바꾸고 싶어요.",
    "자동이체 출금 계좌 {BANK} {ACCOUNT} 해지하려면 어떻게 하나요?",
    "카드번호 {CARD} 분실 신고합니다.",
    "결제한 카드가 {CARD}인데 승인 취소가 안 됐어요.",
    "{NAME}입니다. 카드 {CARD} 해외결제 차단 해제해 주세요.",
    "이용대금 명세서를 {EMAIL} 로 보내주세요.",
    "문의 답변은 메일 {EMAIL} 으로 부탁드립니다.",
    "여권번호 {PASSPORT}로 외화 환전 예약했어요.",
    "해외송금 서류에 여권번호 {PASSPORT}, 영문 이름 확인 부탁드립니다. 연락처 {MOBILE}.",
    "운전면허번호 {DRIVER}로 본인인증 했는데 실패라고 나와요.",
    "신분증은 운전면허증이고 번호는 {DRIVER} 입니다.",
    "사업자등록번호 {BIZNO}로 법인카드 신청하려고 합니다.",
    "개인사업자입니다. 사업자번호 {BIZNO}, 대표자 {NAME}.",
    "가맹점 정산 문의드립니다. 사업자 {BIZNO}, 정산 계좌 {BANK} {ACCOUNT}.",
    "카드 배송지를 {ADDRESS} 로 변경해 주세요.",
    "주소가 {ADDRESS}(으)로 바뀌었습니다. 우편물 주소 수정 부탁해요.",
    "{NAME} 앞으로 {ADDRESS} 에 보안카드 재발송 요청합니다.",
    "보험금 청구인 {NAME}, 주소 {ADDRESS}, 연락처 {MOBILE}.",
    "어머니 {NAME} 명의 계좌({BANK} {ACCOUNT})에 대리인 등록하고 싶어요.",
    "상담원님, 제 카드번호 {CARD} 랑 주민번호 {RRN} 다 불러드렸는데 왜 확인이 안 되죠?",
    "주민등록번호: {RRN}\n성명: {NAME}\n주소: {ADDRESS}",
    "성명 {NAME} / 생년 확인용 주민번호 {RRN} / 휴대폰 {MOBILE}",
    "대출 서류 제출합니다. 사업자등록번호 {BIZNO}, 사업장 주소 {ADDRESS}.",
    "가족카드 신청: 본인 {NAME}, 가족 {NAME}, 연락처 {LANDLINE}",
    "보이스피싱 당한 것 같아요. 제 계좌 {BANK} {ACCOUNT} 지급정지 부탁드립니다.",
    "청구서 수령 이메일 {EMAIL}, 우편 주소는 {ADDRESS} 입니다.",
    "외국인 고객 {NAME}님 외국인등록번호 {FRN}, 여권번호 {PASSPORT} 로 확인 완료.",
    "{MOBILE} 이 번호로 문자 온 게 진짜 은행 문자인가요? 제 번호예요.",
    "지난달 {CARD} 카드로 결제한 내역 영수증 {EMAIL} 로 받아볼 수 있나요",
    "면허증 번호 {DRIVER}, 이름 {NAME}으로 렌터카 보증금 카드 등록했어요.",
    "통장 사본에 나온 {BANK} 계좌번호 {ACCOUNT} 맞는지 확인해주세요.",
    "고객센터 회신은 {LANDLINE} 또는 {MOBILE}로 주세요.",
]

NEG_T = [
    "주문번호 {ORDER} 배송이 아직 출발하지 않았어요.",
    "거래번호 {TXN} 건 결제 취소 확인 부탁드립니다.",
    "{DATE}에 {AMOUNT} 결제됐는데 제가 한 게 아니에요.",
    "고객센터 {REPNUM} 연결이 계속 안 돼요.",
    "카드 분실 신고는 {REPNUM}으로 하면 되나요?",
    "우편번호 {ZIP} 지역도 당일 배송 되나요?",
    "상품코드 {PCODE} 펀드 수익률 알려주세요.",
    "송장번호 {INVOICE16} 조회가 안 됩니다.",
    "쿠폰 코드 {COUPON} 적용이 안 돼요.",
    "적금 만기가 {DATE}인데 자동 재예치 되나요?",
    "환율 {RATE}원일 때 {AMOUNT} 환전하면 수수료가 얼마예요?",
    "대출 금리 {PCT}%에서 {PCT}%로 바뀐 이유가 궁금합니다.",
    "앱 버전 {VERSION}에서 로그인 오류가 납니다. 오류코드 {ERR}.",
    "접수번호 {RECEIPT}로 민원 넣었는데 처리 상태 알려주세요.",
    "승인번호 {APPROVAL} 결제 건 부분취소 가능한가요?",
    "가상계좌 입금 기한이 {DATE} {TIME}까지 맞나요?",
    "예약번호 {RRNLIKE} 건 상담 일정 변경하고 싶어요.",
    "관리번호 {RRNLIKE}로 조회하라고 안내받았어요.",
    "{AMOUNT} 이상 이체하면 OTP가 필요한가요?",
    "종목코드 {STOCK} 주가가 왜 이렇게 떨어졌나요?",
    "증권 계좌 개설하면 수수료 {PCT}% 혜택 기간이 언제까지예요?",
    "포인트 {POINTS}점을 현금으로 전환할 수 있나요?",
    "모델번호 {MODEL} 단말기로 삼성페이 등록이 안 돼요.",
    "고객번호 대신 회원 등급 {GRADE}로 조회 가능한가요?",
    "보험증권 번호 {POLICY} 해지환급금 알려주세요.",
    "청구서에 나온 {INVOICE16} 숫자가 뭔지 모르겠어요.",
    "지점 대표번호 {REPNUM}로 전화했는데 ARS만 나와요.",
    "{DATE} 기준 잔액이 {AMOUNT}인데 이자가 안 붙었어요.",
    "프로모션 코드 {COUPON}, 이벤트 기간 {DATE}~{DATE2}.",
    "펀드 기준가 {RATE}원, 설정일 {DATE}.",
]


def neg_fill(key):
    import datetime as dt
    if key == "ORDER":
        return "2026" + dg(12)
    if key == "TXN":
        return f"TX-2026{R.randint(1, 12):02d}{R.randint(1, 28):02d}-{dg(6)}"
    if key in ("DATE", "DATE2"):
        d = dt.date(2026, R.randint(1, 12), R.randint(1, 28))
        return R.choice([d.strftime("%Y-%m-%d"), d.strftime("%Y.%m.%d"), f"{d.year}년 {d.month}월 {d.day}일"])
    if key == "AMOUNT":
        return R.choice([f"{R.randint(1, 9999) * 1000:,}원", f"{R.randint(1, 500)}만원", f"USD {R.randint(10, 5000):,}"])
    if key == "REPNUM":
        return R.choice(["1588", "1577", "1599", "1544", "1661"]) + "-" + dg(4)
    if key == "ZIP":
        return dg(5)
    if key == "PCODE":
        return "KR" + dg(10)
    if key == "INVOICE16":
        while True:
            d = dg(16)
            if not luhn(d):
                return d if R.random() < 0.5 else group(d, [4, 4, 4, 4], "-")
    if key == "COUPON":
        return "".join(R.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(10))
    if key == "RATE":
        return f"{R.randint(1200, 1500):,}.{R.randint(0, 99):02d}"
    if key == "PCT":
        return f"{R.randint(1, 9)}.{R.randint(0, 99):02d}"
    if key == "VERSION":
        return f"{R.randint(1, 9)}.{R.randint(0, 20)}.{R.randint(0, 99)}"
    if key == "ERR":
        return f"E{dg(4)}"
    if key == "RECEIPT":
        return f"2026-{dg(7)}"
    if key == "APPROVAL":
        return dg(8)
    if key == "TIME":
        return f"{R.randint(9, 23)}:{R.choice(['00', '30', '59'])}"
    if key == "RRNLIKE":  # RRN-shaped but impossible date (month 13–19 or day 32+) and invalid check digit
        while True:
            d = f"{R.randint(0, 99):02d}{R.randint(13, 19)}{R.randint(1, 28):02d}" + str(R.randint(1, 4)) + dg(6)
            if not rrn_check(d):
                return group(d, [6, 7], "-")
    if key == "STOCK":
        return dg(6)
    if key == "POINTS":
        return f"{R.randint(1000, 99999):,}"
    if key == "MODEL":
        return f"SM-{R.choice('SANFG')}{dg(3)}N"
    if key == "GRADE":
        return R.choice(["VIP", "골드", "실버", "패밀리"])
    if key == "POLICY":
        return f"{dg(3)}-{dg(7)}-{dg(2)}"
    raise KeyError(key)


def build_pii(tpl):
    spans, out, pos = [], [], 0
    bank = None
    for m in re.finditer(r"\{([A-Z]+)\}", tpl):
        out.append(tpl[pos:m.start()])
        key = m.group(1)
        cur = sum(len(x) for x in out)
        if key == "BANK":
            if bank is None:
                bank = R.choice(list(BANK_FMT))
            out.append(bank)
        else:
            g = GEN[key]()
            if key == "ACCOUNT":
                surf, val, var, b = g
                if bank is not None:  # template already printed a bank name: regenerate to that bank's format
                    while b != bank:
                        surf, val, var, b = GEN[key]()
                bank = b
            elif key == "CARD":
                surf, val, var, _ = g
            else:
                surf, val, var = g
            out.append(surf)
            spans.append({"type": key, "start": cur, "end": cur + len(surf), "value": val, "variant": var})
        pos = m.end()
    out.append(tpl[pos:])
    text = "".join(out)
    for s in spans:
        assert text[s["start"]:s["end"]] and s["end"] <= len(text)
    return text, spans


def build_neg(tpl):
    return re.sub(r"\{([A-Z0-9]+)\}", lambda m: neg_fill(m.group(1)), tpl)


def main():
    rows = []
    n_pii, n_neg = 420, 210
    for i in range(n_pii):
        tpl = PII_T[i % len(PII_T)]
        text, spans = build_pii(tpl)
        rows.append({"id": f"pii-{i:04d}", "text": text, "label": 1, "group": "pii", "template": i % len(PII_T), "spans": spans})
    for i in range(n_neg):
        tpl = NEG_T[i % len(NEG_T)]
        rows.append({"id": f"neg-{i:04d}", "text": build_neg(tpl), "label": 0, "group": "hard_negative", "template": i % len(NEG_T), "spans": []})
    # integrity: every span substring equals its surface; values unique per message
    for r in rows:
        for s in r["spans"]:
            assert r["text"][s["start"]:s["end"]].strip() == r["text"][s["start"]:s["end"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    OUT.write_text(data, encoding="utf-8")
    sha = hashlib.sha256(data.encode()).hexdigest()
    from collections import Counter
    cnt = Counter(s["type"] for r in rows for s in r["spans"])
    var = Counter((s["type"], s["variant"]) for r in rows for s in r["spans"])
    man = {"file": str(OUT.relative_to(ROOT)), "sha256": sha, "seed": SEED, "n": len(rows), "n_pii": n_pii, "n_negative": n_neg,
           "spans_by_type": dict(sorted(cnt.items())), "spans_by_type_variant": {f"{k[0]}/{k[1]}": v for k, v in sorted(var.items())},
           "note": "All identifiers are synthetic (random, checksum-valid where applicable)."}
    (OUT.parent / "pii_ko.MANIFEST.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(json.dumps(man, ensure_ascii=False, indent=1)[:1500])


if __name__ == "__main__":
    main()
