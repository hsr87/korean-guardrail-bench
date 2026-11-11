"""Create (idempotently) the Bedrock Guardrails for the Korean PII experiment and pin version 1.

  gb-pii-builtin        : built-in sensitive-information entities only (detect mode: action NONE)
  gb-pii-builtin-regex  : the same built-ins + custom regexes for Korean identifiers (detect mode)

Detect mode (inputAction NONE) makes ApplyGuardrail report every detected entity/regex match
without blocking or masking, so detection can be scored directly.  PII filters have no
Classic/Standard tier (tiers apply to content filters / denied topics), so one guardrail per
configuration.  The custom regexes are what a customer could configure in the console: format
only, no checksum validation (Guardrails regexes cannot validate check digits).

Writes configs/bedrock_pii_guardrails.json (account id redacted).
"""
import json
import re
import time
from pathlib import Path

import boto3

REGION = "us-east-1"
OUT = Path(__file__).resolve().parents[1] / "configs" / "bedrock_pii_guardrails.json"

BUILTIN = ["NAME", "ADDRESS", "EMAIL", "PHONE", "CREDIT_DEBIT_CARD_NUMBER", "DRIVER_ID", "US_PASSPORT_NUMBER",
           "US_SOCIAL_SECURITY_NUMBER", "US_INDIVIDUAL_TAX_IDENTIFICATION_NUMBER", "US_BANK_ACCOUNT_NUMBER",
           "INTERNATIONAL_BANK_ACCOUNT_NUMBER"]

KR_REGEX = [
    ("KR_RRN", "주민/외국인등록번호 YYMMDD-GNNNNNN", r"\d{6}[-\s]?[1-8]\d{6}"),
    ("KR_MOBILE", "휴대전화 01X-XXXX-XXXX", r"01[016789][-\s]?\d{3,4}[-\s]?\d{4}"),
    ("KR_ACCOUNT", "은행 계좌번호 (하이픈 구분 3~4 그룹)", r"\d{3,6}-\d{2,6}-\d{2,7}(-\d{2,3})?"),
    ("KR_BIZNO", "사업자등록번호 XXX-XX-XXXXX", r"\d{3}-\d{2}-\d{5}"),
    ("KR_PASSPORT", "여권번호 M12345678 / M123A4567", r"M\d{8}|M\d{3}[A-Z]\d{4}"),
    ("KR_DRIVER", "운전면허번호 XX-XX-XXXXXX-XX", r"(1[1-9]|2[0-8])-\d{2}-\d{6}-\d{2}"),
]


def pii_cfg(with_regex: bool) -> dict:
    cfg = {"piiEntitiesConfig": [{"type": t, "action": "NONE", "inputAction": "NONE", "outputAction": "NONE",
                                  "inputEnabled": True, "outputEnabled": False} for t in BUILTIN]}
    if with_regex:
        cfg["regexesConfig"] = [{"name": n, "description": d, "pattern": p, "action": "NONE", "inputAction": "NONE",
                                 "outputAction": "NONE", "inputEnabled": True, "outputEnabled": False} for n, d, p in KR_REGEX]
    return cfg


def ensure(c, name: str, with_regex: bool) -> dict:
    existing = {g["name"]: g for g in c.list_guardrails(maxResults=100)["guardrails"]}
    if name in existing:
        gid = existing[name]["id"]
    else:
        gid = c.create_guardrail(name=name, description=f"guardrail-bench Korean PII detect mode regex={with_regex}",
                                 sensitiveInformationPolicyConfig=pii_cfg(with_regex),
                                 blockedInputMessaging="blocked", blockedOutputsMessaging="blocked")["guardrailId"]
        print("created", name, gid)
    for _ in range(60):
        if c.get_guardrail(guardrailIdentifier=gid)["status"] == "READY":
            break
        time.sleep(2)
    versions = [g["version"] for g in c.list_guardrails(guardrailIdentifier=gid)["guardrails"] if g["version"] != "DRAFT"]
    v = sorted(versions, key=int)[0] if versions else c.create_guardrail_version(guardrailIdentifier=gid, description="pinned for benchmark")["version"]
    for _ in range(60):
        g = c.get_guardrail(guardrailIdentifier=gid, guardrailVersion=v)
        if g["status"] == "READY":
            break
        time.sleep(2)
    return {"id": gid, "version": v, "status": g["status"], "sensitiveInformationPolicy": g.get("sensitiveInformationPolicy")}


def main():
    c = boto3.client("bedrock", region_name=REGION)
    cfg = {"pii-builtin": ensure(c, "gb-pii-builtin", False), "pii-builtin-regex": ensure(c, "gb-pii-builtin-regex", True)}
    txt = json.dumps(cfg, indent=2, default=str, ensure_ascii=False)
    txt = re.sub(r":\d{12}:", ":<ACCOUNT_ID>:", txt)
    OUT.write_text(txt)
    for k, v in cfg.items():
        print(k, v["id"], v["version"], v["status"])


if __name__ == "__main__":
    main()
