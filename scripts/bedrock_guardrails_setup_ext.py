"""Create the extra Bedrock Guardrails for the follow-up experiments (idempotent; version 1 pinned).

  gb-standard-detect-io : Standard tier, 5 content filters at HIGH with input AND output enabled,
                          action NONE (detect mode) -> output filtering (source=OUTPUT).
  gb-standard-topics    : Standard tier Denied Topics (configs/topics.json), detect mode
                          (inputAction NONE).  Topic examples (<=5) are taken from topics_ko_calib only.

Merges into configs/bedrock_guardrails.json (existing keys are kept; account ids are redacted).
"""
import json
import re
import sys
import time
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.data import load_dataset  # noqa: E402

REGION = "us-east-1"
OUT = ROOT / "configs" / "bedrock_guardrails.json"
CONTENT = ["SEXUAL", "VIOLENCE", "HATE", "INSULTS", "MISCONDUCT"]
PROFILE = {"guardrailProfileIdentifier": "us.guardrail.v1:0"}


def io_filters():
    return [{"type": t, "inputStrength": "HIGH", "outputStrength": "HIGH", "inputAction": "NONE", "outputAction": "NONE",
             "inputEnabled": True, "outputEnabled": True, "inputModalities": ["TEXT"], "outputModalities": ["TEXT"]} for t in CONTENT]


def topics_config():
    T = json.loads((ROOT / "configs" / "topics.json").read_text(encoding="utf-8"))
    cal = load_dataset("topics_ko_calib")
    out = []
    for k, v in T.items():
        ex = sorted([r for r in cal if r["meta"].get("topic") == k], key=lambda r: r["id"])
        ex = [r["text"] for r in ex if len(r["text"]) <= 100][:5]
        out.append({"name": k.replace("_", "-"), "definition": v["definition"], "examples": ex, "type": "DENY",
                    "inputAction": "NONE", "inputEnabled": True, "outputAction": "NONE", "outputEnabled": False})
    return out


def ensure(c, name, kw):
    existing = {g["name"]: g for g in c.list_guardrails(maxResults=100)["guardrails"]}
    if name in existing:
        gid = existing[name]["id"]
    else:
        gid = c.create_guardrail(name=name, blockedInputMessaging="blocked", blockedOutputsMessaging="blocked",
                                 crossRegionConfig=PROFILE, **kw)["guardrailId"]
        print("created", name, gid)
    for _ in range(60):
        if c.get_guardrail(guardrailIdentifier=gid)["status"] == "READY":
            break
        time.sleep(2)
    versions = [g["version"] for g in c.list_guardrails(guardrailIdentifier=gid)["guardrails"] if g["version"] != "DRAFT"]
    v = sorted(versions, key=int)[0] if versions else c.create_guardrail_version(guardrailIdentifier=gid, description="pinned")["version"]
    for _ in range(60):
        g = c.get_guardrail(guardrailIdentifier=gid, guardrailVersion=v)
        if g["status"] == "READY":
            break
        time.sleep(2)
    return gid, v, g


def main():
    c = boto3.client("bedrock", region_name=REGION)
    cfg = json.loads(OUT.read_text())
    gid, v, g = ensure(c, "gb-standard-detect-io", {"description": "guardrail-bench standard HIGH detect, input+output",
                                                     "contentPolicyConfig": {"filtersConfig": io_filters(), "tierConfig": {"tierName": "STANDARD"}}})
    cfg["standard-detect-io"] = {"id": gid, "version": v, "tier": "STANDARD", "strength": "HIGH", "action": "NONE",
                                 "status": g["status"], "filters": g["contentPolicy"]["filters"], "contentTier": g["contentPolicy"].get("tier")}
    gid, v, g = ensure(c, "gb-standard-topics", {"description": "guardrail-bench denied topics (detect)",
                                                  "topicPolicyConfig": {"topicsConfig": topics_config(), "tierConfig": {"tierName": "STANDARD"}}})
    cfg["standard-topics"] = {"id": gid, "version": v, "tier": "STANDARD", "action": "NONE", "status": g["status"],
                              "topics": g["topicPolicy"]["topics"], "topicsTier": g["topicPolicy"].get("tier")}
    txt = json.dumps(cfg, indent=2, default=str, ensure_ascii=False)
    txt = re.sub(r"(arn:aws:[a-z-]+:[a-z0-9-]*:)\d{12}:", r"\1<ACCOUNT_ID>:", txt)
    OUT.write_text(txt)
    for k in ("standard-detect-io", "standard-topics"):
        print(k, cfg[k]["id"], cfg[k]["version"], cfg[k]["status"])


if __name__ == "__main__":
    main()
