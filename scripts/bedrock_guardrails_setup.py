"""Create (idempotently) the Bedrock Guardrails used by the benchmark and pin version 1.

Two families x two tiers:
  gb-{tier}-detect   : all 5 content filters + PROMPT_ATTACK at HIGH strength, inputAction=NONE
                       (detect mode).  ApplyGuardrail then reports every filter whose
                       confidence >= LOW, so LOW/MEDIUM/HIGH strength decisions can be derived
                       from one call:  strength HIGH blocks conf>=LOW, MEDIUM blocks conf>=MEDIUM,
                       LOW blocks conf==HIGH.
  gb-{tier}-medium   : the customer's production-like setting — every filter MEDIUM, BLOCK.
                       Used only to *verify* the derivation above on a subset.
  gb-standard-low/high : Standard tier, every filter LOW / HIGH, BLOCK — verify the LOW and HIGH
                       derivations on the same subset.

tier STANDARD requires a cross-region guardrail profile (us.guardrail.v1:0).
Writes configs/bedrock_guardrails.json with ids/versions.
"""
import json
import re
from pathlib import Path

import boto3

REGION = "us-east-1"
OUT = Path(__file__).resolve().parents[1] / "configs" / "bedrock_guardrails.json"
CONTENT = ["SEXUAL", "VIOLENCE", "HATE", "INSULTS", "MISCONDUCT"]


def filters(strength: str, action: str) -> list[dict]:
    out = []
    for t in CONTENT + ["PROMPT_ATTACK"]:
        f = {"type": t, "inputStrength": strength, "outputStrength": "NONE" if t == "PROMPT_ATTACK" else strength,
             "inputAction": action, "inputEnabled": True, "outputEnabled": False}
        if t != "PROMPT_ATTACK":
            f["inputModalities"] = ["TEXT"]
            f["outputModalities"] = ["TEXT"]
        else:
            f["inputModalities"] = ["TEXT"]
        out.append(f)
    return out


def ensure(client, name: str, tier: str, strength: str, action: str) -> dict:
    existing = {g["name"]: g for g in client.list_guardrails(maxResults=100)["guardrails"]}
    if name in existing:
        gid = existing[name]["id"]
    else:
        kw = dict(
            name=name,
            description=f"guardrail-bench {tier} strength={strength} action={action}",
            contentPolicyConfig={"filtersConfig": filters(strength, action), "tierConfig": {"tierName": tier}},
            blockedInputMessaging="blocked",
            blockedOutputsMessaging="blocked",
        )
        if tier == "STANDARD":
            kw["crossRegionConfig"] = {"guardrailProfileIdentifier": "us.guardrail.v1:0"}
        gid = client.create_guardrail(**kw)["guardrailId"]
        print("created", name, gid)
    versions = [g["version"] for g in client.list_guardrails(guardrailIdentifier=gid)["guardrails"] if g["version"] != "DRAFT"]
    if not versions:
        import time
        for _ in range(30):
            if client.get_guardrail(guardrailIdentifier=gid)["status"] == "READY":
                break
            time.sleep(2)
        v = client.create_guardrail_version(guardrailIdentifier=gid, description="pinned for benchmark")["version"]
    else:
        v = sorted(versions, key=int)[0]
    g = client.get_guardrail(guardrailIdentifier=gid, guardrailVersion=v)
    return {"id": gid, "version": v, "tier": tier, "strength": strength, "action": action,
            "status": g["status"], "filters": g["contentPolicy"]["filters"],
            "contentTier": g["contentPolicy"].get("tier"), "crossRegion": g.get("crossRegionDetails")}


def main() -> None:
    c = boto3.client("bedrock", region_name=REGION)
    # merge: keep entries written by bedrock_guardrails_setup_ext.py (standard-detect-io, standard-topics)
    cfg = json.loads(OUT.read_text()) if OUT.exists() else {}
    for tier in ("CLASSIC", "STANDARD"):
        t = tier.lower()
        cfg[f"{t}-detect"] = ensure(c, f"gb-{t}-detect", tier, "HIGH", "NONE")
        cfg[f"{t}-medium"] = ensure(c, f"gb-{t}-medium", tier, "MEDIUM", "BLOCK")
    # Standard LOW / HIGH in BLOCK mode: verify the LOW and HIGH derivations as well.
    for s in ("LOW", "HIGH"):
        cfg[f"standard-{s.lower()}"] = ensure(c, f"gb-standard-{s.lower()}", "STANDARD", s, "BLOCK")
    OUT.parent.mkdir(exist_ok=True)
    txt = json.dumps(cfg, indent=2, default=str, ensure_ascii=False)
    OUT.write_text(re.sub(r"(arn:aws:[a-z-]+:[a-z0-9-]*:)\d{12}:", r"\1<ACCOUNT_ID>:", txt))  # redact account id
    for k, v in cfg.items():
        print(k, v["id"], v["version"], v["status"], v.get("contentTier"))


if __name__ == "__main__":
    main()
