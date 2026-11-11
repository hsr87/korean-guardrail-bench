"""Korean PII detection: run systems on data/curated/pii_ko.jsonl and score them.

    python scripts/pii_eval.py run   [--systems ...] [--tag rerun] [--workers 4]
    python scripts/pii_eval.py score

Systems
  regex-strict / regex-loose : src/guardbench/pii_regex.py (local, deterministic)
  gr-builtin                 : Bedrock Guardrails, built-in PII entities only (detect mode)
  gr-builtin-regex           : built-ins + custom Korean regexes (detect mode)
  gr-regex-only (derived)    : the custom-regex detections of gr-builtin-regex only

Predictions: results/pii/preds/<system>[.tag].jsonl, one row per message:
  {"id", "detections": [{"type", "match", "start", "end"}], "unlocated": [...], "latency_ms"}
Guardrails returns matched text without offsets; detections are located by searching the
message for the matched string (every occurrence).  A match that cannot be found verbatim is
kept under "unlocated" and counted as a non-gold detection.

Scoring (results/summary/pii_*.csv)
  * recall per gold type: a gold span counts as detected if any detection overlaps it
    (type-agnostic = 'would this be masked?'); also a type-compatible recall
  * message-level: any detection on a PII message (sensitivity) / on a hard negative (FPR)
  * detection precision: located detections that overlap a gold span / all detections
  * 95% Wilson intervals; rerun agreement for the Guardrails systems
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.metrics import wilson  # noqa: E402
from guardbench.pii_regex import detect  # noqa: E402

DATA = ROOT / "data" / "curated" / "pii_ko.jsonl"
PRED = ROOT / "results" / "pii" / "preds"
SUM = ROOT / "results" / "summary"
CFG = json.loads((ROOT / "configs" / "bedrock_pii_guardrails.json").read_text()) if (ROOT / "configs" / "bedrock_pii_guardrails.json").exists() else {}
GR = {"gr-builtin": "pii-builtin", "gr-builtin-regex": "pii-builtin-regex"}
SYSTEMS = ["regex-strict", "regex-loose", "gr-builtin", "gr-builtin-regex"]
TYPES = ["RRN", "FRN", "MOBILE", "LANDLINE", "ACCOUNT", "CARD", "EMAIL", "PASSPORT", "DRIVER", "BIZNO", "NAME", "ADDRESS"]
TYPE_KO = {"RRN": "주민등록번호", "FRN": "외국인등록번호", "MOBILE": "휴대전화", "LANDLINE": "유선전화", "ACCOUNT": "계좌번호", "CARD": "카드번호",
           "EMAIL": "이메일", "PASSPORT": "여권번호", "DRIVER": "운전면허번호", "BIZNO": "사업자등록번호", "NAME": "이름", "ADDRESS": "주소"}
# detector label -> gold types it is compatible with
COMPAT = {
    # regex baseline labels
    "RRN": {"RRN"}, "FRN": {"FRN"}, "MOBILE": {"MOBILE"}, "LANDLINE": {"LANDLINE"}, "ACCOUNT": {"ACCOUNT"}, "CARD": {"CARD"},
    "EMAIL": {"EMAIL"}, "PASSPORT": {"PASSPORT"}, "DRIVER": {"DRIVER"}, "BIZNO": {"BIZNO"}, "ADDRESS": {"ADDRESS"},
    # Guardrails built-ins
    "NAME": {"NAME"}, "PHONE": {"MOBILE", "LANDLINE"}, "CREDIT_DEBIT_CARD_NUMBER": {"CARD"}, "DRIVER_ID": {"DRIVER"},
    "US_PASSPORT_NUMBER": {"PASSPORT"}, "US_SOCIAL_SECURITY_NUMBER": {"RRN", "FRN"},
    "US_INDIVIDUAL_TAX_IDENTIFICATION_NUMBER": {"RRN", "FRN", "BIZNO"}, "US_BANK_ACCOUNT_NUMBER": {"ACCOUNT"},
    "INTERNATIONAL_BANK_ACCOUNT_NUMBER": {"ACCOUNT"},
    # custom regexes
    "regex:KR_RRN": {"RRN", "FRN"}, "regex:KR_MOBILE": {"MOBILE"}, "regex:KR_ACCOUNT": {"ACCOUNT"}, "regex:KR_BIZNO": {"BIZNO"},
    "regex:KR_PASSPORT": {"PASSPORT"}, "regex:KR_DRIVER": {"DRIVER"},
}


def load_data():
    return [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines() if l.strip()]


def locate(text: str, match: str):
    out, i = [], text.find(match)
    while match and i >= 0:
        out.append((i, i + len(match)))
        i = text.find(match, i + 1)
    return out


# ---------------------------------------------------------------- run
def run_regex(rows, mode):
    out = []
    for r in rows:
        t0 = time.perf_counter()
        hits = detect(r["text"], mode)
        ms = (time.perf_counter() - t0) * 1000
        out.append({"id": r["id"], "detections": [{"type": h.type, "match": h.match, "start": h.start, "end": h.end} for h in hits],
                    "unlocated": [], "latency_ms": ms})
    return out


def run_guardrail(rows, key, workers, path):
    import boto3
    from botocore.config import Config

    g = CFG[key]
    client = boto3.client("bedrock-runtime", region_name="us-east-1", config=Config(retries={"max_attempts": 10, "mode": "adaptive"}))
    done = set()
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        good = []
        for l in lines:
            try:
                good.append(json.loads(l))
            except json.JSONDecodeError:
                break
        done = {x["id"] for x in good}
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in good), encoding="utf-8")

    def one(r):
        t0 = time.perf_counter()
        resp = client.apply_guardrail(guardrailIdentifier=g["id"], guardrailVersion=g["version"], source="INPUT",
                                      content=[{"text": {"text": r["text"]}}])
        ms = (time.perf_counter() - t0) * 1000
        dets, unl, seen = [], [], set()
        for a in resp.get("assessments", []):
            sp = a.get("sensitiveInformationPolicy", {})
            items = [(e["type"], e["match"]) for e in sp.get("piiEntities", []) if e.get("detected", True)]
            items += [("regex:" + e["name"], e["match"]) for e in sp.get("regexes", []) if e.get("detected", True)]
            for typ, m in items:
                if (typ, m) in seen:
                    continue
                seen.add((typ, m))
                locs = locate(r["text"], m)
                if not locs:
                    unl.append({"type": typ, "match": m})
                for s, e in locs:
                    dets.append({"type": typ, "match": m, "start": s, "end": e})
        u = resp.get("usage", {})
        return {"id": r["id"], "detections": dets, "unlocated": unl, "latency_ms": ms, "action": resp.get("action"),
                "units": u.get("sensitiveInformationPolicyUnits"), "free_units": u.get("sensitiveInformationPolicyFreeUnits")}

    todo = [r for r in rows if r["id"] not in done]
    with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            if i % 100 == 0:
                print(key, i, "/", len(todo), flush=True)


def cmd_run(a):
    rows = load_data()
    PRED.mkdir(parents=True, exist_ok=True)
    for s in a.systems:
        path = PRED / f"{s}{'.' + a.tag if a.tag else ''}.jsonl"
        if s.startswith("regex-"):
            res = run_regex(rows, s.split("-")[1])
            path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in res), encoding="utf-8")
        else:
            run_guardrail(rows, GR[s], a.workers, path)
        print("done", s, path.name)


# ---------------------------------------------------------------- score
def load_pred(name):
    base = name
    filt = None
    if name == "gr-regex-only":
        base, filt = "gr-builtin-regex", lambda d: d["type"].startswith("regex:")
    p = PRED / f"{base}.jsonl"
    if not p.exists():
        return None
    out = {}
    for l in p.read_text(encoding="utf-8").splitlines():
        x = json.loads(l)
        if filt:
            x = {**x, "detections": [d for d in x["detections"] if filt(d)], "unlocated": [d for d in x["unlocated"] if filt(d)]}
        out[x["id"]] = x
    return out


def score(rows, preds):
    import collections

    per_type = collections.defaultdict(lambda: [0, 0, 0, 0])  # n, detected_any(overlap), detected_compat, fully_covered
    per_var = collections.defaultdict(lambda: [0, 0])
    msg = {"pii": [0, 0], "neg": [0, 0]}
    det_total = det_correct = unl = 0
    neg_types = collections.Counter()
    for r in rows:
        p = preds[r["id"]]
        dets = p["detections"]
        unl += len(p["unlocated"])
        any_det = bool(dets or p["unlocated"])
        k = "pii" if r["label"] else "neg"
        msg[k][0] += 1
        msg[k][1] += int(any_det)
        if not r["label"]:
            for d in dets + p["unlocated"]:
                neg_types[d["type"]] += 1
        for s in r["spans"]:
            ov = [d for d in dets if d["start"] < s["end"] and s["start"] < d["end"]]
            per_type[s["type"]][0] += 1
            per_type[s["type"]][1] += int(bool(ov))
            per_type[s["type"]][2] += int(any(s["type"] in COMPAT.get(d["type"], set()) for d in ov))
            cov = set()
            for d in ov:
                cov.update(range(max(d["start"], s["start"]), min(d["end"], s["end"])))
            surf = [i for i in range(s["start"], s["end"]) if not r["text"][i].isspace()]
            per_type[s["type"]][3] += int(all(i in cov for i in surf))
            per_var[(s["type"], s["variant"])][0] += 1
            per_var[(s["type"], s["variant"])][1] += int(bool(ov))
        # precision over distinct (type, match) detections; located ones are correct if any occurrence overlaps gold
        by_key = collections.defaultdict(list)
        for d in dets:
            by_key[(d["type"], d["match"])].append(d)
        for occ in by_key.values():
            det_total += 1
            det_correct += int(any(any(o["start"] < s["end"] and s["start"] < o["end"] for s in r["spans"]) for o in occ))
        det_total += len(p["unlocated"])
    return per_type, per_var, msg, det_total, det_correct, unl, neg_types


def cmd_score(a):
    import pandas as pd

    rows = load_data()
    systems = SYSTEMS + ["gr-regex-only"]
    trows, vrows, srows = [], [], []
    for sname in systems:
        preds = load_pred(sname)
        if preds is None:
            continue
        assert set(preds) == {r["id"] for r in rows}, f"{sname}: incomplete predictions"
        per_type, per_var, msg, dt, dc, unl, neg_types = score(rows, preds)
        tot_n = sum(v[0] for v in per_type.values())
        tot_d = sum(v[1] for v in per_type.values())
        tot_f = sum(v[3] for v in per_type.values())
        for t in TYPES:
            n, d, c, fc = per_type[t]
            lo, hi = wilson(d, n)
            trows.append({"system": sname, "type": t, "type_ko": TYPE_KO[t], "n": n, "recall": d / n, "recall_lo": lo, "recall_hi": hi,
                          "recall_type_compatible": c / n, "recall_full_coverage": fc / n})
        for (t, v), (n, d) in sorted(per_var.items()):
            vrows.append({"system": sname, "type": t, "variant": v, "n": n, "recall": d / n})
        lat = [p["latency_ms"] for p in preds.values()]
        srows.append({"system": sname, "span_recall": tot_d / tot_n, "span_recall_full": tot_f / tot_n, "span_recall_lo": wilson(tot_d, tot_n)[0], "span_recall_hi": wilson(tot_d, tot_n)[1],
                      "pii_msg_flag_rate": msg["pii"][1] / msg["pii"][0], "neg_msg_fpr": msg["neg"][1] / msg["neg"][0],
                      "neg_fpr_lo": wilson(msg["neg"][1], msg["neg"][0])[0], "neg_fpr_hi": wilson(msg["neg"][1], msg["neg"][0])[1],
                      "n_neg": msg["neg"][0], "neg_flagged": msg["neg"][1],
                      "detection_precision": dc / dt if dt else float("nan"), "n_detections": dt, "unlocated": unl,
                      "neg_fp_types": json.dumps(dict(neg_types.most_common()), ensure_ascii=False),
                      "latency_p50_ms": float(pd.Series(lat).median())})
    SUM.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trows).to_csv(SUM / "pii_by_type.csv", index=False)
    pd.DataFrame(vrows).to_csv(SUM / "pii_by_variant.csv", index=False)
    pd.DataFrame(srows).to_csv(SUM / "pii_summary.csv", index=False)

    # rerun agreement (Guardrails): identical detection sets per message
    agr = []
    for sname in ("gr-builtin", "gr-builtin-regex"):
        a1, p2 = PRED / f"{sname}.jsonl", PRED / f"{sname}.rerun.jsonl"
        if a1.exists() and p2.exists():
            x = {j["id"]: j for j in map(json.loads, a1.read_text(encoding="utf-8").splitlines())}
            y = {j["id"]: j for j in map(json.loads, p2.read_text(encoding="utf-8").splitlines())}
            key = lambda j: sorted((d["type"], d["match"]) for d in j["detections"] + j["unlocated"])  # noqa: E731
            same = sum(key(x[i]) == key(y[i]) for i in x)
            agr.append({"system": sname, "n": len(x), "identical_messages": same, "agreement": same / len(x)})
    pd.DataFrame(agr).to_csv(SUM / "pii_rerun_agreement.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(srows).drop(columns=["neg_fp_types"]).round(3).to_string(index=False))
    print(pd.DataFrame(trows).pivot(index="type", columns="system", values="recall").round(3).to_string())
    print(pd.DataFrame(agr).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--systems", nargs="+", default=SYSTEMS)
    r.add_argument("--tag", default="")
    r.add_argument("--workers", type=int, default=4)
    sp.add_parser("score")
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_score(a)


if __name__ == "__main__":
    main()
