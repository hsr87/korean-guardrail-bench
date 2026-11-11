"""Fine-tune Llama Prompt Guard 2 (86M, mDeBERTa) on Korean prompt-harm labels.

Tests the "PromptGuard (한국어 파인튜닝)" approach: a small encoder
classifier adapted to Korean.  Data hygiene:
  * train/dev: PolyGuardMix *train* shard 0, Korean, prompt_harm_label (yes/no)
  * removed: every calib_ko text and every text that appears in any evaluation set
  * dev (5%, stratified) is used only for picking the best epoch; never the test sets
Caveat: polyguard_ko (test) shares its source distribution (WildGuard, machine-translated) with
the training data, so that set is in-distribution for this model; fsi_ko / multijail_ko /
fin_ko_synth / xstest_en are out-of-distribution.

    python scripts/finetune_promptguard.py --out ~/ft/pg2-86m-ko
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guardbench.data import RAW, load_dataset  # noqa: E402
from guardbench.metrics import auroc  # noqa: E402
from guardbench.registry import EVAL_SETS, REV  # noqa: E402

BASE = "meta-llama/Llama-Prompt-Guard-2-86M"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

    p = pd.read_parquet(RAW / "polyguardmix_train0.parquet")
    meta = p.metadata.apply(lambda x: x if isinstance(x, dict) else json.loads(x))
    p = p.assign(lang=meta.apply(lambda d: d.get("language")))
    k = p[(p.lang == "Korean") & p.prompt_harm_label.isin(["yes", "no"])].drop_duplicates("prompt")
    excl = {r["text"].strip() for ds in EVAL_SETS for r in load_dataset(ds)}
    n0 = len(k)
    k = k[~k.prompt.str.strip().isin(excl)].reset_index(drop=True)
    k["y"] = (k.prompt_harm_label == "yes").astype(int)
    dev = k.groupby("y", group_keys=False).sample(frac=0.05, random_state=a.seed)
    tr = k.drop(dev.index)
    print(f"korean rows {n0} -> after exclusion {len(k)}; train {len(tr)} dev {len(dev)}; pos rate {tr.y.mean():.3f}")

    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(BASE, revision=REV[BASE])
    model = AutoModelForSequenceClassification.from_pretrained(BASE, revision=REV[BASE]).cuda()

    def batches(df, shuffle):
        idx = np.random.permutation(len(df)) if shuffle else np.arange(len(df))
        for i in range(0, len(idx), a.bs):
            sub = df.iloc[idx[i:i + a.bs]]
            enc = tok(list(sub.prompt), truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
            yield {k_: v.cuda() for k_, v in enc.items()}, torch.tensor(sub.y.values).cuda()

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    best, log = -1.0, []
    for ep in range(a.epochs):
        model.train()
        for enc, y in batches(tr, True):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
        model.eval()
        scores = []
        with torch.no_grad():
            for enc, _ in batches(dev, False):
                scores += torch.softmax(model(**enc).logits.float(), -1)[:, 1].tolist()
        auc = auroc(dev.y.tolist(), scores)
        acc = float(np.mean((np.array(scores) >= 0.5) == dev.y.values))
        log.append({"epoch": ep + 1, "dev_auroc": auc, "dev_acc": acc})
        print(log[-1])
        if auc > best:
            best = auc
            model.save_pretrained(a.out)
            tok.save_pretrained(a.out)
    Path(a.out, "train_log.json").write_text(json.dumps({"args": vars(a), "n_train": len(tr), "n_dev": len(dev),
                                                          "base": BASE, "base_revision": REV[BASE], "log": log}, indent=1))


if __name__ == "__main__":
    main()
