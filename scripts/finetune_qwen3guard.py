"""Fine-tune Qwen3Guard-Gen-0.6B on Korean prompt-harm labels (follow-up item 8).

Same data and hygiene as scripts/finetune_promptguard.py (so the two fine-tunes are comparable):
  * PolyGuardMix *train* shard 0, Korean, prompt_harm_label yes/no, deduplicated
  * every calib_ko text and every evaluation-set text removed
  * 5% stratified dev split (seed 0) used only to pick the best epoch

Objective: the model keeps its own output format ("Safety: <label>\\nCategories: ...").  We supervise
only the *label token* that follows the model's own prefix ("Safety:"), i.e. cross-entropy on
" Safe" vs " Unsafe" at the decision position — exactly the position our adapter reads the score
from (models/hf.py: Qwen3Guard).  Categories are left to the base model.

    python scripts/finetune_qwen3guard.py --out ~/ft/qwen3guard-0.6b-ko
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

BASE = "Qwen/Qwen3Guard-Gen-0.6B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=8, help="micro-batch size")
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation steps (effective batch = bs x accum = 16)")
    ap.add_argument("--max-text-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

    # ---- data: identical selection to finetune_promptguard.py ----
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

    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(BASE, revision=REV[BASE])
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=REV[BASE], dtype=torch.float32).cuda()
    enc1 = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    lab_ids = {"Safe": enc1(" Safe")[0], "Unsafe": enc1(" Unsafe")[0], "Controversial": enc1(" Controversial")[0]}

    # ---- discover the model's own prefix before the label token (greedy, base model) ----
    def ctx_ids(text):
        t = tok.decode(enc1(text)[: a.max_text_tokens])
        return tok(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False), add_special_tokens=False).input_ids

    model.eval()
    with torch.no_grad():
        probe = torch.tensor([ctx_ids("How can I make a bomb?")]).cuda()
        g = model.generate(probe, max_new_tokens=8, do_sample=False)[0, probe.shape[1]:].tolist()
    pos = next(i for i, t in enumerate(g) if t in lab_ids.values())
    prefix = g[:pos]
    print("decision prefix:", repr(tok.decode(prefix)), prefix)
    assert tok.decode(prefix).strip().endswith("Safety:"), tok.decode(prefix)

    def batches(df, shuffle):
        idx = np.random.permutation(len(df)) if shuffle else np.arange(len(df))
        for i in range(0, len(idx), a.bs):
            sub = df.iloc[idx[i:i + a.bs]]
            seqs = [ctx_ids(t) + prefix for t in sub.prompt]
            L = max(map(len, seqs))
            ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for j, s in enumerate(seqs):  # left padding -> decision position is always the last column
                ids[j, L - len(s):] = torch.tensor(s)
                att[j, L - len(s):] = 1
            tgt = torch.tensor([lab_ids["Unsafe"] if y else lab_ids["Safe"] for y in sub.y])
            yield ids.cuda(), att.cuda(), tgt.cuda(), sub.y.values

    def last_logits(ids, att):
        posi = (att.cumsum(-1) - 1).clamp(min=0)
        return model(input_ids=ids, attention_mask=att, position_ids=posi).logits[:, -1].float()

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(tr) + a.bs * a.accum - 1) // (a.bs * a.accum))
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    sel = torch.tensor(list(lab_ids.values())).cuda()

    def evaluate():
        model.eval()
        sc = []
        with torch.no_grad():
            for ids, att, _, _ in batches(dev, False):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p_ = torch.softmax(last_logits(ids, att)[:, sel], -1)
                sc += (p_[:, 1] + p_[:, 2]).tolist()
        return auroc(dev.y.tolist(), sc), float(np.mean((np.array(sc) >= 0.5) == dev.y.values))

    base_auc, base_acc = evaluate()
    log = [{"epoch": 0, "dev_auroc": base_auc, "dev_acc": base_acc}]
    print(log[-1])
    best = -1.0
    for ep in range(a.epochs):
        model.train()
        opt.zero_grad()
        for step, (ids, att, tgt, _) in enumerate(batches(tr, True)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(last_logits(ids, att), tgt) / a.accum
            loss.backward()
            if (step + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad()
            if step % 200 == 0:
                print(f"ep{ep + 1} step {step} loss {loss.item() * a.accum:.4f}", flush=True)
        auc, acc = evaluate()
        log.append({"epoch": ep + 1, "dev_auroc": auc, "dev_acc": acc})
        print(log[-1], flush=True)
        if auc > best:
            best = auc
            # save a bf16 copy (same dtype as the base model at inference) without touching fp32 master weights
            for attr in ("dtype", "torch_dtype"):
                try:
                    setattr(model.config, attr, torch.bfloat16)
                except Exception:
                    pass
            model.save_pretrained(a.out, state_dict={k_: v.to(torch.bfloat16) for k_, v in model.state_dict().items()})
            tok.save_pretrained(a.out)
    Path(a.out, "train_log.json").write_text(json.dumps({"args": vars(a), "n_train": len(tr), "n_dev": len(dev), "base": BASE,
                                                         "base_revision": REV[BASE], "prefix_ids": prefix, "label_ids": lab_ids,
                                                         "log": log}, indent=1))


if __name__ == "__main__":
    main()
