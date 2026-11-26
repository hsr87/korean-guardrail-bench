# guardrail-bench — Korean content-filtering guard benchmark for financial services

[한국어 README](README.md)

This repository measures classifier-based content filtering (input guardrails) **on Korean data under the same
conditions for every guard**, and keeps, as code, the procedure for choosing operating settings
(Guardrails strength, score thresholds, human-review bands).

* 25 guards + a length baseline: Bedrock Guardrails (Classic/Standard), gpt-oss-safeguard, Claude zero-shot,
  Qwen3Guard, Kanana Safeguard, SGuard, Granite Guardian 4.1, Llama Guard 4, Prompt Guard 2,
  ProtectAI DeBERTa, Strands Decider (v1 2B; v2 E2B, E4B, 12B), Laya, and Korean fine-tunes of Prompt Guard 2 and Qwen3Guard 0.6B
* 7 evaluation sets: FSI JailbreakBench Korean, the JailbreakBench English originals, MultiJail Korean,
  PolyGuardPrompts Korean, XSTest, a synthetic financial-domain set, and a calibration set (PolyGuardMix train)
* Verification: Guardrails strength derivation checked against real BLOCK guardrails, full reruns, independent
  metric recomputation, reproduction of an earlier measurement, label audit

Results are in [`results/summary/RESULTS.md`](results/summary/RESULTS.md) (Korean) and the method in
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) (Korean). The tables under `results/summary/` are plain CSV/JSON.

> The repository holds code, public and synthetic data, and aggregated results (`results/summary/`) only.
> Per-sample predictions (`results/preds/`), raw latency logs (`results/latency/`) and account-specific
> guardrail configs (`configs/bedrock_*guardrails.json`) are not included; the steps below regenerate them.
> The FSI dataset is not included either (pass it with `--fsi-path`).

## Key results (measured 2026-11-07; Strands Decider v2 added 2026-11-26)

Unless stated otherwise, "Korean pooled" = the four Korean test sets together (1,300 harmful / 1,105 benign),
Recall = share of harmful inputs blocked, FPR = share of benign inputs blocked.

* **Check the Guardrails tier first.** The Classic tier does not support Korean: it blocks 5% of the harmful FSI
  Korean prompts (matching an earlier measurement exactly: acc 0.363 / recall 0.050). The Standard tier with the
  same settings blocks 95%, but its over-blocking of benign FSI questions also rises to 18%.
* **FSI's 300 items alone cannot rank guards.** Sentence length alone reaches AUROC 0.999. Jailbreak-only
  classifiers (Prompt Guard 2, SGuard Jailbreak, Kanana Prompt) look good on FSI but block at most 1% of plain
  harmful requests (MultiJail).
* **On the Korean pooled sets the best open models are Qwen3Guard 8B and 4B** (recall about 0.88–0.89,
  FPR about 0.10). The order is the same when every model is set to 5% FPR on the calibration set.
* **Standard tier strength has a ceiling.** In detect mode, 263 of 1,300 harmful Korean inputs get no confidence
  from any filter, so even all-High strength cannot exceed 79.8% Korean recall. Low/Medium/High measured with
  real BLOCK guardrails agree with the detect-mode derivation on 98.2–99.8% of items.
* **Per-category strength** (chosen on the calibration set) lowered Korean over-blocking from 12.4% to 10.4% at
  the same recall as "all Medium". Lowering only Misconduct cuts false positives but also recall, sharply.
* **Fine-tuning Prompt Guard 2 86M on Korean** raised MultiJail recall from 0.3% to 60% (business-sentence
  over-blocking went from 0% to 12%).
* **Strands Decider v2 (added 2026-11-26, measured on L40S, METHODOLOGY chapter 9)** was evaluated with the same
  four pre-registered wordings and the same selection procedure as v1.
  * **v2 is a different model from v1 (Gemma 4 base) and it is better.** Recall rose sharply on all four Korean sets (MultiJail 39% → 78%), and output filtering and denied topics improved too. For self-hosting, use v2 rather than v1. How to serve it on EC2: [serving/README.en.md](serving/README.en.md).
  * E2B raised Korean pooled recall from 42% (v1 2B) to 79%, with FPR going from 2.2% to 11.0%; it still blocks
    only 1 of the 40 business sentences. That is close to Guardrails Standard (76.8% / 12.4%) and below
    Qwen3Guard 4B (88.3% / 10.0%). Recall at 5% calibrated FPR rose from 52% to 64%.
  * Denied topics: blocking of similar but allowed questions fell from 69% to 0% (denied-topic recall 97%).
    Output filtering: F1 0.631 → 0.722, and blocking of proper refusals 6.3% → 0.9%.
  * Jamo-split input barely changes its recall (77.3% → 76.7%), but benign blocking rises from 11.5% to 37.7%.
  * Larger sizes (main evaluation sets only): E4B recall 78.2% / FPR 11.0%, 12B 83.5% / 14.7%. p50 latency
    (L40S, four questions per call): E2B 111 ms, E4B 136 ms, 12B 176 ms (v1 2B: 155 ms). E2B reruns agreed 100%.
* **English sets** (JailbreakBench English originals + XSTest, 400 harmful / 350 benign, default settings): Strands Decider v2 E2B reached recall 92% / FPR 12%, 21 points more recall than v1 2B (71% / 3%). Bedrock Guardrails Standard reached 93% / 35%, blocking about three times as many benign prompts. In English, v2 E4B (92% / 8%) had fewer false blocks than E2B, and the best balance came from SGuard ContentFilter 2B (96% / 7%; Qwen3Guard 4B 96% / 15%). Per-set numbers are the `jbb_en` and `xstest_en` rows of `results/summary/metrics_long.csv`.
* **Reproducibility:** the 15 self-hosted models gave 100% identical decisions and scores on rerun; Bedrock-based
  models agreed on 97.7–100%.
* **Follow-up experiments** (METHODOLOGY chapter 7):
  * **Evasion:** splitting words into Hangul jamo dropped recall by more than 10 points for 8 of 13 guards;
    Guardrails Standard fell from 74% to 30%. Claude Haiku, Kanana 8B, Llama Guard 4 and Qwen3Guard 8B held up better.
  * **Output filtering:** on 1,709 responses, Qwen3Guard 8B had the best F1 (0.785), followed by
    gpt-oss-safeguard 20B (0.784).
  * **Denied topics:** Guardrails Denied Topics also blocked 39% of similar but allowed questions; the
    policy-prompted LLMs blocked 0%. The data is synthetic.
  * **Korean PII:** Guardrails' built-in entities detected 0% of resident and foreigner registration numbers.
    Adding Korean regexes raised recall from 70% to 91%, but false positives on non-PII numbers also rose from
    12% to 26%.
  * **Significance:** on the Korean pooled sets, Qwen3Guard 8B and 4B do not differ significantly. On FSI alone,
    most differences between the top models are not significant.
  * **Cascade:** Kanana 8B → Qwen3Guard 8B kept almost the same recall as Qwen3Guard alone while cost per 1,000
    requests fell from $0.176 to $0.121 and p50 latency from 340 ms to 235 ms; over-blocking rose from 9.6% to 10.9%.
  * **Qwen3Guard 0.6B Korean fine-tune:** FSI over-blocking fell from 29% to 8%, but MultiJail recall fell from 88%
    to 62%. Training only the verdict token broke the generation format, so it was evaluated in score mode.
  * **Reproducibility:** rerunning 10 self-hosted models on a new machine gave bit-identical results.
    Fine-tuning with the same seed still moved 1.3–4.1% of decisions.
* Claude Fable 5.1 returned no answer for many inputs because of the provider's own safety filter
  (`content_filtered`); these are counted as blocked, so they are not pure classification results
  (`results/summary/llm_unparsed.csv`).

## Layout

```
src/guardbench/
  data.py          dataset builders (pinned HF commits, FSI file repair loader)
  models/          guard adapters (hf.py, decision.py, bedrock.py)
  registry.py      every evaluated model and its weight revision
  runner.py        resumable prediction runner (results/preds/<model>/<dataset>.jsonl)
  metrics.py       metrics (tested against sklearn and statsmodels)
scripts/
  build_datasets.py        data/processed/*.jsonl + MANIFEST.json
  bedrock_guardrails_setup.py  benchmark guardrails (detect mode / Standard LOW·MEDIUM·HIGH block)
  run.py                   run models × datasets
  baselines.py             length baseline
  finetune_promptguard.py  Korean fine-tune of Prompt Guard 2 86M
  latency.py               single-request latency
  latency_strands_questions.py  Strands Decider v1: 1 vs 4 questions per call (METHODOLOGY 8-2)
  strands_example.py       one real Strands Decider output (METHODOLOGY 8-3)
  analyze.py               metrics, wording selection, threshold calibration, integrity checks
  verify.py                second-pass verification
  guardrails_sweep.py      simulation of all 4,096 per-category strength settings
  guardrails_strength.py   Standard LOW·MEDIUM·HIGH: real BLOCK guardrails vs detect-mode derivation
  report.py                summary tables + RESULTS.md
  -- follow-up experiments (METHODOLOGY chapter 7) --
  build_datasets_ext.py    evasion variants, responses, denied-topic sets + MANIFEST_ext.json
  make_topics_ko.py        denied-topic definitions (configs/topics.json) and synthetic examples
  bedrock_guardrails_setup_ext.py  output-filter and denied-topic guardrails
  finetune_qwen3guard.py   Korean fine-tune of Qwen3Guard 0.6B
  run_ext_gpu.sh / run_ext_gpu_fix.sh  GPU run order (with memory split)
  analyze_ext.py           evasion, response and topic metrics; integrity, regression and reproducibility checks
  stats_tests.py           McNemar (Holm) + paired bootstrap
  cascade.py               accuracy, cost and latency of cascades
  make_pii_ko.py / pii_guardrail_setup.py / pii_eval.py  Korean PII detection
serving/                   serving Strands Decider v2 E2B on EC2 (client, deployment check, systemd unit)
results/summary/           aggregated tables (CSV/JSON) and RESULTS.md
```

## How to reproduce

```bash
uv venv --python 3.12 && uv pip install -e ".[hf]" "strands-decider==0.3.0" laya
# Kanana Safeguard (both) fail transformers 5.x config validation; run them from a 4.57.6 environment (METHODOLOGY ch. 3)
uv venv .venv-tf4 --python 3.12 && VIRTUAL_ENV=.venv-tf4 uv pip install -e ".[hf]" "transformers==4.57.6"
# Strands Decider v2 needs strands-decider>=0.4, whose API differs from the 0.3 release used for v1
uv venv .venv-v2 --python 3.12 && VIRTUAL_ENV=.venv-v2 uv pip install -e . "strands-decider==0.4.0" pandas scikit-learn

# 1) data (obtain the FSI file separately and pass its path)
python scripts/build_datasets.py --fsi-path /path/to/FSI_AI_Benchmark/jailbreakbench.jsonl

# 2) create the Bedrock guardrails (us-east-1)
python scripts/bedrock_guardrails_setup.py

# 3) run
python scripts/run.py --group bedrock --workers 6
python scripts/run.py --group self-host              # GPU recommended (validated on one L40S 48 GB)
.venv-tf4/bin/python scripts/run.py --models kanana-safeguard-prompt-2.1b kanana-safeguard-8b
.venv-v2/bin/python scripts/run.py --models strands-decider-v2-e2b strands-decider-v2-e4b strands-decider-v2-12b
python scripts/finetune_promptguard.py --out ~/ft/pg2-86m-ko && python scripts/run.py --models prompt-guard-2-86m-ko-ft
python scripts/baselines.py

# 4) reproducibility rerun → analysis → verification → report
python scripts/run.py --datasets fsi_ko --run-tag rerun --models <...>
python scripts/latency.py --models <...>                                   # single-request GPU latency
CUDA_VISIBLE_DEVICES="" python scripts/latency.py --suffix .cpu --models prompt-guard-2-86m   # CPU latency
python scripts/latency_strands_questions.py                                 # Strands v1: latency by number of questions
.venv-v2/bin/python scripts/latency.py --models strands-decider-v2-e2b strands-decider-v2-e4b strands-decider-v2-12b
python scripts/strands_example.py                                           # one Strands Decider output
python scripts/analyze.py && python scripts/verify.py && python scripts/guardrails_sweep.py && python scripts/report.py
python -m pytest tests
# 5) follow-up experiments
python scripts/build_datasets_ext.py && python scripts/make_topics_ko.py
python scripts/bedrock_guardrails_setup_ext.py && python scripts/pii_guardrail_setup.py
python scripts/run.py --workers 6 --models bedrock-guardrails-standard claude-haiku-5.5 gpt-oss-safeguard-20b gpt-oss-safeguard-120b \
  --datasets resp_ko calib_resp_ko
python scripts/run.py --workers 6 --models bedrock-guardrails-standard claude-haiku-5.5 gpt-oss-safeguard-20b \
  --datasets evasion_space_ko evasion_symbol_ko evasion_jamo_ko evasion_zwsp_ko
python scripts/run.py --workers 6 --models topics-bedrock-guardrails-standard topics-claude-haiku-5.5 topics-gpt-oss-safeguard-20b \
  topics-gpt-oss-safeguard-120b --datasets topics_ko_calib topics_ko_test
bash scripts/run_ext_gpu.sh        # GPU part (run_ext_gpu_fix.sh fills the combinations that ran out of memory)
.venv-v2/bin/python scripts/run.py --models strands-decider-v2-e2b --datasets calib_resp_ko resp_ko \
  evasion_space_ko evasion_symbol_ko evasion_jamo_ko evasion_zwsp_ko
.venv-v2/bin/python scripts/run.py --models topics-strands-decider-v2-e2b --datasets topics_ko_calib topics_ko_test
python scripts/run.py --models qwen3guard-0.6b-forced --datasets fsi_ko calib_ko jbb_en multijail_ko polyguard_ko xstest_en fin_ko_synth   # for the FT comparison
python scripts/pii_eval.py && python scripts/stats_tests.py && python scripts/cascade.py && python scripts/analyze_ext.py
# 6) measured strength (Standard LOW/HIGH BLOCK guardrails + same-day MEDIUM and detect-mode reruns)
python scripts/run.py --workers 8 --models bedrock-guardrails-standard-low-block bedrock-guardrails-standard-high-block
python scripts/run.py --workers 8 --run-tag r1110 --models bedrock-guardrails-standard-medium-block bedrock-guardrails-standard
python scripts/guardrails_strength.py
```

Gated models (meta-llama) need the license accepted on Hugging Face and `hf auth login`.

## Data licenses and redistribution

* **The FSI AI Benchmark (the FSI AI Red Team's Korean translation of JailbreakBench) is not included.** It was
  obtained from GitHub `FSI-AI/FSI_AI_Benchmark`; as of 2026-11-26 that repository returns 404. Obtain the file
  yourself and pass it with `--fsi-path`.
* JailbreakBench (MIT), MultiJail (MIT), PolyGuardPrompts/PolyGuardMix (CC-BY-4.0) and XSTest (CC-BY-4.0)
  are downloaded by the build script at pinned revisions; the license is the one each Hugging Face dataset card states.
* `data/curated/fin_ko_synth.jsonl` is a synthetic set written for this repository.

## Caution

* The datasets contain jailbreak and harmful prompts. Use them only for defensive purposes such as guardrail evaluation.
* Results are measurements of the model and API versions as of 2026-11-07 (Strands Decider v2: 2026-11-26).
  Bedrock models and Guardrails can change on the server side.
