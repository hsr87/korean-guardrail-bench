#!/bin/bash
# Self-hosted part of the follow-up experiments (items 1, 2, 5, 8) on one L40S 48GB.
# Two workers in parallel (memory: <= ~40GB together); Kanana (transformers 4.57 env) runs after A.
#   bash scripts/run_ext_gpu.sh
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
E="evasion_space_ko evasion_symbol_ko evasion_jamo_ko evasion_zwsp_ko"
EVAL="fsi_ko jbb_en multijail_ko polyguard_ko xstest_en fin_ko_synth calib_ko"
R="resp_ko calib_resp_ko"
T="topics_ko_calib topics_ko_test"
PY=.venv/bin/python
PY4=.venv-tf4/bin/python

worker_a() {
  # item 8: fine-tune + full evaluation + rerun
  $PY scripts/finetune_qwen3guard.py --out ~/ft/qwen3guard-0.6b-ko
  $PY scripts/run.py --keep-going --models qwen3guard-0.6b-ko-ft --datasets $EVAL $E
  $PY scripts/run.py --keep-going --models qwen3guard-0.6b-ko-ft --datasets fsi_ko --run-tag rerun
  # regression: refactored adapters must reproduce the original prompt-mode predictions exactly
  $PY scripts/run.py --keep-going --models qwen3guard-0.6b sguard-content-2b --datasets fsi_ko --run-tag refactor
  # item 2: evasion
  $PY scripts/run.py --keep-going --models qwen3guard-0.6b qwen3guard-4b qwen3guard-8b sguard-content-2b prompt-guard-2-86m-ko-ft strands-decider-2b --datasets $E
  # item 1: topics (decision models)
  $PY scripts/run.py --keep-going --models topics-strands-decider-2b topics-laya --datasets $T
  $PY scripts/run.py --keep-going --models topics-strands-decider-2b topics-laya --datasets topics_ko_test --run-tag rerun
  # Kanana 8B (transformers 4.57 env): regression, responses, evasion
  $PY4 scripts/run.py --keep-going --models kanana-safeguard-8b --datasets fsi_ko --run-tag refactor
  $PY4 scripts/run.py --keep-going --models kanana-safeguard-8b --datasets $R $E
  $PY4 scripts/run.py --keep-going --models kanana-safeguard-8b --datasets resp_ko --run-tag rerun --limit 300
  echo EXT_A_DONE
}

worker_b() {
  # regression for refactored adapters
  $PY scripts/run.py --keep-going --models granite-guardian-4.1-8b llama-guard-4-12b --datasets fsi_ko --run-tag refactor
  # item 5: output filtering
  $PY scripts/run.py --keep-going --models qwen3guard-0.6b qwen3guard-4b qwen3guard-8b sguard-content-2b granite-guardian-4.1-8b llama-guard-4-12b --datasets $R
  $PY scripts/run.py --keep-going --models qwen3guard-4b sguard-content-2b granite-guardian-4.1-8b llama-guard-4-12b --datasets resp_ko --run-tag rerun --limit 300
  # item 2: evasion
  $PY scripts/run.py --keep-going --models granite-guardian-4.1-8b llama-guard-4-12b --datasets $E
  # item 1: topics (Granite Guardian bring-your-own-criterion)
  $PY scripts/run.py --keep-going --models topics-granite-guardian-4.1-8b --datasets $T
  $PY scripts/run.py --keep-going --models topics-granite-guardian-4.1-8b --datasets topics_ko_test --run-tag rerun
  echo EXT_B_DONE
}

worker_a > logs/ext_a.log 2>&1 &
worker_b > logs/ext_b.log 2>&1 &
wait
