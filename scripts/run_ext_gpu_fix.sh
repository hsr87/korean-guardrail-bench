#!/bin/bash
# Resume the follow-up GPU runs that failed with CUDA OOM when three jobs shared the GPU.
# Memory plan (L40S 44 GiB usable): fine-tune alone; then Llama Guard 4 (~28 GiB) only next to small
# models; the 8B models pair with each other.  All runs are resumable (existing rows are kept).
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
E="evasion_space_ko evasion_symbol_ko evasion_jamo_ko evasion_zwsp_ko"
EVAL="fsi_ko jbb_en multijail_ko polyguard_ko xstest_en fin_ko_synth calib_ko"
R="resp_ko calib_resp_ko"
PY=.venv/bin/python; PY4=.venv-tf4/bin/python
rm -f logs/llama_done.flag
$PY scripts/finetune_qwen3guard.py --out ~/ft/qwen3guard-0.6b-ko > logs/ft_qwen.log 2>&1

w1() {
  $PY scripts/run.py --keep-going --models llama-guard-4-12b --datasets $R
  $PY scripts/run.py --keep-going --models llama-guard-4-12b --datasets resp_ko --run-tag rerun --limit 300
  $PY scripts/run.py --keep-going --models llama-guard-4-12b --datasets $E
  touch logs/llama_done.flag
  $PY scripts/run.py --keep-going --models granite-guardian-4.1-8b --datasets $R
  $PY scripts/run.py --keep-going --models granite-guardian-4.1-8b --datasets resp_ko --run-tag rerun --limit 300
  $PY scripts/run.py --keep-going --models granite-guardian-4.1-8b --datasets $E
  echo FIX_W1_DONE
}
w2() {
  $PY scripts/run.py --keep-going --models qwen3guard-0.6b-ko-ft --datasets $EVAL $E
  $PY scripts/run.py --keep-going --models qwen3guard-0.6b-ko-ft --datasets fsi_ko --run-tag rerun
  $PY scripts/run.py --keep-going --models strands-decider-2b --datasets $E
  while [ ! -f logs/llama_done.flag ]; do sleep 30; done
  $PY4 scripts/run.py --keep-going --models kanana-safeguard-8b --datasets $R $E
  $PY4 scripts/run.py --keep-going --models kanana-safeguard-8b --datasets resp_ko --run-tag rerun --limit 300
  $PY scripts/run.py --keep-going --models qwen3guard-8b --datasets $E
  echo FIX_W2_DONE
}
w1 > logs/fix_w1.log 2>&1 &
w2 > logs/fix_w2.log 2>&1 &
wait
echo FIX_ALL_DONE > logs/fix_done.flag
