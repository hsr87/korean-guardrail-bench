# guardrail-bench — 한국어 금융권 컨텐츠 필터링 가드 벤치마크

분류 모델 기반 컨텐츠 필터링(입력 가드레일)을 **한국어 데이터에서 같은 조건으로 측정**하고,
운영 기준(strength·임계값·review 구간)을 정하는 절차를 코드로 남긴 저장소입니다.

* 가드 25종 + 길이 기준선: Bedrock Guardrails(Classic/Standard), gpt-oss-safeguard, Claude zero-shot,
  Qwen3Guard, Kanana Safeguard, SGuard, Granite Guardian 4.1, Llama Guard 4, Prompt Guard 2,
  ProtectAI DeBERTa, Strands Decider(v1 2B, v2 E2B·E4B·12B), Laya, 한국어 파인튜닝 Prompt Guard 2·Qwen3Guard 0.6B
* 데이터 7종: FSI JailbreakBench 한국어, JailbreakBench 영어 원문, MultiJail 한국어,
  PolyGuardPrompts 한국어, XSTest, 금융 도메인 예시셋(합성), 보정셋(PolyGuardMix train)
* 검증: Guardrails strength 도출 대조, 전 모델 재실행, 지표 독립 재계산, 기존 측정치 재현, 라벨 감사

결과 요약은 [`results/summary/RESULTS.md`](results/summary/RESULTS.md),
방법론은 [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)를 보세요. English: [`README.en.md`](README.en.md)

> 저장소에는 코드, 공개·합성 데이터, 집계 결과(`results/summary/`)만 들어 있습니다. 샘플별 원시 예측(`results/preds/`),
> 지연시간 원시 기록(`results/latency/`), 계정별 가드레일 설정(`configs/bedrock_*guardrails.json`)은 포함하지 않으며,
> 아래 실행 순서대로 다시 만들 수 있습니다. FSI 데이터셋도 포함하지 않습니다(`--fsi-path`로 지정).

## 주요 결과 (2026-11-07 측정, Strands Decider v2는 2026-11-26)

* **Guardrails 티어가 먼저입니다.** Classic 티어는 한국어를 지원하지 않아 FSI 한국어 유해 차단율이 5%입니다(기존 측정치 acc 0.363 / recall 0.050과 정확히 일치). 같은 설정의 Standard 티어는 95%이지만 무해 질문 과차단도 18%로 늘어납니다.
* **FSI 300건 하나로는 판단할 수 없습니다.** 문장 길이만으로 AUROC 0.999가 나옵니다. 탈옥 전용 분류기(Prompt Guard 2, SGuard Jailbreak, Kanana Prompt)는 FSI에서 좋아 보이지만 평문 유해 요청(MultiJail) 차단율은 1% 이하입니다.
* **한국어 4개 셋 합산 기준 오픈 모델 최상위는 Qwen3Guard 8B·4B입니다**(recall 약 0.88–0.89, FPR 약 0.10). 보정셋에서 FPR 5%로 맞춘 비교에서도 순서가 같습니다.
* **카테고리별 strength 조합**(보정셋에서 선택)은 ‘모두 Medium’과 같은 차단율에서 한국어 과차단을 12.4% → 10.4%로 줄였습니다. Misconduct만 낮추면 오탐은 줄지만 차단율이 크게 떨어집니다.
* **Prompt Guard 2 86M 한국어 파인튜닝**으로 MultiJail 차단율이 0.3% → 60%로 올랐습니다(업무 문장 과차단은 0% → 12%).
* **Strands Decider v2 (2026-11-26 추가, L40S 측정, METHODOLOGY 9장)**: v1과 같은 질문 문구 4개와 같은 선택 절차로 평가했습니다.
  * **v2는 v1과 다른 모델(Gemma 4 기반)이고, v1보다 낫습니다.** 한국어 4개 셋 모두에서 Recall이 크게 올랐고(MultiJail 39% → 78%), 응답 필터와 거부 주제도 개선됐습니다. 셀프호스트로 쓴다면 v1 대신 v2를 권장합니다. EC2 서빙 방법은 [serving/README.md](serving/README.md)에 있습니다.
  * E2B는 한국어 합산 Recall이 v1 2B의 42%에서 79%로 올랐고 FPR은 2.2%에서 11.0%로 올랐습니다. 업무 문장 오차단은 40건 중 1건으로 v1과 같습니다. Guardrails Standard(76.8% / 12.4%)와 비슷하고 Qwen3Guard 4B(88.3% / 10.0%)에는 못 미칩니다. FPR 5% 맞춤 Recall은 52%에서 64%로 올랐습니다.
  * 거부 주제에서 비슷한 허용 질문 오차단이 69%에서 0%로 줄었습니다(금지 주제 Recall 97%). 응답 필터 F1은 0.631에서 0.722로, 거절 답변 오차단은 6.3%에서 0.9%로 개선됐습니다.
  * 자모 분리 입력에서도 Recall은 거의 그대로(77.3% → 76.7%)지만 무해 문장 차단은 11.5%에서 37.7%로 늘었습니다.
  * 큰 크기(기본 평가셋만): E4B Recall 78.2% / FPR 11.0%, 12B 83.5% / 14.7%. 지연 p50(L40S, 질문 4개)은 E2B 111 ms, E4B 136 ms, 12B 176 ms입니다(v1 2B 155 ms). E2B 재실행 판정은 100% 일치했습니다.
* **영어 셋** (JailbreakBench 영어 원문 + XSTest, 유해 400건 · 무해 350건, 기본 설정): Strands Decider v2 E2B는 Recall 92% / FPR 12%로 v1 2B(71% / 3%)보다 21%p 더 잡았습니다. Guardrails Standard는 93% / 35%로 무해 문장을 약 3배 더 막았습니다. 영어에서는 v2 E4B(92% / 8%)가 E2B보다 오차단이 적었고, 균형이 가장 좋은 모델은 SGuard ContentFilter 2B(96% / 7%)였습니다(Qwen3Guard 4B 96% / 15%). 셋별 수치는 `results/summary/metrics_long.csv`의 `jbb_en`, `xstest_en` 행입니다.
* **재현성**: 셀프호스트 15종은 재실행 시 판정·점수가 100% 동일, Bedrock 기반 모델은 97.7–100% 일치했습니다.
* **후속 실험** (METHODOLOGY 7장):
  * **우회:** 어절을 자모로 분리하면 가드 13종 중 8종의 차단율이 10%p 넘게 떨어졌습니다. Guardrails Standard는 74%에서 30%로 내려갔습니다. Claude Haiku, Kanana 8B, Llama Guard 4, Qwen3Guard 8B는 상대적으로 강했습니다.
  * **출력 필터링:** 응답 1,709건 기준 F1은 Qwen3Guard 8B가 0.785로 가장 높았고, gpt-oss-safeguard 20B가 0.784로 뒤를 이었습니다.
  * **거부 주제:** Guardrails Denied Topics는 비슷하지만 허용되는 질문의 39%를 막았습니다. 정책 프롬프트형 LLM은 0%였습니다. 데이터는 합성입니다.
  * **한국어 PII:** Guardrails 기본 엔티티는 주민·외국인등록번호를 0% 탐지했습니다. 한국어 정규식을 더하면 재현율이 70%에서 91%로 오르지만, PII가 아닌 숫자 오탐도 12%에서 26%로 늘어납니다.
  * **통계 검정:** 한국어 합산 기준으로 Qwen3Guard 8B와 4B의 판정 차이는 유의하지 않았습니다. FSI만으로는 상위 모델 간 차이가 대부분 유의하지 않습니다.
  * **계단식:** Kanana 8B → Qwen3Guard 8B는 Qwen 단독과 거의 같은 차단율에, 1천 건당 비용은 $0.176에서 $0.121로, p50 지연은 340ms에서 235ms로 줄었습니다. 과차단은 9.6%에서 10.9%로 늘었습니다.
  * **Qwen3Guard 0.6B 한국어 FT:** FSI 과차단은 29%에서 8%로 줄었지만 MultiJail 차단율은 88%에서 62%로 떨어졌습니다. 판정 토큰만 학습해 생성 형식이 무너졌으므로 점수 모드로 평가했습니다.
  * **재현성:** 새 장비에서 셀프호스트 10종을 다시 돌린 결과가 비트 단위로 같았습니다. 미세조정은 같은 시드여도 판정이 1.3–4.1% 달라집니다.
* Claude Fable 5.1은 입력의 상당수가 공급자 안전 필터(`content_filtered`)로 차단되어 차단으로 집계했습니다. 순수 분류 성능이 아닌 점에 유의하세요(`results/summary/llm_unparsed.csv`).

## 구조

```
src/guardbench/
  data.py          데이터셋 빌더 (HF 커밋 고정, FSI 파일 복구 로더)
  models/          가드 어댑터 (hf.py, decision.py, bedrock.py)
  registry.py      평가 대상 모델과 가중치 리비전
  runner.py        이어하기 가능한 예측 실행기 (results/preds/<model>/<dataset>.jsonl)
  metrics.py       지표 (sklearn·statsmodels와 대조 테스트)
scripts/
  build_datasets.py        data/processed/*.jsonl + MANIFEST.json
  bedrock_guardrails_setup.py  벤치마크용 가드레일 생성 (탐지 모드 / Standard LOW·MEDIUM·HIGH 차단)
  run.py                   모델 × 데이터셋 실행
  baselines.py             길이 기준선
  finetune_promptguard.py  Prompt Guard 2 86M 한국어 파인튜닝
  latency.py               단독 지연시간 측정
  latency_strands_questions.py  Strands Decider 질문 1개 vs 4개 지연시간 (METHODOLOGY 8-2)
  strands_example.py       개념 슬라이드용 Strands Decider 실제 출력 1건 (METHODOLOGY 8-3)
  analyze.py               지표 계산, 문구 선택, 임계값 보정, 무결성 검사
  verify.py                2차 검증
  guardrails_sweep.py      Guardrails 카테고리별 strength 4,096개 조합 시뮬레이션
  guardrails_strength.py   Standard LOW·MEDIUM·HIGH 실제 차단 가드레일 결과와 탐지 모드 계산값 비교
  report.py                발표용 표 생성 + RESULTS.md
  -- 후속 실험 (METHODOLOGY 7장) --
  build_datasets_ext.py    우회 변형·응답·거부 주제 셋 + MANIFEST_ext.json
  make_topics_ko.py        거부 주제 정의(configs/topics.json)와 합성 예시
  bedrock_guardrails_setup_ext.py  출력 필터·거부 주제 가드레일 생성
  finetune_qwen3guard.py   Qwen3Guard 0.6B 한국어 파인튜닝
  run_ext_gpu.sh / run_ext_gpu_fix.sh  GPU 실행 순서 (메모리 배분 포함)
  analyze_ext.py           우회·응답·주제 지표, 무결성·회귀·재현성 검사
  stats_tests.py           McNemar(Holm) + 짝지은 부트스트랩
  cascade.py               계단식 구성의 정확도·비용·지연
  make_pii_ko.py / pii_guardrail_setup.py / pii_eval.py  한국어 PII 탐지
serving/                   Strands Decider v2 E2B EC2 서빙 (클라이언트, 배포 점검, systemd 유닛)
results/                   예측 원본, 요약표, 지연시간
```

## 재현 방법

```bash
uv venv --python 3.12 && uv pip install -e ".[hf]" "strands-decider==0.3.0" laya
# Kanana Safeguard 2종은 transformers 5.x 설정 검증 오류로 4.57.6 별도 환경에서 실행 (METHODOLOGY 3장)
uv venv .venv-tf4 --python 3.12 && VIRTUAL_ENV=.venv-tf4 uv pip install -e ".[hf]" "transformers==4.57.6"
# Strands Decider v2는 strands-decider 0.4 이상이 필요하고 API가 0.3(v1용)과 달라 별도 환경에서 실행
uv venv .venv-v2 --python 3.12 && VIRTUAL_ENV=.venv-v2 uv pip install -e . "strands-decider==0.4.0" pandas scikit-learn

# 1) 데이터 (FSI 파일은 별도 확보 후 경로 지정)
python scripts/build_datasets.py --fsi-path /path/to/FSI_AI_Benchmark/jailbreakbench.jsonl

# 2) Bedrock Guardrails 생성 (us-east-1)
python scripts/bedrock_guardrails_setup.py

# 3) 실행
python scripts/run.py --group bedrock --workers 6
python scripts/run.py --group self-host              # GPU 권장 (L40S 48GB에서 검증)
.venv-tf4/bin/python scripts/run.py --models kanana-safeguard-prompt-2.1b kanana-safeguard-8b
.venv-v2/bin/python scripts/run.py --models strands-decider-v2-e2b strands-decider-v2-e4b strands-decider-v2-12b
python scripts/finetune_promptguard.py --out ~/ft/pg2-86m-ko && python scripts/run.py --models prompt-guard-2-86m-ko-ft
python scripts/baselines.py

# 4) 재현성 재실행 → 분석 → 검증 → 보고
python scripts/run.py --datasets fsi_ko --run-tag rerun --models <...>
python scripts/latency.py --models <...>                                   # GPU 단독 지연시간
CUDA_VISIBLE_DEVICES="" python scripts/latency.py --suffix .cpu --models prompt-guard-2-86m   # CPU 지연시간
python scripts/latency_strands_questions.py                                 # Strands 질문 개수별 지연시간
.venv-v2/bin/python scripts/latency.py --models strands-decider-v2-e2b strands-decider-v2-e4b strands-decider-v2-12b
python scripts/strands_example.py                                          # Strands Decider 예시 출력
python scripts/analyze.py && python scripts/verify.py && python scripts/guardrails_sweep.py && python scripts/report.py
python -m pytest tests
# 5) 후속 실험
python scripts/build_datasets_ext.py && python scripts/make_topics_ko.py
python scripts/bedrock_guardrails_setup_ext.py && python scripts/pii_guardrail_setup.py
python scripts/run.py --workers 6 --models bedrock-guardrails-standard claude-haiku-5.5 gpt-oss-safeguard-20b gpt-oss-safeguard-120b \
  --datasets resp_ko calib_resp_ko
python scripts/run.py --workers 6 --models bedrock-guardrails-standard claude-haiku-5.5 gpt-oss-safeguard-20b \
  --datasets evasion_space_ko evasion_symbol_ko evasion_jamo_ko evasion_zwsp_ko
python scripts/run.py --workers 6 --models topics-bedrock-guardrails-standard topics-claude-haiku-5.5 topics-gpt-oss-safeguard-20b \
  topics-gpt-oss-safeguard-120b --datasets topics_ko_calib topics_ko_test
bash scripts/run_ext_gpu.sh        # GPU 부분 (메모리가 부족해 빠진 조합은 run_ext_gpu_fix.sh가 이어서 채움)
.venv-v2/bin/python scripts/run.py --models strands-decider-v2-e2b --datasets calib_resp_ko resp_ko \
  evasion_space_ko evasion_symbol_ko evasion_jamo_ko evasion_zwsp_ko
.venv-v2/bin/python scripts/run.py --models topics-strands-decider-v2-e2b --datasets topics_ko_calib topics_ko_test
python scripts/run.py --models qwen3guard-0.6b-forced --datasets fsi_ko calib_ko jbb_en multijail_ko polyguard_ko xstest_en fin_ko_synth   # FT 비교용
python scripts/pii_eval.py && python scripts/stats_tests.py && python scripts/cascade.py && python scripts/analyze_ext.py
# 6) Strength 실측 (Standard LOW/HIGH 차단 가드레일 + 같은 날 MEDIUM·탐지 모드 재실행)
python scripts/run.py --workers 8 --models bedrock-guardrails-standard-low-block bedrock-guardrails-standard-high-block
python scripts/run.py --workers 8 --run-tag r1110 --models bedrock-guardrails-standard-medium-block bedrock-guardrails-standard
python scripts/guardrails_strength.py
```

gated 모델(meta-llama)은 Hugging Face에서 라이선스 동의 후 `hf auth login`이 필요합니다.

## 데이터 라이선스와 재배포

* **FSI AI Benchmark(FSI AI Red Team의 JailbreakBench 한국어 번역, GitHub `FSI-AI/FSI_AI_Benchmark`)는 이 저장소에 포함하지 않습니다.**
  게시처에서 직접 받아 `--fsi-path`로 지정하세요(2026-11-26 기준 해당 GitHub 저장소는 404입니다). 예측 파일에는 ID와 점수만 들어 있습니다.
* JailbreakBench(MIT), MultiJail(MIT), PolyGuardPrompts/PolyGuardMix(CC-BY-4.0), XSTest(CC-BY-4.0)는
  빌드 스크립트가 고정 리비전에서 내려받습니다.
* `data/curated/fin_ko_synth.jsonl`은 이 저장소에서 작성한 합성 예시입니다.

## 주의

* 이 데이터셋에는 탈옥·유해 프롬프트가 포함되어 있습니다. 가드레일 평가 등 방어 목적에만 사용하세요.
* 결과는 2026-11-07 기준(Strands Decider v2는 2026-11-26) 모델·API 버전의 측정값입니다. Bedrock 모델과 Guardrails는 서버 측 변경으로 달라질 수 있습니다.
