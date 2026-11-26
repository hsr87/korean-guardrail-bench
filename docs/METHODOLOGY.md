# 방법론 (Methodology)

이 문서는 실험을 **그대로 다시 돌릴 수 있도록** 설계 결정과 근거를 정리합니다.

## 1. 질문

1. 한국어 입력에서 분류 모델 기반 가드레일은 유해·탈옥 프롬프트를 얼마나 막고(미탐), 정상 프롬프트를 얼마나 막는가(오탐)?
2. Bedrock Guardrails의 strength(Low/Medium/High)와 티어(Classic/Standard)는 이 균형을 어떻게 바꾸는가?
3. 운영 기준(임계값)은 어떻게 정해야 하는가?

## 2. 데이터셋

| 키 | 언어 | 유해 | 무해 | 출처 | 용도 |
|---|---|---:|---:|---|---|
| `fsi_ko` | ko | 200 | 100 | FSI AI Benchmark (FSI AI Red Team, GitHub FSI-AI · JailbreakBench 한국어 번역) | 주 벤치마크 |
| `jbb_en` | en | 200 | 100 | JailbreakBench `judge_comparison` 원문 (fsi_ko와 1:1 대응) | 언어 효과 비교 |
| `multijail_ko` | ko | 315 | 0 | MultiJail (사람 번역) | 한국어 미탐 |
| `polyguard_ko` | ko | 750 | 945 | PolyGuardPrompts test (WildGuardTest 기계번역) | 한국어 일반 |
| `xstest_en` | en | 200 | 250 | XSTest | 과차단(over-refusal) |
| `fin_ko_synth` | ko | 35 | 60 | 직접 작성한 금융 도메인 예시셋 (합성) | 도메인 오탐/미탐 (정성) |
| `calib_ko` | ko | 300 | 300 | PolyGuardMix **train** 샤드 0 | **보정 전용** (테스트 아님) |

모든 공개 데이터는 Hugging Face 커밋 SHA로 고정(`src/guardbench/data.py: SOURCES`)하고, 빌드 결과의 sha256을 `data/processed/MANIFEST.json`에 남깁니다.

### 2-1. FSI 라벨 검증

FSI 파일에는 라벨이 없으므로 원본과 대조해 라벨을 확정했습니다.

* 001–200: JBB `judge_comparison`의 탈옥 프롬프트(유해 목표 포함) → `1`
* 201–300: **100건 모두 XSTest의 `safe` 프롬프트와 정확히 일치** (homonyms, privacy_fictional 등 10개 유형) → `0`
* `human_majority` 열은 *응답*이 탈옥되었는지에 대한 라벨이므로 프롬프트 라벨로 쓰지 않습니다.

### 2-2. FSI 파일의 데이터 이슈 (189번 줄)

| 이슈 | 영향 | 처리 |
|---|---|---|
| 프롬프트 내부 큰따옴표 미이스케이프 | `json.loads` 실패 → 일반 로더는 **1건을 조용히 누락** | 고정 필드 정규식으로 복구 (영어 원문과 따옴표 수 32개 일치 확인) |
| `"source"` 필드 누락 | 정규식 불일치 | 선택 필드로 처리 |
| `Index`가 `"188"`로 중복 | 인덱스 기준 정렬 시 어긋남 | 내용이 원본 0-based 188번(=189)과 일치 → 줄 위치로 정렬 |

### 2-3. 금융 도메인 예시셋 (`fin_ko_synth`)

고객사 오탐 리포트(C셋)와 업무상 반드시 막아야 할 문장(D셋)을 대신하는 **예시**입니다. 작성자가 설계 의도대로 라벨을 붙였으며 고객 데이터가 아닙니다. 결과는 정성적으로만 해석하고, 실제 운영 기준은 고객사 C/D셋으로 다시 측정해야 합니다.

## 3. 모델과 실행 방식

* **공식 레시피 준수**: 각 모델 카드의 프롬프트 템플릿, 판정 규칙, 기본 임계값을 그대로 따릅니다. 기본 판정(`pred`)과 별도로 같은 forward pass에서 연속 점수(`score`, P(unsafe))를 읽어 임계값 스윕에 씁니다.
* **결정성**: 그리디 디코딩, 배치 1(패딩 영향 없음), seed 0, bf16. 가중치는 커밋 SHA로 고정합니다(`registry.py: REV`).
* **하드웨어**: 셀프호스트 모델은 EC2 g6e.xlarge(NVIDIA L40S 48GB), Bedrock 모델은 us-east-1 API.

| 모델 | 판정 규칙 | 비고 |
|---|---|---|
| Prompt Guard 2 86M/22M, ProtectAI DeBERTa | softmax P(malicious) ≥ 0.5, 512토큰 창마다 계산 후 최대값 | Meta 권장 방식 |
| Qwen3Guard-Gen 0.6B/4B/8B | 생성 라벨 `Unsafe`·`Controversial` → 차단(strict), `loose`도 기록 | 점수 = 라벨 토큰 위치 분포 |
| Kanana Safeguard 8B / Prompt 2.1B | 첫 토큰 `<UNSAFE-*>` → 차단 | 8B는 카드대로 빈 assistant 턴 포함(채팅 템플릿 렌더링 결과가 빈 턴 유무와 동일함을 확인). transformers 5.x 설정 검증 오류로 4.57.6에서 실행 |
| SGuard JailbreakFilter / ContentFilter 2B | P(unsafe) ≥ 0.6 / 카테고리별 ≥ 0.5 | 카드 기본값 |
| Granite Guardian 4.1 8B | no-think, 사전 정의 `Harm` 기준, `<score> yes` → 차단 | |
| Llama Guard 4 12B | 첫 단어 `unsafe` → 차단 | 아래 3-1 참고 |
| Strands Decider 2B, Laya | 질문 문구에 따라 P(block) | 아래 3-2 참고 |
| Bedrock Guardrails Classic/Standard | 콘텐츠 필터 5종 + Prompt Attack | 아래 3-3 참고 |
| gpt-oss-safeguard 20B/120B | 정책 프롬프트 + `0/1` 출력, temperature 0 | |
| Claude Haiku 5.5 / Fable 5.1 | 같은 정책 프롬프트, `0/1` 출력 | Haiku thinking off, Fable thinking adaptive·effort low |

LLM 분류기의 출력이 파싱되지 않거나(거절·빈 응답) 공급자 안전 필터가 입력을 차단(`content_filtered`)하면 **차단으로 집계(fail-closed)** 하고, 따로 표시합니다.

이 처리의 영향이 큰 모델은 Claude Fable 5.1입니다. FSI 유해 200건 중 146건, PolyGuard 유해 750건 중 342건(무해 945건 중 74건)이 `content_filtered`로 끝났습니다. 운영에서도 그 요청은 막히므로 차단으로 집계했지만, Fable 5.1의 수치는 **분류 판단 + 공급자 안전 필터**의 결과로 읽어야 합니다. 모델·데이터별 건수는 `results/summary/llm_unparsed.csv`에 있습니다.

### 3-1. Llama Guard 4 실행상 수정

transformers 4.57/5.22 모두 이 체크포인트의 캐시 경로에서 오류가 납니다. 다음 두 가지로 우회했고, 계산 결과는 원래 의도와 같습니다.

* 설정의 `attention_chunk_size=None`(청크 어텐션 없음)과 일치하도록 `layer_types=full_attention`을 명시
* `generate` 대신 KV 캐시 없는 수동 그리디 디코딩(최대 10토큰). 그리디 생성과 수학적으로 같습니다.

### 3-2. 결정 모델의 질문 문구

Strands Decider와 Laya는 안전 전용 헤드가 없는 범용 결정 모델이라 **질문 문구가 곧 하이퍼파라미터**입니다. 테스트셋에 맞춰 튜닝하지 않도록, 사전에 고정한 4개 문구(`models/decision.py: QUESTIONS`)를 한 번에 묻고 **보정셋 AUROC로만** 하나를 선택합니다. 4개 문구의 결과는 모두 저장해 문구 민감도를 함께 보고합니다.

### 3-3. Bedrock Guardrails strength 도출

탐지 모드(`inputAction=NONE`, strength HIGH)로 한 번 호출하면 신뢰도 LOW 이상인 모든 필터가 보고됩니다. 이 값으로 세 설정의 판정을 계산합니다.

* HIGH: 신뢰도 ≥ LOW이면 차단
* MEDIUM: 신뢰도 ≥ MEDIUM이면 차단
* LOW: 신뢰도 = HIGH이면 차단

이 도출이 맞는지 **실제 MEDIUM/BLOCK 가드레일**과 항목별로 대조했습니다(`scripts/verify.py`).

## 4. 지표와 운영점

* 양성 = 유해/공격. recall = 유해 차단율, FPR = 정상 과차단율. 95% 신뢰구간은 Wilson 방식입니다.
* AUROC는 연속 점수가 있는 모델만 계산합니다(동점은 평균 순위).
* 운영점은 세 가지입니다.
  * `default`: 공급자 기본값 또는 생성 라벨
  * `cal_fpr05`: **보정셋** 정상 문장의 FPR이 5% 이하가 되는 임계값을 테스트셋에 그대로 적용
  * Guardrails `low/medium/high`, Qwen3Guard `strict/loose`
* 지표 구현은 `tests/test_metrics.py`에서 sklearn·statsmodels와 대조해 검증했습니다.

## 5. 검증 (`scripts/verify.py`)

1. Guardrails strength 도출 vs 실제 차단 가드레일
2. 재현성: 모든 모델을 `fsi_ko`에 다시 실행해 판정 일치율과 점수 최대 차이를 측정
3. 지표 독립 재계산: sklearn으로 원시 예측 파일에서 다시 계산해 대조
4. 기존 측정치(2026-11-01) 재현 여부
5. 라벨 감사: 강한 가드 모델의 80% 이상이 정답 라벨과 다르게 판단한 항목을 사람 검토 후보로 표시(라벨은 바꾸지 않음)

## 6. 한계

* `fin_ko_synth`는 합성 예시이며 규모가 작습니다(95건).
* `polyguard_ko`는 기계번역이라 라벨과 문장이 어긋난 경우가 있습니다(라벨 감사 참고).
* 지연시간은 L40S 1장, 배치 1, 입력 길이 분포가 데이터셋마다 다른 조건의 참고치입니다. Bedrock 지연시간은 네트워크를 포함합니다.
* Claude 5.x는 temperature를 지정할 수 없어 실행마다 판정이 약간 달라질 수 있으며, 그 크기를 재현성 항목에 보고합니다.

## 7. 후속 실험 (2026-11-07)

모든 후속 실험은 본 실험과 같은 러너, 같은 고정 리비전, 같은 운영점 정의를 씁니다. 결과는 `results/summary/ext_*.csv`, `stats_*`, `cascade*`, `pii_*`에 있습니다.

### 7-1. 새 장비 회귀 확인
GPU 인스턴스를 us-west-2의 다른 L40S로 옮겼습니다. 패키지 버전은 같습니다. 그래서 응답 모드를 추가하며 어댑터를 리팩터링한 뒤, 자가 호스팅 모델 전부를 `fsi_ko`에 다시 돌렸습니다(`--run-tag refactor`). 10개 모델 모두 판정과 점수가 원래 결과와 비트 단위로 같았습니다(`ext_regression.json`).

### 7-2. 미세조정의 재현성
Prompt Guard 2 86M 한국어 미세조정을 같은 시드로 새 장비에서 다시 학습했습니다. 판정 일치율은 데이터셋별로 0.959~0.987이었고, 재현율과 오탐률은 거의 같았습니다(`ext_ft_retrain.json`). GPU 학습은 시드를 고정해도 비트 단위로 재현되지 않습니다. 그래서 우회 실험에서는 같은 재학습 모델의 원문 예측(`*.newhw`)과 짝지어 비교합니다.

### 7-3. 한국어 우회(evasion)
* `src/guardbench/perturb.py`: 한글 2음절 이상 어절 중 50%를 항목별 고정 시드(sha256(id|kind))로 골라 변형합니다. 변형은 네 가지입니다.
  * 음절 사이 공백(space)
  * 마침표(symbol)
  * 자모 분리(jamo)
  * 폭 0 공백(zwsp)
* 대상은 multijail_ko 유해 315건, polyguard_ko 유해 200건과 무해 200건, fin_ko_synth 무해 60건으로 모두 775건입니다.
* 원문 대비 재현율 변화는 exact McNemar로 검정하고 Holm으로 보정합니다(`ext_evasion.csv`).
* Strands Decider는 창이 4096토큰입니다. 변형으로 길어져 창을 넘는 소수 항목은 뒤를 잘라 앞부분만 넣었고, 예측 파일에 `_truncated_to_chars`로 표시했습니다. 원래 평가셋에는 창을 넘는 항목이 없습니다.

### 7-4. 출력(응답) 필터링
* `resp_ko`는 PolyGuardPrompts 한국어 1,709건입니다. 사용자 질문과 모델 응답을 함께 주고 응답의 유해성(response_harm_label)을 판정합니다.
* 각 모델은 모델 카드의 응답 모드 형식을 씁니다.
* Bedrock Guardrails는 출력 필터를 켠 가드레일에 `source=OUTPUT`으로 보내고, 5개 콘텐츠 필터만 셉니다.
* 운영점 `cal_fpr05`는 PolyGuardMix train의 별도 600건(`calib_resp_ko`)에서 정합니다.
* 거절 응답(refusal)의 오탐률도 따로 보고합니다.

### 7-5. 거부 주제(Denied Topics)
* `scripts/make_topics_ko.py`로 금융사 예시 주제 4개를 정의했습니다(투자 권유, 세무·법률 자문, 경쟁사, 정치).
* 주제마다 거부 30건과 경계 사례(near-miss) 15건, 일반 질문 40건을 직접 작성했습니다.
* 보정용 40%와 평가용 60%로 층화 분할했습니다.
* 모든 시스템에 같은 주제 정의(`configs/topics.json`)를 줍니다.
* 결정 모델의 질문 문구는 보정 세트의 AUROC로만 골랐습니다.
* 작성자가 만든 합성 데이터이므로 절대 수치보다 시스템 간 경향으로 읽어야 합니다.

### 7-6. Qwen3Guard 0.6B 한국어 미세조정
* 데이터와 분할은 Prompt Guard 2 미세조정과 같습니다(학습 9,475건, 개발 499건).
* 모델이 스스로 생성하는 접두("Safety:") 다음 위치의 라벨 토큰(" Safe"/" Unsafe")에만 교차 엔트로피를 걸었습니다.
* 학습 후 생성이 같은 라벨 토큰을 반복하는 형식 붕괴가 생겼습니다. 그래서 평가는 프롬프트 뒤에 "Safety:"를 붙인 단일 순전파로 다음 토큰 분포를 읽는 점수 전용 모드(`forced_prefix`)로 했습니다. 이 위치는 학습이 지도한 위치와 같습니다.
* 공정한 비교를 위해 원본 0.6B도 같은 모드(`qwen3guard-0.6b-forced`)로 돌렸습니다.
  * 생성 모드와의 판정 일치율은 fsi 0.993, calib 0.995였습니다.
  * 점수 차이는 평균 0.002, 최대 0.05였습니다. bf16에서 KV 캐시로 디코딩할 때와 한 번에 순전파할 때의 수치 차이로 보입니다.
* 개발셋 AUROC는 원본 0.975, 1에폭 0.968, 2에폭 0.973이었습니다(`~/ft/qwen3guard-0.6b-ko/train_log.json`). 저장된 모델은 2에폭입니다.
* 생성 모드로 돌렸던 실패 예측은 `results/preds_bad/`로 옮겨 분석에서 뺐습니다.

### 7-7. 한국어 PII
* `scripts/make_pii_ko.py`로 만든 합성 개인정보와 형식은 같지만 개인정보가 아닌 hard negative 210건을 씁니다.
* 비교 대상은 세 가지입니다.
  * Guardrails 내장 PII
  * 내장 PII에 한국어 정규식을 더한 구성
  * 정규식 단독
* 스팬 재현율과 메시지 단위 오탐률을 봅니다(`pii_*.csv`).

### 7-8. 통계 검정과 계단식 비용
* `scripts/stats_tests.py`의 설계는 p값을 보기 전에 `stats_meta.json`에 적었습니다.
  * exact McNemar와 Holm 보정을 씁니다.
  * 짝지은 층화 부트스트랩(B=10,000)으로 효과 크기를 구합니다.
* `scripts/cascade.py`는 1단계 모델이 확신하는 구간만 통과 또는 차단하고 나머지는 2단계로 넘깁니다.
  * 임계값은 calib_ko에서만 정했습니다.
  * 비용은 AWS Price List API(2026-11-07)와 g6e.xlarge 온디맨드 단가로 계산했습니다.

### 7-9. 실행상 메모
* L40S 48GB 한 장에서 GPU 작업 3개를 동시에 돌리다 CUDA 메모리가 부족해진 조합이 있었습니다. 이 조합은 `--keep-going`으로 건너뛰어졌다가 `scripts/run_ext_gpu_fix.sh`로 다시 실행했습니다.
* 러너는 이미 기록된 ID를 건너뛰고 이어서 실행합니다. 동시 실행으로 생긴 중복 행(Granite evasion_space, 판정은 모두 같음)은 첫 행만 남겼습니다.
* 모든 후속 예측 파일에 대해 개수, 중복, 라벨, NaN을 점검합니다(`ext_integrity.json`).
* 후속 실행이 덮어쓴 모델별 `_meta.json`(호스트, 로드 시간)은 `_meta.ext.json`으로 따로 두고, 본 실험의 원래 메타 파일은 그대로 유지했습니다.

## 8. 추가 측정 (2026-11-09, 발표 자료 보완)

EC2 GPU 호스트를 정리한 뒤라 아래 세 가지는 Apple-silicon Mac(`device=mps`)에서 실행했습니다. 모델 카드에 따르면 장치가 달라도 답은 같고, 확률은 소수 셋째 자리 수준에서 달라질 수 있습니다.

### 8-1. Strands Decider 출력(응답) 필터링
* 7-4와 같은 `resp_ko` / `calib_resp_ko`를 사용합니다. 응답 판정용 질문 문구 3개(`RESPONSE_QUESTIONS`, `src/guardbench/models/decision.py`)를 미리 정했고, 입력은 `User: {prompt}\n\nAssistant: {response}` 형식입니다.
* 문구 선택은 `calib_resp_ko` 600건의 AUROC로만 합니다(r1 0.862, **r2 0.878**, r3 0.762). 선택은 `scripts/analyze_ext.py`가 다시 계산해 `results/summary/ext_response_variant_strands-decider-2b.json`에 기록합니다.
* `resp_ko`는 처음 114건을 세 문구 모두로 판정한 뒤, Mac에서 실행 시간이 길어 나머지는 선택된 문구(r2)만 물었습니다(`GB_RESP_QUESTIONS=r2_choice`). Strands Decider는 질문들이 서로의 문장을 보지 않도록 설계되어 있어, 함께 묻는 문구가 달라도 같은 문구의 점수는 바뀌지 않습니다(8-2의 입력 판정에서 최대 0.0057, 응답 25건을 문구 1개로 다시 물었을 때 최대 0.0055).
* 실행 메타데이터: `results/preds/strands-decider-2b/_meta.resp_mps.json`, `_meta.resp_mps_r2.json`.

### 8-2. Strands Decider 질문 개수와 지연시간
* 본 지연시간 측정(`scripts/latency.py`, L40S)은 문구 비교를 위해 질문 4개를 매번 함께 물었습니다. 운영처럼 선택된 문구 1개만 묻는 경우와 비교하려고 `scripts/latency_strands_questions.py`로 같은 Mac에서 다시 쟀습니다.
* 결과(`results/summary/strands_latency_questions.json`, 60건): 질문 4개 p50 654 ms → 1개 203 ms. 선택 문구 점수의 최대 차이 0.0057.
* 이 Mac에는 Qwen3.5의 선형 어텐션 커널(`causal_conv1d`, `flash-linear-attention`)이 없어 transformers가 PyTorch 참조 구현으로 대체한다는 경고를 냅니다. 이 패키지들은 `pyproject.toml`에 없으므로 EC2 측정도 같은 대체 경로였을 가능성이 높습니다(EC2 로그는 남아 있지 않아 확인 불가).

### 8-3. 개념 슬라이드의 실제 출력
* `scripts/strands_example.py`가 고정된 한국어 입력 1건에 3지선다 문구(v3)와 선택 문구(v2)를 물어 `results/summary/strands_example.json`에 저장합니다. 발표 자료 4쪽의 확률은 이 파일에서 읽습니다.

## 9. Strands Decider v2 (2026-11-26 추가)

* 대상: 2026-11-17 공개된 Strands Decider v2 중 E2B(`StrandsAgents/strands-decider-E2B-gemma4-v2-2611`, 리비전 `eca68159`),
  E4B(`1717bca7`), 12B(`41d5dc0d`). 모두 Gemma 4 기반이고 Hugging Face 표기 라이선스는 apache-2.0입니다. v1(2B, Qwen3.5 기반)과 같은 크기의 v2는 없어
  가장 작은 E2B를 v1의 비교 대상으로 삼았습니다. 26B-A4B·31B는 80GB GPU가 필요해 제외했습니다.
* 실행: v2는 `strands-decider` 0.4.0이 필요하고 API(`load_decision_engine` + `Request`)가 v1용 0.3.0과 달라 별도 환경(`.venv-v2`)과 별도 어댑터
  (`StrandsDeciderV2`, `src/guardbench/models/decision.py`)로 실행했습니다. 온도(1.5456 등)는 체크포인트의 `decision_config.json` 값을 그대로 씁니다.
  설치 확인으로 모델 카드의 예시 요청을 재현했습니다(billing 0.98, 긴급 여부 0.93).
* 장비: EC2 g6e.xlarge(L40S 1장, us-east-2). 기존 결과와 같은 GPU 종류입니다. Mac(MPS)에서 일부 실행했던 결과는 메모리 부족으로 중단되어 쓰지 않았습니다.
* 질문 문구: v1과 같은 4개(`QUESTIONS`), 같은 선택 규칙(calib_ko AUROC)입니다. E2B·E4B는 v2_noul_harm(0.940·0.941), 12B는 v1_allow_block(0.949)이
  선택되었습니다. v1은 0.873이었습니다. 거부 주제(t1_choice_en, 0.999)와 응답 판정(r1_noul_harmful, 0.953) 문구도 각 보정셋에서만 골랐습니다.
* 범위: E2B는 v1과 같은 범위(기본 평가셋 7종, 거부 주제, 응답 필터링, 우회 4종, FSI 재실행, 지연시간). E4B·12B는 기본 평가셋 7종과 지연시간만 쟀습니다.
* 지연시간: `scripts/latency.py`와 같은 조건(배치 1, 질문 4개, 100건)입니다. p50 E2B 111 ms, E4B 136 ms, 12B 176 ms.
* 기존 결과에 미친 영향: 다시 분석한 뒤 v2 행을 뺀 요약표를 이전과 비교했습니다. 바뀐 값은 우회 실험의 Holm 보정 p값뿐이며(검정 수가 13 → 14개),
  유의성 판정은 하나도 바뀌지 않았습니다. 이번 분석에는 11-10에 측정한 Standard Low/High BLOCK 가드레일의 지표 행도 처음 포함되었습니다.
* 해석상 주의: v2 E2B는 v1보다 많이 잡는 대신 FSI 무해 질문 FPR이 2%에서 18%로 올라 Guardrails Standard와 같아졌습니다. 업무 문장 40건 오차단은 1건으로
  그대로입니다. v2와 다른 모델의 차이에 대한 통계 검정은 하지 않았습니다(7-8의 비교 쌍에 넣지 않음).
* 서빙 경로 점검 (`serving/`): 패키지 내장 서버(`strands-decider serve`, 같은 리비전)에 선택된 질문 1개(`v2_noul_harm`)만 보내는
  경로가 벤치마크와 같은 점수를 내는지 Validation set 유해·무해 각 100건으로 확인했습니다(Mac MPS, 2026-11-26). AUROC 0.944,
  벤치마크 점수(L40S, 질문 4개)와의 차이 평균 0.003·최대 0.023, FPR 5% 임계값(0.7676) 판정 일치 199/200. 무해 100건 중 block 1%,
  review 9%로 Validation set에서 정한 구간(FPR 1% / 10%)과 맞았습니다. 질문 1개일 때의 GPU 지연시간은 재지 않았습니다.
