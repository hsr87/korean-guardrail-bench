# 한국어 PII 탐지 실험 메모 (2026-11-07)

* 데이터: `data/curated/pii_ko.jsonl` (630건 = PII 포함 420 + 하드 네거티브 210), `scripts/make_pii_ko.py` seed 0,
  sha256 90d331ec1fcf8d3f751fcaf93445ba1acd187ac7064460b58c202b3c6f2a4265. **모든 식별번호는 합성값**(체크섬 유효).
* 가드레일 (us-east-1, 탐지 모드 action NONE, 버전 1): gb-pii-builtin, gb-pii-builtin-regex.
* 재현성: 두 가드레일 모두 재실행 시 630/630 메시지의 탐지 결과(type, match)가 동일.
* 독립 재검산: 오프셋 없이 문자열 포함 관계로 재계산한 type-agnostic recall이 숫자 유형 전부 일치.
  이름만 차이(0.887 vs 0.800): Guardrails가 이름 3글자 중 2글자만 잡는 경우(13건) → `recall_full_coverage` 열로 별도 보고.
* 가격 (AWS Pricing API, AmazonBedrock, us-east-1, 2026-11-07 조회):
  SensitiveInformationPolicyPaidUnitsConsumed $0.10 / 1K text units, SensitiveInformationPolicyFreeUnitsConsumed $0.
  관측: built-in만 쓴 가드레일은 630 units 전부 유료로, built-in+regex 가드레일은 630 units가 전부 free units로 보고됨.
  과금 구분 기준은 문서로 확인하지 못함(미검증).
* 한계: 정규식 기준선과 데이터셋을 같은 작성자가 설계해 정규식 기준선 recall(이름 제외 100%)은 상한에 가까운 값임.
  2020-10 이후 발급 주민등록번호는 체크 디지트가 없어 strict 모드가 놓침(데이터셋엔 체크섬 유효 번호만 포함).
