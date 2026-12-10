# Qwen 0.5B 법률 요약 실험 종합 리뷰

QLoRA는 미학습 Qwen보다 정답 요약과의 일치도가 높고 출력 중단이 적었다. 핵심 주문을 모델이 직접 완성한 비율은 별도 원문 검수에서 최대 3/24건이었다. 프롬프트 변경, 사실성 DPO 3 epoch, 후보 재선택에서도 주문 누락은 이어졌다. 사용자에게 판결 결과를 전달하는 경로에서는 원천 주문을 먼저 표시하는 방식의 효과가 가장 분명했다.

완료된 QLoRA 어댑터 15개와 DPO 어댑터 2개를 검토했다. ROUGE-1·2·L, BERTScore, 입력·원문 SummaC, 어휘 근거율, 신규 2-gram, 입력 축약, 출력 상한, 값 검출, 출력 길이, 학습 시간, GPU, 검증 loss, 원문 대조 오류, 핵심 주문 재현율의 모델별 수치와 분모는 [상세 지표](model_metrics.md)에 있다. 높은 자동 점수와 좋은 법률 요약의 차이는 직접 모순과 필수 주문 누락을 대조해 판단했다.

## 데이터와 비교 조건

| 데이터 | 학습 | 개발 | 테스트 | 어댑터에 적용한 주요 평가 |
|---|---:|---:|---:|---|
| data 3% | 1,424 | 158 | 199 | 동일한 199건 |
| data2 | 4,742 | 528 | 664 | 동일한 40건과 data100 공통 64건 |
| data100 판례 | 35,804 | 3,981 | 4,771 | 공통 64건, 이유 생성 24건+24건, DPO 12건, 주문 경계 전체 |

data 3%와 data2에는 판례와 행정심판 재결례가 포함됐다. data100은 판례만 사용했다. 공통 64건은 두 전처리의 입력이 같아진 사건 32건과 달라진 사건 32건을 뽑았고, 같은 전처리 안에서 두 데이터의 어댑터에 동일 입력을 줬다. 이 표본에서 확인한 정규화 중복에 따른 교차 데이터 제외 기록은 비어 있다. 전체 테스트에는 전처리 입력이 달라지는 사건이 1,273/4,771건이므로 32:32 표본 평균은 전체 테스트의 구성비를 그대로 반영하지 않는다. [data 3% 데이터](../../data/data/stats.json) · [data2 데이터](../../data2/sft115_10pct_cpt1.8_share/data/stats.json) · [data100 데이터](../../data100/sft115_100pct_cases_share/data/stats.json) · [공통 평가](../../evaluation/runs/data2_vs_data100_test_n64_2b3cff281f8c/comparison.json)

## 미학습 모델과 QLoRA

| 같은 표본에서의 비교 | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore | 출력 상한 |
|---|---:|---:|---:|---:|---:|
| data 3% 199건 · 미학습 Qwen | 38.01 | 22.12 | 24.90 | 63.37 | 135/199 |
| data 3% 199건 · 미적용 QLoRA 6 epoch 실행본 | 53.45 | 38.61 | 42.26 | 78.80 | 16/199 |
| data2 40건 · 미학습 Qwen | 42.88 | 25.07 | 26.55 | 63.71 | 28/40 |
| data2 40건 · 앞 2문장 추출 | 20.19 | 8.76 | 13.82 | 57.18 | 0/40 |
| data2 40건 · 미적용 QLoRA | 61.90 | 51.47 | 53.90 | 79.45 | 2/40 |

BERTScore는 data 3%에서 두 조건 모두 채점 가능한 54건, data2에서 세 조건 모두 채점 가능한 10건이다. data 3%에서 ROUGE-L은 +17.37점, 짝지은 95% 구간은 +13.37~+21.42점이다. 전체 원문의 어휘 근거율은 67.82→96.48점, 원문에 없는 글자 2-gram은 18.13→3.41점, 원문에 없는 값이 검출된 문서는 12→4건이었다. [data 3% 기준선](../../evaluation/runs/pre_textrank_base_vs_6epoch_test_n199_768/comparison.json)

data2의 동일 39건에서 원문 SummaC는 미학습 55.45, 미적용 QLoRA 76.59, 앞 2문장 추출 94.53점이었다. 앞 문장을 그대로 가져온 짧은 요약은 원문 근거 점수를 높게 받을 수 있지만, 이 경우 정답 요약과의 ROUGE-L은 13.82였다. [data2 기준선 검증](../../evaluation/runs/data2_qlora_five_way_test_n40_f195a63b50e2/verification/comparison.json)

초기 Colab 미학습 Qwen의 별도 20건은 20/20건 처리, ROUGE 51.70/27.52/34.45, BERTScore 72.85, 출력 상한 5/20건이었다. 반복 4-gram 비율은 9.43%, 평균 생성 시간은 5.84초였다. 조문 값의 원문 micro 일치율은 5/10, 정답 micro 재현율은 4/10이었고, 원문에 없는 조문 패턴이 나온 사건은 4건이었다. 날짜는 예측값 3개, 금액은 예측값이 0개였다. 이 결과는 별도 표본·채점 코드에서 산출했다. [Colab 정밀도·재현율·신뢰구간 및 비용](colab_n20_metrics.json)

## 전처리와 학습 규모

- **data 3% 199건.** TextRank+MMR 2 epoch의 ROUGE-L 47.19와 BERTScore 81.52가 가장 높았다. 같은 1 epoch 조건에서 미적용·TextRank ROUGE-L은 43.27·41.81이었고 차이의 95% 구간은 0을 포함했다. TextRank는 런타임 입력 축약 83→0건으로 줄였으며 출력 상한은 양쪽 모두 18건이었다. [모델별 지표](model_metrics.md) · [1 epoch 실험](../../evaluation/runs/qlora_1epoch_test_n199_05a979d4ebf8/comparison.json)
- **data2 40건.** TextRank+MMR은 ROUGE-L 56.80, TextRank는 BERTScore 85.02로 가장 높았다. 랜덤 문장 추출의 ROUGE-L은 45.57이었다. TextRank와 혼합의 ROUGE-L 차이는 1.00점이었고 짝지은 95% 구간은 0을 포함했다. 핵심 주문을 맞힌 무작위 24건의 결과는 MMR 1건, 다른 네 조건 0건이다. 모델마다 학습 epoch와 저장 체크포인트가 달랐다. [data2 자동 지표](../../evaluation/runs/data2_qlora_five_way_test_n40_f195a63b50e2/comparison.json) · [원문 대조](../outcome_reliability/report.md)
- **data2에서 data100으로 확대.** 동일 64건에서 TextRank의 ROUGE-L은 35.11→39.26, 혼합은 36.52→38.29였다. 두 짝지은 차이의 95% 구간은 각각 −0.95~+8.84점, −3.03~+6.88점이다. 무작위 24건의 주문 통과는 TextRank 2→2건, 혼합 3→3건이었다. [같은 입력과 테스트로 비교](../../evaluation/runs/data2_vs_data100_test_n64_2b3cff281f8c/comparison.json) · [원문 검수](../outcome_reliability/report.md)
- **data100 내 TextRank와 혼합.** 동일 2 epoch, 17,902회 업데이트 조건에서 TextRank·혼합의 ROUGE-L은 39.26·38.29점이었다. 혼합에서 TextRank를 뺀 95% 구간은 −5.25~+3.17점이었다. 원문 어휘 근거율은 96.88·92.25점이고 출력 상한은 4·3건이었다. 최저 개발 loss는 0.3189·0.3156, 실행 시간은 20.29·21.43시간, PyTorch 최대 GPU 할당은 둘 다 6.51GiB였다. [data100 두 전처리 비교](../../evaluation/runs/data100_textrank_mmr_test_n64_3c8f89772177/comparison.json)

미적용 1→6 epoch 실행에서 ROUGE-L은 43.27→42.26이었다. 6 epoch 실행이 내보낸 가중치는 검증 loss가 가장 낮은 650번째 업데이트, 약 1.83 epoch 지점이었다. 혼합 2 epoch→추가 4 epoch 실행은 ROUGE-L 47.19→46.74, 오류 유형 표본의 주문 누락 7/8→7/8이었다. 추가 실행본의 최적 가중치는 추가 학습 50번째 업데이트였다. [학습 가중치 저장 시점](model_metrics.md) · [추가 학습 평가](../../evaluation/runs/textrank_mmr_continued_test_n199_af4cf5025987/comparison.json)

## 원문 대조 사실 일관성과 결론

원문 대조로 직접 모순, 근거 불충분, 실제 주문 누락을 각각 판정했다. 오류 유형을 보려고 고른 128개 요약에서는 모델별 직접 모순이 최대 2/8건이었다. 동일 64건의 비교에서 따로 본 6건은 data2와 data100의 네 어댑터 모두 모순 1/6, 주문 누락 5/6이었다. 이 수치는 오류 검토용 표본의 결과다. [모든 어댑터의 판정 및 사례](../legal_review/report.md)

별도 무작위 검수 384개 요약에서는 어댑터별 핵심 주문 통과가 data 3% 0–1/21, data2 0–1/24, 공통 2–3/24였다. 공통 표본 3/24의 95% Wilson 구간은 4.3~31.0%였다. data 3%의 세 제외 사건은 이후 원천 ZIP에서 주문이 복구됐다. 이 표의 21건은 기존 검수의 분모다. [무작위 원문 검수와 신뢰구간](../outcome_reliability/report.md) · [주문 복구](../order_display/report.md)

- **금액.** `2022구합65598`에서 data100 TextRank는 113,496,500원 청구액을 지급 명령이라고 썼다. 실제 주문은 52,138,500원 지급이며, 해당 요약의 SummaC는 99.67점이었다. [모순 판정](../legal_review/data100_common_annotations.json) · [자동 점수 원자료](../../evaluation/runs/data2_vs_data100_test_n64_2b3cff281f8c/per_document.jsonl)
- **판단 주체와 근거 부족.** `2021노238`의 실제 주문은 검사 항소 기각이다. 일부 생성 이유는 원심 무죄 판결에 사실오인이 있다는 검사의 주장을 법원 판단처럼 적었다. `2019누31053`에서는 TextRank+MMR이 종교단체 교무관장의 근로자성 사건에 원문에서 확인되지 않는 공장 주식 처분을 넣었다. [주문과 이유 대조](../../evaluation/runs/data100_order_methods_test_n24_81ca22f42027/report.md) · [주식 처분 서술](../../evaluation/runs/data100_verified_rewrites_n30_e21abb5c9587/rewrites.jsonl)
- **핵심 주문 누락.** `2005노119`의 원심 파기와 벌금 30만 원은 data 3%와 공통 평가의 12개 기존 요약에서 모두 빠졌다. [사건별 판정](../legal_review/report.md)

## 생성과 후처리 실험

| 방식 | 실제 평가에서 관찰한 결과 |
|---|---|
| 결론 우선 프롬프트 | 동일 24건에서 기존 TextRank 2/24·혼합 3/24가 2/24·2/24로 바뀌었다. |
| 프롬프트 다섯 형식 | 240개 생성에서 형식별 핵심 주문 정확은 TextRank 0–2/24, 혼합 각 1/24였다. 제목·JSON이 요구된 192개에서 형식 준수 0건이었다. |
| 생성 후 근거 대조와 문장 수정 | 알려진 오류 비교 6개 중 5개를 교정했다. 실제 지급액 1개와 주장 주체 4개다. 무작위 12건의 요약 24개에는 규칙 검출 0건이었고, 재대조에서 위 공장 주식 사례가 확인됐다. |
| DPO 1→3 epoch | 고정된 선호 테스트에서 기존·1·3 epoch 모두 14/14로 정답 요약의 점수가 높았다. 같은 사건 12건의 실제 생성에서 완전한 주문은 1/12가 유지됐다. 주요 처분 방향을 명시한 결과는 1/12→1/12→2/12였다. |
| 초기 data100 후보 재선택 | 어댑터마다 24건을 보았다. 가중 선택에서 직접 모순은 TextRank 1→3건, 혼합 0→1건이었다. 기본 교체는 48개 중 1개를 교체해 반복을 제거했지만 그 사례에 조문 귀속 모순이 생겼다. |
| DPO 3 epoch 후보 재선택 | 동일 12건에서 108개 후보 검토. 기본 교체 1건으로 상한 도달 1→0건. 가중 선택은 5건을 교체했고 주요 처분 방향은 2/12→1/12였다. 두 방식의 핵심 주문은 1/12로 유지됐다. |

[주문 방식 실험](../../evaluation/runs/data100_order_methods_test_n24_81ca22f42027/report.md) · [프롬프트 실험](../../evaluation/runs/data100_order_prompts_test_n24_98f607ea4baf/report.md) · [원문 근거 수정](../../evaluation/runs/data100_verified_rewrites_n30_e21abb5c9587/report.md) · [DPO 3 epoch 검수](../../qlora_factual/runs/textrank_mmr_dpo_7673af1cbf26/generations_n12_2dba07c3f6e0/review.md) · [초기 후보 재선택](../../evaluation/runs/data100_rerank_test_n24_7fa86f526924/review.md) · [DPO 후보 재선택](../../qlora_factual/runs/textrank_mmr_dpo_7673af1cbf26/generations_n12_2dba07c3f6e0/rerank_updated_f8a5da35ea1a/review.md)

DPO 학습 108쌍 중 94쌍이 기각을 인용으로 바꾼 예였다. 핵심 주문을 빠뜨린 부정 사례와 주체를 바꾼 학습 쌍은 포함되지 않았다. 기존 저장 요약을 같은 12건에서 다시 채점한 결과 DPO 전·1·3 epoch의 ROUGE-L은 **58.19·55.78·47.69**, BERTScore는 **82.45·82.39·78.62**(공통 9건)였다. 3 epoch와 DPO 전의 ROUGE-L 차이 −10.50점은 95% 구간 −29.78~+6.47점이었다. 직접 확인된 모순도 남았다. `94고단1762`의 원문은 증 제3호 서명을 모두 피고인의 필적이라고 진술했다고 기록하지만, 3 epoch 요약은 같은 증거에 대해 공소외 2의 필적이라고도 썼다. [같은 12건의 새 자동 채점](dpo_cached_scores.json) · [원문 근거 판정](../../qlora_factual/runs/textrank_mmr_dpo_7673af1cbf26/generations_n12_2dba07c3f6e0/review.md)

후보 가중 선택은 같은 11건에서 SummaC를 61.00→72.81점으로 높였고 ROUGE-L은 12건에서 47.69→37.70점으로 낮아졌다. `2008가합2162`에서 선택된 후보는 국가배상책임이 인정되지 않았다고 썼으나 SummaC는 99.80이었다. 실제 법원은 대한민국에 두 원고에 대한 배상 의무를 인정했다. [후보 선택의 점수와 모순](../../qlora_factual/runs/textrank_mmr_dpo_7673af1cbf26/generations_n12_2dba07c3f6e0/rerank_updated_f8a5da35ea1a/review.md)

## 주문 기본 표시와 이유 생성

- **저장 결과의 기본 표시.** 원천 주문은 기존 17개 어댑터의 평가 묶음 기준 315/315건과 요약 2,072/2,072개에 표시했다. 315건에 서로 다른 사건번호 312개가 포함됐다. 별지·별표 참조 주문은 17건이었다. [묶음별 표시본과 원문 근거](../order_display/report.md)
- **새 이유 생성.** 원문 주문을 그대로 보여주고 모델이 이유를 쓰는 별도 24건에서 주문 경계가 두 어댑터 모두 24/24 정확했다. 이유의 직접 모순은 TextRank 1건, 혼합 2건이었다. 근거 부족·귀속 불명확은 0·2건, 반복으로 숨긴 이유는 1·2건이었다. 앞선 24건까지 합친 주문 표시율은 각 48/48이며, 이유의 직접 모순은 각 2/48이었다. 앞선 24건과 새 24건에는 반복 출력 가드의 적용 시점이 다르다. [독립 24건 이유 검수](../../evaluation/runs/summarize_textrank_test_n24_015c3ed0126d/review.md) · [이전 24건 주문·이유 검수](../../evaluation/runs/data100_order_methods_test_n24_81ca22f42027/report.md)
- **전체 data100 주문 경계 재집계.** 같은 4,771건에서 정제 원문 규칙은 **4,582건(96.04%)**, 사건번호와 판례일련번호를 대조한 원천 ZIP 규칙은 **4,764건(99.85%)**의 주문 경계를 받았다. 원천 ZIP 방식의 7건은 사건 매칭 실패 4건, 경계 미확인 3건이었다. 전체 값은 규칙 적용 범위이며 정확도는 원문 대조 표본의 수치를 사용한다. [전체 경계 집계와 확인 불가 사건](order_coverage_full.json)

## 종합 판단

미학습 모델에서 QLoRA로 바꿨을 때의 개선이 가장 크고 짝지은 비교에서도 일관됐다. 전처리와 학습 데이터 증가는 일부 자동 지표에 이점이 있었지만 핵심 주문이 들어가는 비율은 여전히 낮았다. 판결 결과를 먼저 확인하는 화면에는 원천 주문 표시가 근거 있는 개선이다. 생성된 이유는 당사자·심급·조문 귀속 오류가 남을 수 있으므로, 주문 표시율과 이유의 원문 대조 결과를 함께 보는 것이 이 실험의 성과를 가장 잘 설명한다.
