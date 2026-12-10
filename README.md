# 한국어 판결문 요약 실험

Qwen2.5-0.5B-Instruct를 QLoRA로 학습하고, 원문 입력·가중 TextRank·무작위 문장 추출·MMR을 비교한 프로젝트입니다.

| 경로 | 내용 |
|---|---|
| [data/code](data/code) | 판결문 정제, 데이터 구성, 토큰 길이와 원문 근거 확인 |
| [qlora_pre_textrank](qlora_pre_textrank), [qlora_textrank](qlora_textrank), [qlora_random](qlora_random), [qlora_mmr](qlora_mmr), [qlora_textrank_mmr](qlora_textrank_mmr) | 전처리별 QLoRA 실행 코드 |
| [evaluation](evaluation) | ROUGE, BERTScore, 한국어 SummaC-ZS와 모델 비교 |
| [집계 평가 결과](evaluation/runs/qlora_preprocessing_test_n199_a6ab8cfbbbf0/comparison.json) | 테스트 199건의 네 전처리 조건과 초기 체크포인트 비교 |
| [Colab 노트북](Team9_Pretrained_Baseline_Colab.ipynb) | 사전학습 모델의 기준 성능 평가 |

## 저장된 어댑터와 보고서

학습 어댑터와 체크포인트는 각 실험의 `runs` 아래에 있습니다. 가중치와 일부 체크포인트 파일을 내려받으려면 Git LFS를 설치한 뒤 저장소에서 `git lfs pull`을 실행합니다. 어댑터는 `Qwen/Qwen2.5-0.5B-Instruct`에 연결해서 사용합니다.

| 자료 | 경로 |
|---|---|
| Data100 TextRank와 TextRank+MMR 어댑터 ZIP | [output/adapters](output/adapters) |
| 학습 및 평가 집계와 연구 보고서 | [output/project_review](output/project_review), [output/pdf](output/pdf) |
| 발표 자료 | [output/presentations](output/presentations) |
| 원문 근거 연결 Colab | [sbert_highlight_colab.ipynb](sbert_highlight_colab.ipynb) |

저장소에는 학습·평가 코드, 가중치, 집계 자료를 포함합니다. 원문, 정답 라벨, 학습용 문답과 사건별 생성 파일은 로컬의 승인된 데이터로 준비합니다.

## 로컬에서 재현하기

승인받은 AI Hub 판례 데이터와 팀의 전처리 번들을 로컬에 준비합니다. 파일 배치와 분할, 데이터 이용 조건은 [팀 가이드](data/TEAM_GUIDE.md)를 참고하세요. 학습 환경의 패키지 버전은 [학습 requirements](qlora_pre_textrank/requirements.txt)에서 확인할 수 있습니다.

```text
python qlora_pre_textrank/prepare.py
python qlora_textrank/train.py check
python qlora_textrank/train.py train --epochs 1
python qlora_mmr/prepare.py
python qlora_mmr/train.py train --epochs 1 --overlength error
```

가중 TextRank + MMR은 `qlora_pre_textrank/data`의 정제 원문을 사용합니다. 주문과 결론 단서를 우선 보존하고, Qwen 입력 2,304토큰을 넘는 문서에서 가중 TextRank 중요도와 MMR 중복 억제를 함께 적용합니다.

```text
python qlora_textrank_mmr/prepare.py --mmr-lambda 0.8
python qlora_textrank_mmr/train.py check --overlength error
python qlora_textrank_mmr/train.py train --epochs 1 --overlength error
```

`data2`의 10% 랜덤 문장 추출판은 `data2/sft115_10pct_cpt1.8_random_share/data`에 있는 채팅 형식 데이터를 바로 읽습니다. 학습 4,742건을 모두 사용하도록 그래디언트 누적 기본값을 2로 설정했습니다. 검증과 체크포인트 저장은 기본 300 업데이트마다 수행하며, 1 epoch 실행에서는 종료 시점을 포함해 8번 수행합니다.

```text
python qlora_random_10pct/train.py check --overlength error
python qlora_random_10pct/train.py train --epochs 1 --overlength error
```

`data2`의 10% 추출 전 입력은 `sft115_10pct_cpt1.8_share/data/{train,dev,test}.jsonl`의 전체 문장 목록에서 복원합니다. 원래 분할과 정답을 유지합니다. 전체 입력이 3,072토큰을 넘으면 학습 단계에서 원문의 앞뒤와 정답 요약을 보존하고 원문 가운데를 줄입니다. 누적과 검증 주기는 10% 랜덤 문장 추출판과 같습니다.

```text
python qlora_pre_textrank_10pct/prepare.py
python qlora_pre_textrank_10pct/train.py check --overlength head-tail
python qlora_pre_textrank_10pct/train.py train --epochs 1 --overlength head-tail
```

`data2`의 10% 가중 TextRank판은 `sft115_10pct_cpt1.8_share/data/*_messages.jsonl`을 바로 읽습니다. 그래디언트 누적과 검증 주기는 10% 랜덤 문장 추출판과 같습니다.

```text
python qlora_textrank_10pct/train.py check --overlength error
python qlora_textrank_10pct/train.py train --epochs 1 --overlength error
```

`data2`의 10% MMR판은 `qlora_pre_textrank_10pct/data`의 정제 원문을 사용합니다. 입력이 2,304토큰을 넘으면 주문과 결론 단서를 먼저 남기고, 문서의 TF-IDF 중심 벡터와의 유사도가 높으면서 이미 선택한 문장과 덜 겹치는 문장을 고릅니다. 정답과 분할은 복원판과 동일합니다. 원문 복원 결과가 없다면 먼저 `qlora_pre_textrank_10pct/prepare.py`를 실행합니다.

```text
python qlora_mmr_10pct/prepare.py --mmr-lambda 0.8
python qlora_mmr_10pct/train.py check --overlength error
python qlora_mmr_10pct/train.py train --epochs 1 --overlength error
```

`data2`의 10% 가중 TextRank + MMR판도 `qlora_pre_textrank_10pct/data`의 정제 원문을 사용합니다. 주문과 결론 단서를 우선 보존하고, 입력이 2,304토큰을 넘는 문서에서 가중 TextRank 중요도와 MMR 중복 억제를 함께 적용합니다.

```text
python qlora_textrank_mmr_10pct/prepare.py --mmr-lambda 0.8
python qlora_textrank_mmr_10pct/train.py check --overlength error
python qlora_textrank_mmr_10pct/train.py train --epochs 1 --overlength error
```

`data100` 전체 판례의 가중 TextRank판은 정제 원문과 정답 요약 분할을 그대로 사용합니다. 3,072토큰 중 800토큰을 정답에 확보하고, 입력이 2,272토큰을 넘으면 주문과 결론 단서를 우선한 뒤 가중 TextRank로 문장을 고릅니다. 그래디언트 누적 기본값은 4이며 2,250 업데이트마다 검증하고 체크포인트를 저장합니다.

```text
python qlora_textrank_100pct/prepare.py
python qlora_textrank_100pct/train.py check --overlength error
python qlora_textrank_100pct/train.py train --epochs 1 --overlength error
```

`data100`의 가중 TextRank + MMR판은 동일한 정제 원문에서 주문과 결론 단서를 먼저 보존하고, 입력이 2,272토큰을 넘는 문서에서 TextRank 중요도와 이미 선택된 문장과의 TF-IDF 유사도를 함께 고려합니다. 기본 MMR λ는 0.8입니다. 입력·정답 한도, 그래디언트 누적, 검증 주기는 `data100` 단독 TextRank판과 같습니다.

```text
python qlora_textrank_mmr_100pct/prepare.py --mmr-lambda 0.8
python qlora_textrank_mmr_100pct/train.py check --overlength error
python qlora_textrank_mmr_100pct/train.py train --epochs 1 --overlength error
```

## 기본 요약: 주문 직접 표시 + 판단 이유 생성

판결 요약의 기본 방식은 [evaluation/summarize.py](evaluation/summarize.py)입니다. 주문은 정제 원문에서 [규칙](evaluation/order_boundary.py)으로 잘라 그대로 보여 주고, 모델은 판단 이유만 씁니다. 주문 구간을 찾지 못하면 결론을 추측하지 않고 그 사실을 표시합니다. 같은 3-gram을 반복하는 이유는 표시하지 않습니다. 기본 어댑터는 `data100` TextRank이고 `--adapter textrank_mmr`도 쓸 수 있습니다.

```text
python evaluation/summarize.py --sample-n 24 --exclude output/outcome_reliability/sampling.json
python evaluation/summarize.py --ids 2022구합65598 2021노238
python evaluation/summarize.py --all
```

data100 test 4,771건 중 4,582건(96.0%)에서 주문을 찾습니다. 원문 대조 결과는 [검토 기록](evaluation/runs/summarize_textrank_test_n24_015c3ed0126d/review.md)에 있습니다.

사건별 원문·라벨·생성 결과와 모델 가중치는 이용 조건과 파일 크기를 고려해 로컬에서 관리합니다. 저장소의 비교 결과는 집계 점수입니다.
