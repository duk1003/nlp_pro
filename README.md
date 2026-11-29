# 한국어 판결문 요약 실험

Qwen2.5-0.5B-Instruct를 QLoRA로 학습하고, 원문 입력·가중 TextRank·무작위 문장 추출·MMR을 비교한 프로젝트입니다.

| 경로 | 내용 |
|---|---|
| [data/code](data/code) | 판결문 정제, 데이터 구성, 토큰 길이와 원문 근거 확인 |
| [qlora_pre_textrank](qlora_pre_textrank), [qlora_textrank](qlora_textrank), [qlora_random](qlora_random), [qlora_mmr](qlora_mmr) | 전처리별 QLoRA 실행 코드 |
| [evaluation](evaluation) | ROUGE, BERTScore, 한국어 SummaC-ZS와 모델 비교 |
| [집계 평가 결과](evaluation/runs/qlora_preprocessing_test_n199_a6ab8cfbbbf0/comparison.json) | 테스트 199건의 네 전처리 조건과 초기 체크포인트 비교 |
| [Colab 노트북](Team9_Pretrained_Baseline_Colab.ipynb) | 사전학습 모델의 기준 성능 평가 |

## 로컬에서 재현하기

승인받은 AI Hub 판례 데이터와 팀의 전처리 번들을 로컬에 준비합니다. 파일 배치와 분할, 데이터 이용 조건은 [팀 가이드](data/TEAM_GUIDE.md)를 참고하세요. 학습 환경의 패키지 버전은 [학습 requirements](qlora_pre_textrank/requirements.txt)에서 확인할 수 있습니다.

```text
python qlora_pre_textrank/prepare.py
python qlora_textrank/train.py check
python qlora_textrank/train.py train --epochs 1
python qlora_mmr/prepare.py
python qlora_mmr/train.py train --epochs 1 --overlength error
```

사건별 원문·라벨·생성 결과와 모델 가중치는 이용 조건과 파일 크기를 고려해 로컬에서 관리합니다. 저장소의 비교 결과는 집계 점수입니다.
