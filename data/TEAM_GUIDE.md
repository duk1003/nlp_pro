# 팀원용 안내: 판결문 요약 학습 데이터 (sft115_3pct_cpt1.8)

이 묶음이면 바로 학습을 시작할 수 있습니다. 원본 데이터(AI Hub)는 없어도 됩니다.

## 1. 먼저 읽을 것

| 파일 | 내용 |
|---|---|
| `TEAM_GUIDE.md` (이 문서) | 무엇을 쓰고, 학습할 때 무엇을 맞출지 |
| `data/README.md` | 데이터 카드: 만든 방법, 통계, 실제 토큰 길이 확인 결과, 체크섬 |
| `data/README_base.md` | 추출 방법, 필드 설명, 알려진 한계 (기존판 기준이지만 방법과 필드는 같음) |

## 2. 묶음 구성

```
data/
  train_messages.jsonl  1,424건   ← 학습
  dev_messages.jsonl      158건   ← checkpoint 선택
  test_messages.jsonl     199건   ← 최종 평가 전용 (학습·선택에 쓰지 말 것)
  train.jsonl / dev.jsonl / test.jsonl   전체 정보 (src, tgt, 원문 문장, 선택 결과)
  length_check.json     실제 KoBART·Qwen 토크나이저 길이 점검 결과
  support_check.jsonl / support_check_summary.json   정답이 src로 뒷받침되는지 점검 결과
  stats.json            생성 시 통계
code/                   전처리·점검 스크립트 (다시 만들 때만 필요, 원본 데이터 필요)
colab/check_lengths_colab.ipynb   길이 점검 노트북
```

## 3. 모델별로 쓰는 필드

| 모델 | 입력 | 정답 |
|---|---|---|
| **Qwen2.5-0.5B (QLoRA)** | `*_messages.jsonl`의 `messages` (system, user, assistant) | assistant 부분 (loss는 여기에만) |
| **KoBART** (`gogamza/kobart-base-v2`) | `*.jsonl`의 `src` | `*.jsonl`의 `tgt` |

두 모델은 **같은 src**를 봅니다. Qwen의 user 메시지 `[원문]` 아래 텍스트가 `src`와 같습니다. KoBART에는 지시문 없이 `src`만 넣습니다.

## 4. 학습·생성 설정에서 꼭 맞출 것

1. **생성 길이**
   - Qwen은 `max_new_tokens` **768 이상**으로 둡니다. 기존 노트북 기본값 256이면 train 정답의 61%가 잘립니다.
   - KoBART는 생성 최대 길이 **512 이상**으로 둡니다. 정답 최대가 490토큰입니다.
2. **입력 길이**
   - KoBART 입력은 최대 999토큰이라 1,024 안에 들어갑니다. `max_length=1024`로 두면 잘리지 않습니다.
   - Qwen 전체 시퀀스는 최대 2,149토큰이라 `MAX_SEQ_LENGTH=3072` 안에 들어갑니다.
3. **같은 디코딩 설정**: greedy 또는 beam 수, 반복 억제, 길이 패널티를 모든 조건에서 같게 둡니다.
4. **분할 지키기**: checkpoint는 dev로만 고르고, test는 마지막에 한 번만 평가합니다.
5. **Qwen 노트북(`Qwen2_5_0_5B_QLoRA_SFT_Colab.ipynb`)은 그대로 못 씁니다.**
   - 노트북은 다른 번들 ZIP(해시 고정)과 그 안의 `train.py`를 씁니다.
   - 데이터 경로를 이 묶음으로 바꾸고, `messages` 형식을 읽도록 `train.py`를 맞춰야 합니다.
   - 번들 해시 검사(`EXPECTED_BUNDLE_SHA256`)도 끄거나 바꿔야 합니다.

## 5. 실험 계획 (2 × 2)

| | 발췌형 정답 (현재 `tgt`) | LLM 추상형 정답 (같은 src로 생성 예정) |
|---|---|---|
| KoBART | ① | ② |
| Qwen QLoRA | ③ | ④ |

- 지금 묶음으로는 **①과 ③**을 바로 학습할 수 있습니다. ②와 ④용 정답은 아직 만들지 않았습니다.
- 평가는 정답과 무관한 지표를 중심으로 합니다.
  - 사실성: 요약 문장이 src로 뒷받침되는가
  - 결론 정확도: 주문과 맞는가
  - 추상성: 원문에 없는 새 n-gram 비율
- ROUGE와 BERTScore는 참고용으로 같이 봅니다.
- 비용도 같이 기록합니다: 학습 시간, 최대 VRAM, 학습 파라미터 수, 추론 속도.

## 6. 알고 써야 할 데이터 특성

- **정답 요약은 발췌형입니다.** 정답 문장의 약 97%가 판결문 문장과 일치합니다.
- **src에 정답 근거가 없는 경우가 있습니다.** 정답 문장 중 src에 근거가 있는 비율은 train 74%, test 70%입니다. 원문을 줄이면서 잘려 나간 부분이 있기 때문입니다. 정답의 절반 이상이 src에 없는 train 문서가 325건이고, 이 정보는 `support_check.jsonl`에 있습니다.
- **`…`와 `(이하 생략)`은 원문에 없는 표시입니다.** 전처리가 넣었습니다. 생성 결과에 나오면 그 때문입니다.
- **분야 라벨(`category`)은 라벨 폴더 기준입니다.** 사건 종류와 다를 수 있습니다.
- **규모가 작습니다.** test 199건이라 조건 간 차이가 작으면 우연일 수 있습니다. 시드를 반복하거나 부트스트랩 신뢰구간을 같이 보고하세요.

## 7. 이용 조건

원본은 AI Hub「115. 법률-규정 텍스트 분석 데이터_고도화_상황에 따른 판례 데이터」입니다. 이 묶음은 원본에서 파생된 데이터라 AI Hub 이용 약관을 따릅니다. 팀 밖으로 재배포하지 말고, 각자 AI Hub 이용 승인을 받았는지 확인하세요.

## 8. 무결성 확인

```bash
cd data && sha256sum -c ../SHA256SUMS
```
