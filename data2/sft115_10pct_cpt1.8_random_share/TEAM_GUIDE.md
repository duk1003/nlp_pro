# 팀원용 안내: 판결문 요약 데이터 10% — 무작위 추출 비교판

데이터 이름: `sft115_10pct_cpt1.8_random` (train 4,742 / dev 528 / test 664). 원본 AI Hub 데이터 없이 바로 학습할 수 있습니다.

**비교 실험용입니다.** 기본판(가중 TextRank)과 문서, 분할, 정답, 예산, 결론 보존 규칙이 같고, 긴 문서에서 나머지 문장을 무작위로 고른 것만 다릅니다.

## 무엇을 쓰나

| 모델 | 입력 | 정답 |
|---|---|---|
| KoBART (`gogamza/kobart-base-v2`) | `data/*.jsonl`의 `src` | `tgt` |
| Qwen2.5-0.5B (QLoRA) | `data/*_messages.jsonl`의 `messages` | assistant 부분 (loss는 여기에만) |

두 모델은 같은 src를 봅니다. 통계와 주의점은 `data/README.md`에 있습니다.

## 전체 레코드(`data/*.jsonl`)의 주요 필드

| 필드 | 뜻 |
|---|---|
| `id`, `kind`, `category` | 사건번호, 판례/심결례, 분야(라벨 기준) |
| `src` / `tgt` / `tgt_short` | 모델 입력 / 정답 요약 / 한 문장 결론 |
| `sentences`, `selected` | 줄이기 전 문장 전체, src에 넣은 문장 번호 (근거 표시 단계용) |
| `trimmed`, `order_cut` | 줄였는지, 주문을 일부만 넣었는지 |
| `n_tokens_*`, `n_sft_tokens` | 글자 수 추정치. 실측은 `length_check.json` |

## 맞출 설정

- 생성 길이: KoBART 512 이상, Qwen 768 이상.
- 입력 길이: KoBART 최대 998(한계 1,024), Qwen 최대 2,202(한계 3,072). 잘리는 문서는 없습니다.
- checkpoint와 생성 설정은 dev로만 고르고, test는 마지막에 한 번 평가합니다.
- 평가는 `code/summ_metrics.py`를 공용으로 씁니다. 공백 단위 ROUGE라 다른 논문 수치와 비교할 수 없습니다.

## KoBART 노트북 (`colab/KoBART_finetune_sft115_Colab.ipynb`)

1. 설정 셀에서 `DATA_TAG = "sft115_10pct_cpt1.8_random"`로 바꿉니다.
2. 처음에는 `SMOKE_TEST = True`로 끝까지 돌려 확인합니다.
3. 데이터 셀에서 **이 ZIP 파일**을 그대로 업로드합니다.
4. 생성 설정을 정하기 전에는 `RUN_TEST = False`로 두세요.

기존 Qwen 노트북은 다른 번들을 쓰므로 데이터 경로, 입력 형식, 해시 검사를 고쳐야 합니다. 이 묶음에는 들어 있지 않습니다.

## 알아 둘 점

- **3% 결과와 바로 비교하지 마세요.** test가 다릅니다(겹치는 문서 29건). 3%로 학습한 모델도 이 test에서 다시 평가해야 합니다.
- 정답 문장 중 src에 근거가 있는 비율은 train 68%, test 63%입니다(글자 2-gram 80% 이상이라는 느슨한 기준).
- 정답은 발췌형에 가까워 모델이 베끼기를 배웁니다.
- `…`와 `(이하 생략)`은 전처리가 넣은 표시입니다.
- AI Hub 파생 데이터라 팀 밖으로 공유하지 말고, 각자 이용 승인을 확인하세요.

## 무결성 확인

```bash
cd data && sha256sum -c ../SHA256SUMS
```
