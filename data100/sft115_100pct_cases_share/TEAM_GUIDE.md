# 판례 원문과 요약 데이터

`data100`에 있는 AI Hub 115번의 판례 원천 ZIP과 라벨 ZIP을 사용했다. 사건번호·법원명·선고일을 정규화해 하나의 라벨이 확인된 판례만 포함했다. `Training`에서 학습과 검증을 나누고, `Validation`을 테스트로 사용했다. 학습과 검증은 같은 사건번호 또는 동일한 정답 요약을 함께 배정했다. 세 분할 간 사건번호, 정제 본문, 정답 요약의 정확한 중복을 검사했다.

## 파일

| 파일 | 용도 |
|---|---|
| `data/{train,dev,test}.jsonl` | `src` 정제 원문, `tgt` 정답 요약, `tgt_short` 한 문장 요약, 전체 문장과 선택 번호, 사건 정보 |
| `data/{train,dev,test}_messages.jsonl` | Qwen용 `id`, `messages` 형식. `system`은 요약 규칙, `user`는 원문과 요청, `assistant`는 정답 요약 |
| `data/stats.json` | 분할별 건수, 제외 건수, 분야, 토큰 추정치 |
| `data/manifest.json`, `SHA256SUMS` | 분할 및 파일 무결성 확인 |

같은 사건번호가 여러 판례에 쓰인 경우 `id`에 판례 일련번호를 붙였다. 원래 사건번호는 `case_no`에 유지했다. 법원과 선고일은 `court`와 `decision_date`에 있다.

본문은 기존 데이터의 정제 규칙으로 처리했다. `sentences`와 `src`에 정제 후 남은 모든 문장을 담았으며, 이후 TextRank·MMR 등을 적용할 수 있다. 길이 관련 필드는 기존 데이터의 글자 수 기반 추정식을 사용했다. Qwen의 3,072토큰 학습 설정을 사용할 때는 실제 토크나이저로 길이를 검사하고 긴 입력의 처리 방식을 정한다.

## 다시 만들기

```powershell
& "C:\Users\K\Desktop\nlp_pro\.runtime\qlora\Scripts\python.exe" -X utf8 -u "C:\Users\K\Desktop\nlp_pro\data100\prepare_cases.py"
```
