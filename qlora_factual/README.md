# data100 요약 사실성 대비 학습

기존 data100 TextRank 또는 TextRank+MMR QLoRA를 초기 어댑터로 사용한다. 원천 판결문의 주문과 기존 요약에 같은 처분·지급액·벌금이 명시된 사례를 골라 원래 요약과 해당 표현 하나를 바꾼 요약을 짝짓는다. 두 응답에는 같은 판결문 입력을 사용한다. 사례별로 원천 주문 근거와 변경 전후 문구를 기록한다. 한 문구를 확인하는 검사로 요약 전체의 정확성이 보장되지는 않는다.

DPO는 원래 어댑터를 기준으로 원문과 맞는 요약의 로그확률이 오답보다 상대적으로 높아지도록 LoRA 파라미터를 업데이트한다. 기존 Qwen 체크포인트를 NF4로 로드하며 결과를 별도 어댑터 디렉터리에 저장한다. 개발셋의 DPO 손실로 저장할 epoch을 결정하고, 이후 테스트 쌍에서 두 답변의 우선순위를 비교한다.

## Windows PowerShell

저장소 루트에서 실행한다.

```powershell
$env:HF_HUB_OFFLINE = '1'
$python = '.runtime/qlora/Scripts/python.exe'
& $python -X utf8 -u -m qlora_factual.preference_data --variant textrank_mmr
& $python -X utf8 -u -m qlora_factual.train --variant textrank_mmr --epochs 1
```

단독 TextRank는 두 명령의 `--variant`를 모두 `textrank`로 바꾼다. `--limit-train`은 학습 쌍 수를 제한한다. 입력 데이터와 모델 준비가 끝난 환경에서 새 출력은 `qlora_factual/data` 및 `qlora_factual/runs` 아래에 저장된다.

## 저장된 DPO 어댑터에서 2 epoch 추가

```powershell
& $python -X utf8 -u -m qlora_factual.train --variant textrank_mmr --initial-run '<기존 DPO Run directory>' --epochs 2 --save-last
```

이전 실행의 저장된 어댑터로 시작하며 고정 DPO 참조와 데이터는 같은 것을 사용한다. 이전 파일럿은 옵티마이저 상태를 저장하지 않았으므로 새 옵티마이저를 사용한다. `--save-last`는 마지막 epoch의 가중치를 저장한다.

## 실제 요약 비교

```powershell
& $python -X utf8 -u -m qlora_factual.evaluate --run '<위 명령이 출력한 Run directory>' --n 12
```

기존 공통 64건과 대비 평가용 테스트 쌍에서 사용한 사건을 제외한 data100 테스트 사례의 요약을 두 어댑터로 새로 생성한다. 생성 조건과 입력은 동일하다. `comparison.jsonl`에는 주문, 출력, 규칙으로 찾은 검토 후보가 저장되며 직접 모순·근거 부족·결론 누락은 전체 원문을 대조해서 판정한다.

추가 학습 결과를 앞선 평가와 동일 조건에서 비교하려면 `--previous-evaluation '<이전 generations_n… 디렉터리>'`를 함께 지정한다. 직전 어댑터의 해시와 판결문 해시, 생성 설정이 일치하는지 확인한 뒤 앞선 출력을 재사용한다.

## 여러 요약 후보 중 선택

```powershell
& $python -X utf8 -u -m qlora_factual.rerank --evaluation '<generations_n… 디렉터리>' --summac-device cuda
```

평가 때 저장한 탐욕 디코딩 요약에 빔 탐색 4개와 샘플링 4개를 더한다. 기존 후보 선택 코드의 기본 교체 방식과 가중 점수 방식을 같은 후보에 적용한다. 선택 인덱스와 후보별 점수는 `per_document.jsonl`에 저장된다. 원문 근거 점수와 별도로 처분 방향, 금액과 범위 등 주문의 핵심 내용을 판결문에서 대조한다. `--label parent`를 지정하면 같은 평가의 직전 어댑터에 적용할 수 있다.
