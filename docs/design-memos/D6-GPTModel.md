# D6 설계 메모 — GPTModel · loss · greedy 생성 (Day 7)

> 기록용 문서. 단계가 끝날 때 질문 지도의 답을 옮겨 쓴다. 작업 중에 사람이 읽는 문서는 질문 지도다.
> 질문 지도: `docs/question-maps/Q1-기본구현.md` Day 7 · 결정 기록: 없음 (명세가 교재와 같은 구조를 지정)

## 1. 결론
`GPTModel.forward`(token · 위치 embedding → 블록들 → final_norm → out_head), `calc_loss_batch`(펼쳐서 cross entropy), `generate_text_simple`(마지막 창만 넣고 최고 점수 token을 이어 붙이기)을 채웠다. 사전 학습 경로와 생성 경로가 처음으로 끝까지 돈다.

## 2. 읽은 요구 → 택한 구조
명세가 forward 순서, 위치 index를 입력과 같은 device에 만들 것, loss를 (B·T, V) · (B·T)로 펼칠 것, 생성 4단계를 정했다. 남은 것은 생성 중 eval 전환을 누가 하느냐(Q10: 부르는 쪽)뿐이었다.

## 3. 핵심 작동 원리

**예측 질문**: 창 4, 문장 [5, 6, 7, 8, 9, 10]이면 모델에 넣는 것은? 길이 4에서 5개를 만들면 최종 길이는?

<details><summary>답</summary>

뒤쪽 4개 [7, 8, 9, 10]. 다음 단어는 가장 최근 단어들에 달려 있어서 뒤를 남긴다. 최종 길이는 9 — 창(모델이 한 번에 보는 크기)은 4로 고정이지만, 쌓이는 문장은 매번 한 칸씩 늘어난다. 손계산에서 앞쪽 [5, 6, 7, 8]로 답했고, 창 크기와 문장 길이를 같은 것으로 봤다.

</details>

**예측 질문**: 학습 전 모델이 300개 단어에 같은 확률을 주면 정답 확률은? loss는?

<details><summary>답</summary>

1/300(약 0.33%). loss는 정답 확률이 작을수록 커지는 벌점이고, 1/300일 때 약 5.70이다. 실측 학습 전 loss 5.87로 근처라서 초기 loss 크기는 예상 범위다. 다만 logits와 target을 축 순서를 틀리게 펼쳐도 ln V 근처가 나오므로(5.794), 짝짓기가 맞다는 근거는 `test_matches_manual_cross_entropy`다. 손계산에서 답하지 못함.

</details>

## 4. 검토한 대안과 버린 이유
| 대안 | 얻는 것 | 버린 이유 |
|---|---|---|
| 생성 함수 안에서 model.eval() | 부르는 쪽이 잊어도 안전 | 교재 · 테스트가 부르는 쪽에서 eval. 함수가 모드를 몰래 바꾸면 학습 중 호출 뒤 train 모드 복귀를 놓치기 쉬움 |
| logits에 softmax 후 loss | 확률을 눈으로 볼 수 있음 | cross_entropy가 안에서 softmax를 함. 두 번 하면 loss가 틀림 |

## 5. 결정
| 질문 | 답 | 누가 (사람 / 위임 / AI) |
|---|---|---|
| Q10 생성 중 eval | 부르는 쪽 | AI |

## 6. 보류 · 전제
- 측정: 학습 전 loss 5.87(train) · 5.83(val), 한 batch 100번 반복 5.88 → 0.08, Smoke 1 epoch 0.8초 train 5.87 → 4.34 · val 5.82 → 4.40
- 보류: Smoke 1 epoch 생성 결과는 깨진 문자(�)가 섞인다. byte 조각 token을 이어 붙여 UTF-8로 완성되지 않은 것으로 보인다 `[예측]`. Light 학습(Day 8)에서 다시 본다
