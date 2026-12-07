# D3 설계 메모 — scaled dot-product attention (Day 4)

> 기록용 문서. 단계가 끝날 때 질문 지도의 답을 옮겨 쓴다. 작업 중에 사람이 읽는 문서는 질문 지도다.
> 질문 지도: `docs/question-maps/Q1-기본구현.md` Day 4 · 결정 기록: ADR-0003

## 1. 결론
`src/attention_practice.py`의 `scaled_dot_product_attention`을 채웠다. 점수(Q·Kᵀ) → 미래 칸 -inf → √D로 나눔 → 마지막 축 softmax → value 가중합 순서다. 마지막 두 축만 쓰므로 Day 5가 head 축이 붙은 4차원 입력을 그대로 넣을 수 있다.

## 2. 읽은 요구 → 택한 구조
명세가 계산 순서, 반환값 (context_vec, attn_weights), mask 의미(True = 가림), dropout 위치(가중합에만, 반환 weight는 dropout 전)를 정했다. 남은 것은 전부 가려진 행의 NaN 처리(Q6)뿐이었고, causal mask는 대각선을 남기므로 처리하지 않기로 했다.

## 3. 핵심 작동 원리

**예측 질문**: token 3개 [1,0] · [0,1] · [1,1], causal mask. 1번 token은 0번과 자기 자신에게 몫을 어떻게 나누나?

<details><summary>답</summary>

점수는 0번과 0점, 자기 자신과 1점이다. 점수가 높은 쪽이 몫을 더 가져가서 33% : 67%다. √D로 나누지 않았다면 27% : 73%로 더 쏠린다. 손계산 때 50%로 답했다 — 점수가 다르면 몫도 다르다.

</details>

**예측 질문**: 2번 token의 숫자를 바꾸면 0번 · 1번 token의 결과는 바뀌나?

<details><summary>답</summary>

안 바뀐다. causal mask가 0번 · 1번 행에서 2번 칸을 가려 몫이 0이므로, 2번 숫자가 무엇이든 섞이지 않는다 (테스트 `test_changing_future_does_not_change_past`).

</details>

## 4. 검토한 대안과 버린 이유
| 대안 | 얻는 것 | 버린 이유 |
|---|---|---|
| `torch.nn.functional.scaled_dot_product_attention` | 빠르고 메모리 효율적 | 계산 원리를 직접 구현하는 과제. 반환 weight도 없음 |
| 전부 가려진 행을 0으로 바꾸는 처리 | 어떤 mask에도 NaN 없음 | causal mask에서는 생기지 않음. 쓰이지 않는 코드 |

## 5. 결정
| 질문 | 답 | 누가 (사람 / 위임 / AI) |
|---|---|---|
| Q6 NaN 처리 | 하지 않음 | AI |

## 6. 보류 · 전제
- 전제: Day 5 `MultiHeadAttention`의 mask buffer는 0/1 실수 행렬이다. 이 함수는 bool mask를 받으므로 Day 5에서 `.bool()`로 바꾸고 현재 길이 T만큼 잘라 넘겨야 한다
