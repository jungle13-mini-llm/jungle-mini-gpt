# D5 설계 메모 — LayerNorm · FeedForward · TransformerBlock (Day 6)

> 기록용 문서. 단계가 끝날 때 질문 지도의 답을 옮겨 쓴다. 작업 중에 사람이 읽는 문서는 질문 지도다.
> 질문 지도: `docs/question-maps/Q1-기본구현.md` Day 6 · 결정 기록: 없음 (명세가 교재와 같은 구조를 지정)

## 1. 결론
`src/model.py`의 `LayerNorm.forward`, `FeedForward.layers`, `TransformerBlock.forward`를 채웠다. 블록은 "정규화 → attention → 원래 값 더하기", "정규화 → FeedForward → 원래 값 더하기"를 차례로 한다(pre-LN + shortcut).

## 2. 읽은 요구 → 택한 구조
명세가 "교재와 다른 점 없음"이라 하고 블록 forward 순서를 코드로 줬다. docstring이 LayerNorm의 축(마지막 축)과 분산 방식(unbiased=False), FFN 크기(4배)를 정했다. 남은 질문은 pre-LN에서 블록 출력의 정규화를 어디서 하느냐(Q9: Day 7의 final_norm)뿐이었다.

## 3. 핵심 작동 원리

**예측 질문**: [10, 30]과 [0, 4]를 정규화하면?

<details><summary>답</summary>

둘 다 [−1, 1]. 평균을 빼고 평균에서 떨어진 거리로 나누므로 크기는 사라지고 "어느 쪽이 얼마나 큰가"만 남는다. 손계산에서 [0, 4]를 [−0.2, 0.2]로 답했다 — 평균 2를 빼면 [−2, 2], 거리 2로 나누면 [−1, 1].

</details>

**예측 질문**: 입력 [1, 2], 경로 출력 [0.5, −0.5]면 블록 출력은?

<details><summary>답</summary>

[1.5, 1.5]. shortcut은 경로 결과에 입력을 그대로 더한다. 경로가 [0, 0]이면 입력 [1, 2]가 그대로 나온다. 경로가 아무것도 못 배운 초기에도 신호와 gradient가 지름길로 지나간다. 손계산에서 답하지 못함.

</details>

## 4. 검토한 대안과 버린 이유
| 대안 | 얻는 것 | 버린 이유 |
|---|---|---|
| post-LN (더한 뒤 정규화, 원 Transformer) | 블록 출력이 항상 정규화됨 | 명세 · 교재가 pre-LN. 깊게 쌓을 때 학습이 덜 안정적이라고 알려짐 `[예측]` |
| `nn.LayerNorm` 사용 | 한 줄 | 직접 구현이 과제. 테스트가 nn.LayerNorm과 수치를 비교 |

## 5. 결정
| 질문 | 답 | 누가 (사람 / 위임 / AI) |
|---|---|---|
| Q9 블록 출력 정규화 | final_norm (Day 7) | AI |

## 6. 보류 · 전제
- 전제: Day 7 `GPTModel.forward`가 블록 뒤에 `final_norm`을 반드시 거친다 (테스트 `test_uses_all_blocks_and_final_norm`)
