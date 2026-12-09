# D4 설계 메모 — causal multi-head attention (Day 5)

> 기록용 문서. 단계가 끝날 때 질문 지도의 답을 옮겨 쓴다. 작업 중에 사람이 읽는 문서는 질문 지도다.
> 질문 지도: `docs/question-maps/Q1-기본구현.md` Day 5 · 결정 기록: 없음 (명세가 정했고, 남은 Q7 · Q8은 작은 처리)

## 1. 결론
`src/attention.py`의 `MultiHeadAttention.forward`를 채웠다. Q · K · V를 만든 뒤 단어마다 숫자를 head 수만큼 잘라 head 축을 앞으로 옮기고, Day 4 함수를 한 번 불러 모든 head를 동시에 계산한 뒤, 역순으로 합쳐 out_proj를 거친다.

## 2. 읽은 요구 → 택한 구조
명세가 head 분리 순서("마지막 축을 (H, D)로 나눈 뒤 head 축을 앞으로"), mask 처리(`self.mask.bool()[:T, :T]`), dropout 전달, 반환값을 정했다. Day 4 함수가 마지막 두 축만 쓰도록 만들어져 있어서 head 축이 붙은 4차원 입력을 그대로 넣을 수 있다. 남은 것은 mask를 끌 때 넘길 값(Q7: None)과 합칠 때 쓰는 방식(Q8: contiguous().view)이었다.

## 3. 핵심 작동 원리

**예측 질문**: 단어 2개 [1..6] · [7..12], head 2개면 head 1은 무엇을 받나? 곧바로 (B, H, T, D)로 view하면?

<details><summary>답</summary>

올바르면 head 1은 0번 단어의 [4, 5, 6]과 1번 단어의 [10, 11, 12]를 받는다. 곧바로 view하면 head 0이 [1, 2, 3] · [4, 5, 6]을 받아 0번 단어 하나를 두 단어처럼 다루고 1번 단어를 못 본다. shape는 같아서 에러가 나지 않는다. 손계산 세 문항 모두 맞음.

</details>

## 4. 검토한 대안과 버린 이유
| 대안 | 얻는 것 | 버린 이유 |
|---|---|---|
| head마다 Day 4 함수를 반복 호출 | 코드가 직관적 | 같은 계산을 H번 나눠 함. 4차원 입력 한 번이면 됨 |
| 합칠 때 `reshape` | contiguous 호출이 없어 한 단계 짧음 | 교재 · docstring이 contiguous().view를 설명하고 selfcheck 질문도 그 이유를 묻는다 |

## 5. 결정
| 질문 | 답 | 누가 (사람 / 위임 / AI) |
|---|---|---|
| Q7 mask 끌 때 | None | AI |
| Q8 합치기 | contiguous().view | AI |

## 6. 보류 · 전제
- 전제: Day 6 `TransformerBlock`이 이 모듈을 d_in = d_out = emb_dim으로 만든다. Day 6에서 확인
