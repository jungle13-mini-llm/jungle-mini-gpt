# D2 설계 메모 — Next-token Dataset (Day 3)

> 기록용 문서. 단계가 끝날 때 질문 지도의 답을 옮겨 쓴다. 작업 중에 사람이 읽는 문서는 질문 지도다.
> 질문 지도: `docs/question-maps/Q1-기본구현.md` Day 3 · 결정 기록: ADR-0002

## 1. 결론
`src/dataset.py`의 `GPTDatasetV1.__init__`에 슬라이딩 윈도 루프를 채웠다. 시작 위치를 0부터 stride씩 옮기며 input은 `[s, s+T)`, target은 한 칸 민 `[s+1, s+T+1)`로 자른다. target 마지막 token이 없는 윈도는 만들지 않는다.

## 2. 읽은 요구 → 택한 구조
명세가 "target은 input을 한 칸 뒤로 민 것", "시작 위치는 0부터 stride 간격", "마지막 시작 위치에서도 시작 + max_length 위치의 token이 있어야"를 정했다. 그래서 루프 범위는 `range(0, len - T, stride)`로 정해졌고, 남은 질문은 끝부분 처리(Q4: 버림)와 stride 값(Q5: 노트북이 stride = T로 정함)뿐이었다.

## 3. 핵심 작동 원리

**예측 질문**: 0~19 token 20개, T=4, stride=4면 input에 한 번도 안 들어가는 token은?

<details><summary>답</summary>

16, 17, 18, 19 (4개 = stride개). 마지막 시작 위치는 12이고, 16은 그 샘플의 target에만 나온다. 다음 시작 16은 target에 20번 token이 필요해서 만들어지지 않는다. 손계산에서는 16을 빠뜨렸다.

</details>

**예측 질문**: 샘플 하나는 정답을 몇 개 주나?

<details><summary>답</summary>

T개. 위치 i의 input은 0..i까지의 token이고 정답은 i+1번 token이다. 그래서 Day 7 loss는 (B·T)개의 다음 token 예측을 한꺼번에 평균 낸다.

</details>

## 4. 검토한 대안과 버린 이유
| 대안 | 얻는 것 | 버린 이유 |
|---|---|---|
| 끝부분을 `<pad>`로 채워 윈도 하나 더 만들기 | token을 하나도 안 버림 | pad 위치를 loss에서 빼는 처리가 더 필요. 명세 · 테스트와 다름 |

## 5. 결정
| 질문 | 답 | 누가 (사람 / 위임 / AI) |
|---|---|---|
| Q4 끝부분 처리 | 버림 | AI |
| Q5 stride | 노트북 값(stride = T) | AI (노트북 따름) |

## 6. 보류 · 전제
- 전제: input ID는 모두 vocab_size 미만이어야 Day 7 embedding(#5)이 인덱스 에러 없이 동작한다. Day 7에서 확인
