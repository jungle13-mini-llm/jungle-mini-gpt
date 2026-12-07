# D1 설계 메모 — byte-level BPE (Day 2)

> 기록용 문서. 단계가 끝날 때 질문 지도의 답을 옮겨 쓴다. 작업 중에 사람이 읽는 문서는 질문 지도다.
> 질문 지도: `docs/question-maps/Q1-기본구현.md` Day 2 · 결정 기록: ADR-0001

## 1. 결론
`src/bpe.py`에 pair 빈도 세기(`get_pair_counts`), pair 병합(`merge_pair`), 학습 루프(`train`의 while 본문)를 채웠다. 학습은 매 반복 전체 빈도를 다시 세고, 가장 잦은 pair(동률이면 ID가 작은 쪽)를 새 ID로 등록한다. 직접 학습한 Smoke · Light vocab이 제공 json과 같다.

## 2. 읽은 요구 → 택한 구조
명세가 특수 token 위치(0~3), byte 위치(4~259), 새 ID 규칙(260부터, merges 순서 = ID 순서), 동률 규칙, 종료 조건, 겹침 규칙을 모두 정했다. 그래서 사람이 고를 질문은 없었고, 남은 것은 빈도를 어떻게 다시 세느냐(Q1)였다. TODO 틀이 약 7줄이고 Smoke · Light 규모가 작아서 매 반복 전체를 다시 세는 방식으로 정했다.

## 3. 핵심 작동 원리

**예측 질문**: `train("abababcab")`은 merge를 몇 번 하고, `encode` 결과는?

<details><summary>답</summary>

2번. (a, b) 4회 → 260, (260, 260) 2회 → 261. 병합은 왼쪽부터 겹치지 않게 하므로 [260, 260, 260, 103, 260] → [261, 260, 103, 260]. 남은 pair가 모두 1회라 멈춘다. 손계산과 실행 결과가 같았다.

</details>

**예측 질문**: 한글 "한"은 byte 3개인데, merge token을 decode할 때 왜 깨지지 않나?

<details><summary>답</summary>

merge token은 두 token의 bytes를 이어 붙인 값으로 저장된다. decode는 모든 token을 bytes로 펼쳐 이어 붙인 뒤 마지막에 한 번만 UTF-8로 해석하므로, 중간에 글자 경계가 잘려 있어도 최종 bytes는 원문과 같다.

</details>

## 4. 검토한 대안과 버린 이유
| 대안 | 얻는 것 | 버린 이유 |
|---|---|---|
| 바뀐 위치 주변 pair만 갱신 | 학습이 빨라짐 (Basic 규모에서 의미 있음) | TODO 틀 · 테스트가 전체 재계산을 전제. Smoke · Light는 1분 안쪽(Light 41.4초) |
| `collections.Counter` | 한 줄로 끝남 | 반환 타입을 docstring의 `dict`와 맞추려고 dict 직접 사용 |

## 5. 결정
| 질문 | 답 | 누가 (사람 / 위임 / AI) |
|---|---|---|
| Q1 빈도 재계산 방식 | 매 반복 전체 재계산 | AI |
| Q2 검증 방법 | 제공 Smoke json과 merges 비교 | AI |
| Q3 빈도 그릇 | dict 직접 | AI |

## 6. 보류 · 전제
- 보류: Basic vocab 학습 속도. Basic을 돌릴 때(Day 8 이후) 30~40분 `[예측]`이 실제로 문제면 Q1을 다시 연다
- 전제: 모델의 vocab_size가 tokenizer 크기와 같아야 한다. Day 7에서 `assert_vocab_match`로 확인
