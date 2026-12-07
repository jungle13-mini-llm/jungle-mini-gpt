# ADR-0001 BPE 학습은 매 반복 pair 빈도를 전체 다시 센다

- 상태: 채택 (2026-12-07)
- 누가: AI (알려주기 등급, 질문 지도 Q1)
- 결정: `BPETokenizer.train`의 while 본문에서 매 반복 `get_pair_counts(ids)`로 전체 빈도를 다시 센다
- 이유: TODO 틀과 테스트가 이 방식을 전제한다. Light(100,000자) 학습 41.4초로 충분하다
- 다시 볼 조건: Basic vocab 학습이 실제로 너무 느릴 때
- 근거: `docs/question-maps/Q1-기본구현.md` Q1, 흐름 지도 #2
