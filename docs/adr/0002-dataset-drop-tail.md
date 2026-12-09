# ADR-0002 Dataset은 윈도에 다 안 들어가는 끝부분 token을 버린다

- 상태: 채택 (2026-12-07)
- 누가: AI (알려주기 등급, 질문 지도 Q4)
- 결정: `GPTDatasetV1`은 시작 + max_length 위치의 target token이 있는 윈도만 만든다. 남는 끝부분은 패딩하지 않고 버린다
- 이유: 명세 문장("마지막 시작 위치에서도 시작 + max_length 위치의 token이 있어야")과 테스트가 이 방식이다. 버리는 token은 최대 stride개라 사전 학습 텍스트(수천~수만 token)에서 무시할 만하다
- 다시 볼 조건: 텍스트가 짧아 샘플이 0개가 될 때
- 근거: `docs/question-maps/Q1-기본구현.md` Q4, 흐름 지도 #4
