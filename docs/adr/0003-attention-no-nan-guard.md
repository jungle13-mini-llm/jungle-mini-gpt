# ADR-0003 attention은 전부 가려진 행(NaN)을 따로 막지 않는다

- 상태: 채택 (2026-12-07)
- 누가: AI (알려주기 등급, 질문 지도 Q6)
- 결정: `scaled_dot_product_attention`은 mask의 True 칸을 -inf로 채운 뒤 바로 softmax한다. 한 행이 전부 가려진 경우를 위한 처리는 넣지 않는다
- 이유: causal mask는 대각선을 가리지 않아 어느 행이든 최소 1칸이 남는다. 테스트 `test_first_token_sees_only_itself`가 이를 확인한다
- 다시 볼 조건: padding mask처럼 한 행이 전부 가려질 수 있는 mask를 넘기게 될 때 (Day 8 분류는 attention mask 대신 마지막 non-pad 위치를 고르므로 해당 없음)
- 근거: `docs/question-maps/Q1-기본구현.md` Q6, 흐름 지도 #8
