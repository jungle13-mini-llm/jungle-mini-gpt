# selfcheck 개념 점검 질문 (과제 공식)

출처: `python tools/selfcheck.py --all` 출력 끝의 "[개념 점검]" (2026-12-07 실행). 코드를 보지 않고 설명할 수 있어야 하는 질문입니다. 아직 답을 적지 않았습니다.

## Day 1
- 사전 학습과 미세 튜닝은 각각 어떤 데이터로 무엇을 학습하는가?
- 레이블 없는 텍스트만으로 사전 학습할 수 있는 이유는 무엇인가?
- 인코더 기반 모델(BERT)과 디코더 기반 모델(GPT)은 무엇이 다른가?
- GPT는 다음 token 예측만 학습하는데 어떻게 긴 문장을 생성하는가?

## Day 2
- byte token과 BPE merge token의 차이는 무엇인가?
- 한글 한 글자가 3 byte인데 decode 후 원문이 복원되는 이유는 무엇인가?
- BPE 학습은 한 번 반복할 때 무엇을 고르고 어디에 기록하며, 언제 멈추는가?

## Day 3
- input과 target이 한 칸 차이인 이유는 무엇인가?
- stride를 max_length보다 작게 하면 샘플 수와 겹침이 어떻게 달라지는가?
- token embedding과 position embedding은 각각 무엇을 표현하는가?

## Day 4
- attention score의 (i, j)는 무엇을 뜻하는가?
- score를 sqrt(head_dim)으로 나누는 이유는 무엇인가?
- causal mask의 대각선을 가리면 안 되는 이유는 무엇인가?

## Day 5
- Day 4의 attention 함수를 head마다 반복 호출하지 않고 한 번에 쓸 수 있는 이유는 무엇인가?
- multi-head attention은 Q, K, V를 여러 head로 나누고 다시 합쳐 무엇을 얻으려 하는가?
- 미래 token을 바꿔도 과거 출력이 변하지 않는다는 검증은 무엇을 보장하는가?
- transpose 후 view 전에 contiguous()가 필요한 이유는 무엇인가?

## Day 6
- LayerNorm은 어떤 값들을 묶어 평균과 분산을 계산하며, 그 이유는 무엇인가?
- attention과 FeedForward 중 token 사이 정보를 섞는 모듈은 무엇인가?
- shortcut(residual) 연결에서 입력과 변환 결과가 같은 표현 크기를 가져야 하는 이유는 무엇인가?

## Day 7
- final_norm 출력과 out_head의 logits는 각각 무엇을 표현하는가?
- position index가 input과 같은 device에 있어야 하는 이유는 무엇인가?
- 학습 전 loss가 ln(vocab_size) 근처인 이유는 무엇인가?
- tiny-batch overfit이 확인하는 것과 확인하지 못하는 것은 무엇인가?

## Day 8
- 문장 분류에서 마지막 non-pad token을 사용하는 이유는 무엇인가?
- out_head를 분류용 Linear로 바꾼 뒤 일부 층만 학습하는 이유는 무엇인가?
- 사전 학습 loss와 감성 분류 loss의 목적은 어떻게 다른가?
