# 흐름 지도 — mini GPT (PyTorch)

> 상태: 실제 (Day 8 끝, 2026-12-07) — 화살표 1~11 모두 구현 · 검증됨 (전체 테스트 84개 통과)
> 사람이 작업 중에 읽는 문서 두 장 중 하나다. 왜 그렇게 정했는지는 질문 지도 `docs/question-maps/Q1-기본구현.md`에 있다.

## 바깥 지도
실제 LLM이 만들어져 쓰이기까지. 우리가 만드는 상자는 `[ ]` 안쪽, 나머지는 이번에 안 만든다.

```
웹 크롤 · 말뭉치 수집 → 정제 · 중복 제거 → [토크나이저 학습] → [사전 학습] → [미세 튜닝: 분류]  → 서빙 · API
 (안 만듦: NSMC 리뷰로 대신)  (안 만듦)        Day 2 BPE         Day 3~7          Day 8               (안 만듦)
                                              ↑ 한국어 token 비용 [깊게]   ↑ GPU 클러스터·분산 학습 (안 만듦)    ↑ 지시 튜닝·RLHF (안 만듦)
                                                                   [생성: greedy] Day 7 ── 실제 서빙은 KV cache·batching·sampling
 ↑ 데이터 오염(poisoning)              ↑ 학습 발산(loss NaN)·체크포인트 손실           ↑ 프롬프트 인젝션
```

`[깊게]`: 한국어 token 비용 (비용 렌즈, 2026-12-07 사람이 고름). 같은 내용에 token이 몇 개 드는지는 2 · 3번 화살표가 정한다. 답은 질문 지도 "실무 질문" 절.

## 한 장 그림
문장 하나가 들어와서 loss · 다음 token · 감성 라벨로 나갈 때까지. B=batch, T=문맥 길이, C=emb_dim, H=head 수, V=vocab 크기.

```
1. 원문 텍스트                 data/nsmc_lm_train.txt → str
 → 2. BPE 학습       Day 2     str → UTF-8 bytes → merges (vocab V개)
 → 3. encode         Day 2     str → token ID list[int]
 → 4. Dataset        Day 3     list[int] → (input, target) 각 (B, T), target은 한 칸 뒤
 → 5. Embedding      Day 7     (B, T) → tok_emb + pos_emb → (B, T, C)
 → 6. Block × N      Day 6     (B, T, C) → (B, T, C)   LayerNorm → attention → + shortcut → LayerNorm → FFN → + shortcut
     └ 7. MHA        Day 5     (B, T, C) → Q·K·V (B, H, T, C/H) → head 합치기 → (B, T, C)
         └ 8. attention Day 4  softmax(QKᵀ/√d + causal mask) · V,  가중치 (B, H, T, T)
 → 9. 출력           Day 7     final_norm → out_head → logits (B, T, V)
 → 10a. loss         Day 7     logits (B·T, V) vs target (B·T) → cross entropy 스칼라
 → 10b. 생성         Day 7     logits[:, -1, :] → argmax → 한 token 이어 붙이고 4·5로 되돌아감
 → 10c. 분류         Day 8     out_head 교체 → (B, T, 2) → 마지막 non-pad 위치 → (B, 2)
```

## 화살표마다
| # | 어디서 (파일 · 함수) | 데이터 모양 | 상태 변화 | 실패하면 | 결정 |
|---|---|---|---|---|---|
| 1 | `download_data.py` (제공) | str. Smoke 5,000자 · Light 100,000자 · Basic 1.5M자 | 없음 | 파일 없음 → 다시 실행 | |
| 2 | `bpe.py` `BPETokenizer.train` · `get_pair_counts` · `merge_pair` (Day 2) | bytes list[int] → pair 빈도 dict → 새 ID 260부터 | merges · vocab에 한 줄씩 추가. 빈도 동률이면 ID 작은 pair | 2회 이상 pair가 없으면 V 전에 멈춤 → 11번 검사에서 걸림 | `[알려줌]` 매 반복 전체 재계산 (Q1) |
| 3 | `bpe.py` `encode` · `decode` (제공, `merge_pair` 재사용) | str ↔ list[int]. ID 0~3 특수, 4~259 byte. encode는 merges를 학습 순서대로 다시 적용 | 없음 | byte를 하나씩 디코딩하면 한글이 깨짐 → 끝까지 펼친 뒤 한 번에 UTF-8 | `[깊게]` 언어별 token 수 |
| 4 | `dataset.py` `GPTDatasetV1.__init__` (Day 3) · `create_dataloader_v1` (제공) | 시작 위치 0, stride, 2·stride… 마다 input (T,) / target (T,) → DataLoader가 (B, T). 노트북은 stride = T. Smoke: 8,665 token → 샘플 270 → batch 67 | 없음 | 텍스트가 T+1 token보다 짧으면 샘플 0개. 끝부분 최대 stride개 token은 input에 못 들어감 | `[알려줌]` 끝부분 버림 (Q4) |
| 5 | `model.py` `GPTModel.forward` 앞부분 (Day 7) | (B, T) → tok_emb (B, T, C) + pos_emb(arange(T), 입력과 같은 device) (T, C) → 브로드캐스팅 더하기 → drop_emb. Smoke 파라미터 140,160개 | 없음 | T > context_length 또는 ID ≥ V → 인덱스 에러 | |
| 6 | `model.py` `TransformerBlock.forward` · `LayerNorm` · `FeedForward` (Day 6) | (B, T, C) 유지. x + drop(att(norm1(x))) → x + drop(ff(norm2(x))). LayerNorm은 단어마다 마지막 축 C개로 평균 · 분산. FFN은 단어마다 따로 C → 4C → GELU → C (Smoke 64 → 256 → 64) | 없음 | 정규화 축을 틀리면 shape는 맞고 값만 틀림 → 테스트로 잡음. shortcut을 빼도 shape는 맞음 → residual 테스트가 잡음 | `[알려줌]` pre-LN, 출력 정규화는 #9 final_norm (Q9) |
| 7 | `attention.py` `MultiHeadAttention.forward` (Day 5) | (B, T, C) → W_query · W_key · W_value → 마지막 축을 (H, D)로 나눔 (B, T, H, D) → head 축을 앞으로 (B, H, T, D) → 8번 한 번 호출 (mask는 buffer를 [:T, :T] 자르고 bool) → 역순으로 합침 (B, T, C) → out_proj | 없음 | C가 H로 안 나뉘면 모델을 만들 때 assert 에러. Smoke 64/4, Light 128/4, Basic 192/6. 곧바로 (B, H, T, D)로 view하면 shape는 맞고 한 단어가 두 단어로 쪼개져 섞임 | `[알려줌]` mask 끄면 None (Q7) |
| 8 | `attention_practice.py` `scaled_dot_product_attention` (Day 4) | Q·Kᵀ (…, T, T) → mask(True 칸을 -inf) → ÷√D → 마지막 축 softmax → (dropout은 가중합에만) · V. 마지막 두 축만 써서 (B, T, D) · (B, H, T, D) 둘 다 받음 | 없음 | mask가 빠지면 미래 token을 봄 → 학습 loss만 낮고 생성이 무너짐 `[예측]`. 대각선까지 가리면 첫 행이 NaN | `[알려줌]` NaN 방지 코드 없음 (Q6) |
| 9 | `model.py` `GPTModel.forward` 뒷부분 (Day 7) | trf_blocks → final_norm → out_head: (B, T, C) → (B, T, V). logits는 softmax 전 점수 | 없음 | final_norm을 빼면 테스트 `test_uses_all_blocks_and_final_norm`이 잡음 | |
| 10a | `train.py` `calc_loss_batch` (Day 7) · `train_model_simple` (제공) | logits.flatten(0, 1) (B·T, V) vs target.flatten() (B·T,) → cross entropy 스칼라 | zero_grad → backward → (clip) → optimizer.step으로 파라미터 갱신 | 초기 loss가 ln V(Smoke 5.70)에서 멀면 연결 오류 의심. 실측: 학습 전 5.87, 한 batch 100번 반복 0.08, Smoke 1 epoch(0.8초) train 4.34 · val 4.40 | |
| 10b | `model.py` `generate_text_simple` (Day 7) | (B, t) → 마지막 context_size만 잘라 넣음 → 마지막 위치 logits argmax (B, 1) → 이어 붙여 (B, t+1) | 전체 문장은 매 반복 한 칸씩 늘고, 모델이 보는 창은 context_size로 고정 | 자르지 않으면 t > context_length에서 5번 에러. eval을 안 하면 dropout이 켜져 같은 입력에도 결과가 달라짐. Smoke 1 epoch 생성은 글자 중간 byte 조각이 섞여 깨진 문자(�)로 보임 | `[알려줌]` eval은 부르는 쪽 (Q10) |
| 10c | `finetune.py` `prepare_for_classification` · `last_token_logits` (Day 8) | (B, T, 2) → 샘플마다 (pad 아닌 칸 수 − 1, 최소 0) 위치 → (B, 2). 리뷰는 context_length로 자르고 오른쪽을 pad(0)로 채움 | 전부 동결 → out_head를 Linear(C, 2)로 교체, 마지막 Block · final_norm · out_head만 학습. 교체 뒤에는 다음 단어 생성 불가 | `[:, -1, :]`를 쓰면 pad 위치를 읽음 → padding 길이에 따라 결과가 바뀜. 왼쪽 padding이면 틀린 위치를 읽음 | `[알려줌]` 위치 = pad 아닌 칸 수 − 1 (Q11) |
| 11 | `configs.py` `assert_vocab_match` (제공) | tokenizer 크기 vs 설정 vocab_size | 없음 | 다르면 즉시 에러 (5번 인덱스 에러를 미리 막음) | |

결정 칸: 사람이 "추천대로"로 넘긴 결정은 `[위임 Qn]`, AI가 정한 작동 원리는 `[알려줌]`. 단계 끝 explain-back은 표시가 붙은 화살표에서 고른다.

## 경로

### 경로 A: 사전 학습
1 → 2(또는 제공 vocab json 불러오기) → 11 → 3 → 4 → 5 → 6(7, 8) → 9 → 10a → 다시 4. 여기서만 파라미터가 바뀐다.

### 경로 B: 생성
문장 → 3 → 5 → 6 → 9 → 10b → 5로 되돌아감, max_new_tokens번. 같은 입력이면 항상 같은 출력(greedy).

### 경로 C: 감성 분류
NSMC jsonl → 3 → 오른쪽 padding → 5 → 6 → 9(교체된 head) → 10c → cross entropy(정답 0/1). 사전 학습한 가중치에서 시작한다.

### 경로 D: 에러
- vocab 불일치 → 11번에서 즉시 멈춤
- TODO가 남음 → 해당 Day 함수에서 `NotImplementedError`. 현재 Day 테스트부터 실행
- shape는 맞는데 값이 틀림 → 그 Day의 테스트(손계산 값과 비교)

## 실제 시스템 비교
기본 구현 범위에는 "묻기" 결정이 없었다(명세가 모두 정함). 그래서 `[깊게]` 항목인 토크나이저 vocab을 비교한다. 렌즈: 비용 — 같은 한국어 리뷰가 몇 token이 되나.

| 시스템 | 방식 | 결과 (렌즈: 한국어 token 수) | 그렇게 고른 이유 |
|---|---|---|---|
| 우리 Light | byte-level BPE, vocab 1,000, NSMC 한국어 10만 자로 학습 | 한국어 39자 → 21 token(글자당 0.54), 영어 76자 → 76 token (실측) | 과제 규모. 학습 데이터가 한국어뿐 |
| GPT-2 | byte-level BPE, vocab 50,257, 영어 위주 웹 텍스트 | 한국어는 merge가 적어 글자당 1 token을 넘을 것 `[예측]` | 영어 웹 텍스트에 맞춤. byte 단위라 어떤 글자도 `<unk>` 없음 |
| Llama 3 | byte-level BPE(tiktoken 계열), vocab 128,256, 다국어 데이터 포함 | vocab이 커서 GPT-2보다 한국어 token이 줄었을 것 `[예측]` | 다국어 효율. 대신 out_head · tok_emb가 vocab 크기만큼 커짐 |

우리 방식이 맞는 조건: 한 언어 · 한 도메인(영화 리뷰)만 다루고 모델이 작아서 vocab이 클수록 embedding 비용이 부담될 때. 바꿔야 하는 조건: 여러 언어나 처음 보는 도메인을 다뤄야 할 때 — vocab 1,000은 영어를 byte 하나씩으로 쪼개서 문맥 창 64칸을 금방 채운다.
확인 방법(`[예측]` 2건): 같은 리뷰를 각 토크나이저로 세면 되지만, 과제 규칙상 tiktoken 등 외부 토크나이저를 이 저장소에서 쓰지 않는다. 공개 토크나이저 시각화 페이지에서 같은 문장을 넣어 세는 것으로 대신할 수 있다.

## 이번 단계에서 바뀐 것
Day 8 (2026-12-07)
- 새 화살표: 없음. 10c `prepare_for_classification` · `last_token_logits` 구현. 경로 C(감성 분류)까지 처음부터 끝까지 돈다
- 바뀐 화살표: 10c에 위치 찾는 방법과 학습 범위를 적음. 실측 val 정확도 Smoke 50.8% · Light 59.9% (찍기 약 52%)
- 예정과 달라진 곳과 이유: 없음. 실제 시스템 비교표를 채움(토크나이저 vocab)

Day 7 (2026-12-07)
- 새 화살표: 없음. 5 · 9번 `GPTModel.forward`, 10a `calc_loss_batch`, 10b `generate_text_simple` 구현. 경로 A(사전 학습)와 B(생성)가 처음으로 끝까지 돈다
- 바뀐 화살표: 10a에 학습 전 · tiny-batch · Smoke 실측 loss, 10b에 "창은 고정, 문장은 늘어남"과 eval 책임을 적음
- 예정과 달라진 곳과 이유: 없음. 학습 전 loss 5.87은 예상 5.70 근처

Day 6 (2026-12-07)
- 새 화살표: 없음. 6번 `LayerNorm.forward` · `FeedForward.layers` · `TransformerBlock.forward` 구현
- 바뀐 화살표: 6번에 블록 안 두 경로의 순서와 FFN 크기를 적음
- 예정과 달라진 곳과 이유: 없음

Day 5 (2026-12-07)
- 새 화살표: 없음. 7번 `MultiHeadAttention.forward` 구현, 8번 함수를 head 전체에 한 번 호출
- 바뀐 화살표: 7번에 head 나누기 · 합치기 순서와 mask 변환을 적음
- 예정과 달라진 곳과 이유: 없음

Day 4 (2026-12-07)
- 새 화살표: 없음. 8번 `scaled_dot_product_attention` 구현
- 바뀐 화살표: 8번에 dropout 위치와 4차원 입력 지원을 적음. Day 5(7번)가 이 함수를 그대로 부른다
- 예정과 달라진 곳과 이유: 없음

Day 3 (2026-12-07)
- 새 화살표: 없음. 4번 `GPTDatasetV1.__init__` 슬라이딩 윈도 구현
- 바뀐 화살표: 4번에 노트북 설정(stride = T)과 Smoke 실측 샘플 수를 적음
- 예정과 달라진 곳과 이유: 없음

Day 2 (2026-12-07)
- 새 화살표: 없음. 2번 `get_pair_counts` · `merge_pair` · `train` 병합 루프 구현
- 바뀐 화살표: 3번에 `merge_pair` 재사용을 적음. encode가 학습 때와 같은 함수로 merge를 다시 적용한다
- 예정과 달라진 곳과 이유: 없음. 직접 학습한 Smoke(merge 40개) · Light(merge 740개) vocab이 제공 json과 같음
