# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | 4팀 | 강민구, 이예준, 권창현 | Day마다 흐름 지도로 그날 부품의 자리를 먼저 잡고, 구현 전에 작은 입력으로 손계산, 구현 후 확인 질문 1개로 원리를 설명했습니다. TODO 본문은 AI(Claude Code)가 작성했고 사람은 손계산 · 확인 질문 · 테스트와 실행 결과 대조로 검증했습니다(6절). 커밋은 `dev` 브랜치에 Day 단위로 남겼습니다 |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

- **text → token**: 문장을 UTF-8 byte로 쪼개고(ID 4~259), 학습한 merge를 학습 순서대로 다시 적용해 token ID 목록으로 만듭니다. 어떤 글로 vocab을 학습했느냐가 token 수를 정합니다. 한국어 리뷰로 학습한 Light vocab에서 한국어 39자는 21 token, 영어 76자는 76 token이었습니다.
- **token → Dataset**: 긴 token 목록을 길이 T 창으로 자르고, 같은 창을 한 칸 민 것을 정답으로 씁니다. 그래서 라벨 없이도 창 하나가 "다음 token 맞히기" 문제 T개가 됩니다(자기 지도 학습).
- **Dataset → GPT 입구**: token ID마다 뜻 벡터(tok_emb)와 자리 벡터(pos_emb)를 더합니다. attention 자체는 순서를 모르므로 자리 정보가 여기서 들어갑니다.
- **attention**: 각 위치가 앞쪽 위치들과 닮은 정도를 점수로 매기고, 미래 칸은 가린 뒤, 점수 비율대로 앞쪽 정보를 섞습니다. 위치끼리 정보가 오가는 곳은 attention뿐입니다. causal mask 덕분에 위치 i의 출력은 0~i번만으로 정해져, 학습 때 정답을 미리 보지 않고 생성 때와 같은 조건이 됩니다.
- **Block · GPT**: 블록은 "정규화 → attention → 지름길 더하기", "정규화 → FeedForward → 지름길 더하기"를 반복하며 (B, T, C) 모양을 유지합니다. 마지막에 final_norm과 out_head가 위치마다 vocab 크기의 점수(logits)를 냅니다.
- **loss · 생성**: 학습은 위치마다 정답 token의 점수를 cross entropy로 벌점화하고, B×T개 예측의 평균을 줄이는 방향으로 파라미터를 고칩니다. 생성은 뒤쪽 context 길이만큼 넣고 마지막 위치에서 가장 높은 점수의 token을 붙이는 일을 반복합니다.
- **classification**: 같은 몸통에서 out_head만 2개 점수짜리로 바꿉니다. causal이라 문장 전체를 본 위치는 마지막 진짜 token 하나뿐이어서, padding을 건너뛴 그 위치의 (B, 2) logits로 부정 · 긍정을 학습합니다. 사전 학습이 다음 token 분포를 배웠다면, 분류는 그 표현 위에 문장 단위 판단을 얹는 것입니다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

흐름 번호는 `docs/flow-map.md`의 화살표, Q 번호는 `docs/question-maps/Q1-기본구현.md`의 질문입니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
- 흐름 #2 · #3. 반복마다 인접 pair 빈도를 처음부터 다시 세고, 가장 많은 pair에 다음 ID(260부터)를 줍니다. 가장 많은 pair도 2회 미만이거나 vocab이 차면 멈춥니다.
- 판단: 빈도가 같으면 ID가 작은 pair를 고릅니다(`max` 키 `(빈도, -p[0], -p[1])`). 이 규칙이 하나라도 다르면 merge 순서가 바뀌어 같은 문장이 다른 ID가 됩니다. 직접 학습한 Smoke(merge 40개) · Light(merge 740개) vocab이 제공 json과 같아서 규칙이 맞다고 확인했습니다.
- 틀리기 쉬운 곳: `merge_pair`는 겹치는 pair를 왼쪽부터 한 번만 묶고 두 칸을 건너뜁니다. `"abababcab"` 손계산(260 = ab, 261 = 260+260, 결과 [261, 260, 103, 260])이 실행과 같았습니다. decode는 byte를 끝까지 펼친 뒤 한 번에 UTF-8로 복원해야 한글이 깨지지 않습니다.
- 반복마다 전체를 다시 세는 방식(ADR-0001)은 Light 41초로 충분하지만 Basic에서는 27분이 걸려 Basic 전체 실행 시간(약 52분)의 절반을 차지했습니다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding
- 흐름 #4 · #5. 시작 위치를 0, stride, 2·stride…로 옮기며 `input = ids[s : s+T]`, `target = ids[s+1 : s+T+1]`을 만듭니다. Smoke 8,665 token, T = stride = 32 → 샘플 270개.
- 판단: 창에 다 안 들어가는 끝 token은 채우지 않고 버립니다(Q4, ADR-0002). 그래서 input에 한 번도 못 들어가는 token이 최대 stride개 생깁니다. 0~19, 길이 4, stride 4이면 16~19이고, 16은 마지막 샘플의 target에만 나옵니다.
- stride를 32 → 16으로 줄이면 샘플은 약 2배(540개)가 되지만 새 정보는 없고 같은 token을 두 번 봅니다(Q5).
- Embedding: `pos_emb(torch.arange(T, device=in_idx.device))`로 입력과 같은 device에 자리 번호를 만듭니다. T가 context_length보다 길거나 ID가 vocab 이상이면 인덱스 에러가 납니다.

### 2.3 Attention (single-head, causal multi-head)
- 흐름 #8: 점수 Q·Kᵀ → mask(True 칸을 -inf) → √D로 나누기 → 마지막 축 softmax → V와 가중합. dropout은 가중합에 쓰는 weight에만 걸고, 반환하는 attention weight는 dropout 전 값입니다.
- 판단: 마지막 두 축만 쓰게 만들어 (B, T, D)와 (B, H, T, D)를 같은 함수로 처리합니다. 한 행이 전부 가려지면 NaN이 되지만 causal mask는 대각선을 남기므로 막는 코드를 넣지 않았습니다(Q6, ADR-0003).
- 흐름 #7 multi-head: `view(B, T, H, D)` 후 `transpose(1, 2)`로 head 축을 앞으로 보냅니다. 곧바로 `view(B, H, T, D)`를 하면 shape는 같지만 한 단어의 숫자가 두 단어처럼 쪼개져 섞입니다. 합칠 때는 `transpose` 후 `contiguous().view(B, T, C)`, 그다음 `out_proj`.
- mask buffer는 0/1 숫자표라 `self.mask.bool()[:T, :T]`로 잘라 bool로 바꿔 넘깁니다. `causal_mask=False`면 `None`을 넘깁니다(Q7).
- 손계산: [1,0], [0,1], [1,1]의 점수는 [[1,0,1],[0,1,1],[1,1,2]], 1번 token의 몫은 33% : 67%(√D로 나누기 전이면 27% : 73%).

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
- 흐름 #6: LayerNorm은 단어마다 마지막 축 C개로 평균 · 분산을 냅니다(`unbiased=False`, eps 1e-5). 정규화 축을 틀려도 shape는 같아서 테스트로만 잡힙니다. [10, 30]과 [0, 4]가 모두 [−1, 1]이 되는 것으로 "크기는 지우고 상대 차이만 남긴다"를 확인했습니다.
- FeedForward는 단어마다 따로 C → 4C → GELU → C(Smoke 64 → 256 → 64). 단어끼리 섞는 일은 attention만 합니다.
- Block은 pre-LN입니다: `x + drop(att(norm1(x)))`, `x + drop(ff(norm2(x)))`. 블록 출력은 정규화되지 않은 상태라 마지막에 `final_norm`을 한 번 더 겁니다(Q9). 지름길은 경로가 아무것도 못 해도 입력을 남깁니다.
- 흐름 #9 · #10a: `calc_loss_batch`는 logits (B, T, V)를 `flatten(0, 1)`로 (B·T, V), target을 (B·T,)로 펼쳐 `cross_entropy`에 softmax 전 점수 그대로 넘깁니다.
- 흐름 #10b: 생성은 `idx[:, -context_size:]`로 뒤쪽만 잘라 넣고, 마지막 위치 argmax를 이어 붙입니다. 창은 고정이고 문장은 회차마다 1씩 늘어납니다. `model.eval()`은 생성 함수가 아니라 부르는 쪽이 합니다(Q10).

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)
- 흐름 #10c: 모든 parameter를 동결하고 `out_head`를 `Linear(C, 2)`로 바꾼 뒤, 마지막 TransformerBlock과 `final_norm`만 다시 학습 가능하게 합니다. 새 out_head는 기본으로 학습됩니다. 교체 뒤에는 점수가 2개뿐이라 다음 token 생성은 할 수 없습니다.
- 판단: 읽는 위치 = (pad가 아닌 칸 수 − 1), 최소 0입니다(Q11). padding이 오른쪽에만 붙고 encode가 ID 0을 만들지 않는다는 전제가 있어야 맞습니다. `[7, 8, 0, 9, 0, 0]`처럼 중간에 0이 끼면 2번(빈칸)을 읽게 됩니다.
- 교재의 `[:, -1, :]`는 pad 위치를 읽어서, 같은 리뷰에 pad 수만 바꿔도 점수(logits)가 달라졌습니다. 학습 전 모델에 리뷰 [15, 22, 31]을 넣었을 때 길이 6(pad 3개)은 [−0.87, 1.05], 길이 10(pad 7개)은 [−1.29, −0.51]이었습니다. 이 경우 두 번째 값이 둘 다 커서 판정(긍정)은 같았지만, 판정을 정하는 점수가 입력과 무관한 pad 수에 흔들린다는 뜻입니다. 마지막 non-pad 위치에서 읽은 점수는 허용오차(1e-5) 안에서 같았습니다(4절 padding 검사).

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84 passed (6.3초)
- 초기 loss와 `ln(vocab_size)` 비교: 파라미터를 한 번도 갱신하지 않은 모델(seed 42)로 측정했습니다. Smoke train 5.878 · val 5.828 vs ln(300) = 5.704, Light train 7.069 · val 7.069 vs ln(1000) = 6.908. 학습 전 모델은 정답에 약 1/V의 확률을 주므로 loss가 ln V 근처가 되고, 두 규모 모두 이 예상 범위 안에 있었습니다.
  - 이 값은 초기 loss의 크기를 확인할 뿐, 위치별 logits와 target이 제대로 짝지어졌는지는 보여 주지 못합니다. 학습 전 Smoke 모델로 재 보면 올바르게 펼친 loss 5.906, B · T 축 순서를 잘못 펼친 loss 5.794, target 순서를 섞은 loss 5.972로 셋 다 ln V 근처입니다. 모든 위치에서 거의 균등한 확률을 내기 때문입니다.
  - 짝짓기가 맞다는 근거는 `tests/test_train.py`의 `test_matches_manual_cross_entropy`입니다. `calc_loss_batch`의 값이 직접 `reshape(-1, V)`로 펼쳐 계산한 cross entropy와 허용오차 1e-5 안에서 같습니다
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험): T=4, C=8, head 2인 `MultiHeadAttention`으로 측정 (`docs/report/mask_check.py`)
  - mask 적용: head 0 weight가 `[[1,0,0,0],[.45,.55,0,0],[.69,.22,.09,0],[.65,.21,.08,.06]]`, 대각선 위 칸 최댓값 0.0
  - mask 끔: 첫 행이 `[.03,.11,.37,.49]`로 미래 칸에 몫이 갑니다
  - 마지막 token만 바꾸기: mask 적용 시 위치 0~2 출력 변화 최대 0.0 (위치 3만 2.53 변화), mask를 끄면 위치 0~2도 최대 3.39 변화
- tiny-batch overfit: 초기 loss 5.88 -> 최종 loss 0.08 (100 step, Smoke 한 batch 반복). 부품 연결과 gradient 흐름 확인일 뿐 일반화 성능은 아닙니다

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

loss 변화는 첫 평가(Step 0, 파라미터 1회 갱신 후) → 마지막 평가 값입니다. 평가는 Smoke batch 3개, Light batch 5개, Basic batch 10개(`eval_iter`)로 계산합니다. loss는 token 하나당 값입니다. vocab이 다르면 학습 전 loss(ln V)도 다르고 token 하나가 담는 글자 수도 달라서(검증 글 2만 자 기준 글자당 Light 0.83 token, Basic 0.59 token), 규모끼리 loss 숫자나 ln V에서 줄어든 양으로 어느 사전 학습이 더 잘됐는지 판단하지 않습니다.

| 규모 | 학습 / 검증 글 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---|---:|---:|---:|---:|---|---|---|
| Smoke | 앞 5,000자 / 앞 1,000자 | 300 | 32 | 140,160 | 67 (67 × 1 epoch) | 사전 학습 + 분류 완료 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 앞 100,000자 / 앞 10,000자 | 1000 | 64 | 660,224 | 800 (160 × 5 epoch) | 사전 학습 + 분류 완료 | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 전체 1,378,687자 / 전체 121,314자 | 3000 | 128 | 2,954,112 | 784 (392 × 2 epoch) | 사전 학습 + 분류 완료 | 8.156 → 6.759 | 8.162 → 6.805 |

학습 글 길이는 과제 5.2절(Smoke 5천 자, Light 10만 자, Basic 전체 약 140만 자)과 `src/configs.py`의 `*_DATA` 값을 그대로 따랐습니다. Basic은 config에 150만 자로 적혀 있지만 학습 파일이 1,378,687자라 파일 전체가 들어갔습니다. 검증 글 범위는 과제 명세에 없어서 제공 노트북과 같게 두었습니다.

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 CPU (i7-10875H 8코어, torch CPU 빌드, 8 스레드). GPU(GTX 1660 Ti)는 쓰지 않았습니다. 사전 학습 시간은 Smoke 2초, Light 27초, Basic 6분
- Basic 걸린 시간: BPE 학습 27분(1,618초, 학습 글 전체 1,378,687자, merge 2,740개) + encode 15분(907초, train 샘플 6,281개 · val 557개) + 사전 학습 6분(360초, step당 약 0.46초) + 분류 4분(232초), 합계 약 52분입니다. 실행 전 추정(약 50분)과 비슷했습니다. BPE 학습과 encode는 순수 Python이라 한 코어만 쓰므로 GPU를 써도 사전 학습 6분만 줄어듭니다. Basic vocab(`data/nsmc_bpe_vocab_basic.json`)과 checkpoint(`data/basic_ckpt.pth`)는 `data/`에 저장해 커밋하지 않았습니다
- loss curve: `docs/report/loss_smoke.png`, `docs/report/loss_light.png`, `docs/report/loss_basic.png`

  ![Smoke loss curve](docs/report/loss_smoke.png) ![Light loss curve](docs/report/loss_light.png) ![Basic loss curve](docs/report/loss_basic.png)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Basic, prompt "이 영화는", greedy(temperature 0) 40 token → `이 영화는 잘한 느낌을 보고 그려운거운거운가...이 아니라, 이것은 이지. / 정말 재미있다. 그려한건, 이것이면 이것은거`. Light(`이 영화는지 / 정말을 ㅌ의 ㅋㅋ / 개도 아�이다. …`)와 달리 깨진 문자(�)가 없고 "정말 재미있다." 같은 리뷰다운 조각이 나오지만, 같은 어절이 반복되고 문장 전체의 뜻은 이어지지 않습니다. Smoke는 거의 깨진 문자만 나옵니다
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):

  | backbone | 학습 / 검증 리뷰 | max_length | epoch | batch | 학습 parameter | 시간 |
  |---|---|---:|---:|---:|---|---:|
  | Smoke 사전 학습 모델 | 2,000 / 500 | 32 | 2 | 16 | 50,050 / 121,090 | 3초 |
  | Light 사전 학습 모델 | 4,000 / 800 | 64 | 3 | 16 | 198,402 / 532,482 | 35초 |
  | Basic 사전 학습 모델 | 4,000 / 800 | 128 | 3 | 16 | 445,058 / 2,378,498 | 232초 |

  공통: AdamW lr 5e-4, weight decay 0.1, 마지막 Block · final_norm · 새 out_head만 학습
- 감성 분류 loss, 관찰 정확도, 예측 예시:
  - Smoke: train loss 0.700 → 0.691, val 0.732 → 0.699. 검증 정확도 50.8%. 검증 데이터의 부정 비율 52.2%보다 낮아 사실상 학습되지 않았습니다
  - Light: train loss 0.797 → 0.480, val 0.848 → 0.712. 검증 정확도 59.9%. 모두 부정으로 찍는 기준(51.8%)보다 약 8%p 높습니다. train loss만 계속 내려가고 val loss는 0.69~0.73에 머물러 과적합 기미가 있습니다. 다만 중간 val loss와 epoch별 정확도(53.8% → 56.6% → 56.3%)는 batch 5개만 본 값이라 약한 근거입니다. 59.9%는 검증 800개 전체 값입니다
  - Light 예측 예시 (검증 앞 5개 중 4개 맞음): "이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!" 긍정 ✓, "블랙 코미디가 싫어요." 부정 ✓, "개재미없다. 감독의 연출력의 한계" 부정인데 긍정 ✗
  - Basic: train loss 0.670 → 0.641, val 0.704 → 0.708. 같은 검증 리뷰 800개에서 정확도 60.2%로 Light(59.9%)와 비슷했습니다. 결론은 여기까지입니다. vocab, context, 모델 크기, 사전 학습량이 함께 달라서 무엇이 정확도를 정했는지는 이 실행으로 가를 수 없습니다. 예측 예시는 검증 앞 5개 중 2개만 맞았습니다(800개 전체 정확도와 다른 작은 표본입니다)
  - padding 검사: 같은 문장에 pad 2개와 8개를 붙였을 때 마지막 non-pad 방식은 logits가 같고, 교재의 `[:, -1]` 방식은 달랐습니다 (Smoke · Light 모두)
- 재현: Smoke · Light는 `python docs/report/report_run.py docs/report`, Basic은 `python -u docs/report/basic_run.py docs/report` (seed 42, 저장소 루트에서). 전체 출력은 `docs/report/run_log.txt`, `docs/report/basic_log.txt`

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| | | | | |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

**AI 작성 범위 (사실대로)**: 명세 1절은 TODO 함수 전체 구현을 AI로 생성해 붙여 넣지 않도록 합니다. 이 저장소는 이를 알고도 TODO 본문을 AI(Claude Code)가 작성하기로 정했고, 대신 사람이 구현 전 손계산, 구현 후 확인 질문, 테스트 · 실행 결과 대조로 각 계산을 검증했습니다. AI가 작성한 함수는 다음 14개입니다.

`get_pair_counts`, `merge_pair`, `BPETokenizer.train` 병합 루프, `GPTDatasetV1.__init__`, `scaled_dot_product_attention`, `MultiHeadAttention.forward`, `LayerNorm.forward`, `FeedForward.layers`, `TransformerBlock.forward`, `GPTModel.forward`, `generate_text_simple`, `calc_loss_batch`(train), `prepare_for_classification`, `last_token_logits`

HINTS.md는 열지 않았습니다. 확인 질문 7건의 기록은 `docs/explain-log.md`, 막힌 문제 정리는 `docs/study/concepts.html`에 있습니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| AI · Day 2 | BPE 학습 루프 작성, 한국어 · 영어 token 수 차이의 이유 | `"abababcab"` merge 순서 손계산 (맞힘). 언어별 token 수 예측은 못 함 | `test_bpe` 17개, 직접 학습한 Smoke · Light vocab = 제공 json, 한글 문장 3개 encode → decode 복원, 영어 76자 → 76 · 한국어 39자 → 21 token 측정 |
| AI · Day 3 | 슬라이딩 창 Dataset 작성, 끝부분 처리 | 0~19 · 길이 4에서 stride 4 · 2의 샘플 수 (맞힘), input에 안 들어가는 token (16 빠뜨림) | `test_dataset` 6개, 손계산과 실행 대조, Smoke 8,665 token → 샘플 270 |
| AI · Day 4 | scaled dot-product attention 작성, mask와 softmax 순서 | 3 token 점수표 (가리기 표와 혼동), 0번 몫 100% (맞힘), 1번 몫 50% (실제 33%) | `test_attention_practice` 10개, 손계산 표와 실행 weight 대조, 2번 token 변경 시 0 · 1번 결과 불변 |
| AI · Day 5 | multi-head 나누기 · 합치기, bool mask 변환 | 올바른 / 잘못된 head 자르기, 64 ÷ 4 (모두 맞힘). 몫 표 장수 · 칸 수 (256장 · 16칸으로 틀림) | `test_attention` 12개, 잘못 자르면 shape가 같아도 값이 섞이는 것 확인, 3절 미래 token 변경 실험 |
| AI · Day 6 | LayerNorm · FeedForward · pre-LN Block 작성 | 정규화 손계산 ([0, 4]를 −0.2, 0.2로 틀림), 지름길 (모름), FFN 64 → 256 → 64 (맞힘) | Day 6 테스트 13개, 블록 2개 지름길 덧셈 [2.5, 2.5] 대조 |
| AI · Day 7 | GPTModel 연결, loss 펼치기, greedy 생성 | greedy 선택 (맞힘), 창 자르기 · 최종 길이 · 1/300 (틀리거나 모름) | Day 7 테스트 28개, 학습 전 loss vs ln V, tiny-batch 5.88 → 0.08, 생성 길이 4 → 9 |
| AI · Day 8 | 분류 head 교체, 마지막 non-pad 위치 | 읽는 위치 (A = 4로 틀림), 교체 후 생성 가능 여부 (틀림), 학습되는 블록 (0번으로 틀림) | 전체 84개 통과, Smoke · Light 사전 학습 + 분류 실행, padding 길이를 바꿔도 결과가 같은지 비교 |
| AI · 실행 환경 | Basic 실행 시간, GPU · 멀티스레드 가능 여부 | – | BPE 일부 merge와 학습 step을 실제로 재서 약 50분 추정, 실제 Basic 실행은 약 52분 (4절) |

---

## 7. 회고

작은 모델(Basic, parameter 295만 개)도 문장 → token → 학습 → 생성 → 감성 분류까지 끝까지 이어졌고, 이번 과제의 핵심은 성능이 아니라 각 연결 지점의 불변조건을 확인하는 일이었습니다. 생성 문장은 아직 뜻이 이어지지 않고 분류 정확도는 60% 안팎(Light 59.9%, Basic 60.2%)이지만, 아래 불변조건은 모두 측정으로 확인했습니다.

- 이해한 개념: 연결 지점마다 "이것이 깨지면 어디가 틀어지나"로 정리했습니다. 처음 손계산에서 틀렸다가 실행과 대조해 고친 것들입니다.
  - **token ↔ Dataset**: 정답은 input을 한 칸 민 것이고, 창 하나가 다음 token 문제 T개가 됩니다. 위치는 0부터 세므로 0~19, 길이 4, stride 4에서 input에 못 들어가는 token은 16부터입니다.
  - **attention**: 점수를 먼저 매기고 미래 칸을 가립니다. 가린 칸은 점수가 아무리 커도 몫이 0이라, 미래 token을 바꿔도 과거 출력은 변하지 않습니다(3절에서 변화 0.0 측정).
  - **multi-head**: 몫 표는 문장 × head 장, 한 장은 단어 × 단어 칸입니다. head당 숫자 개수는 표 크기와 다른 양입니다.
  - **Block**: 정규화는 크기를 지우고 상대 차이만 남기며, 지름길은 경로 결과에 들어오기 전 값을 그대로 더해 (B, T, C)를 유지합니다.
  - **loss · 생성**: 학습 전 loss가 ln V 근처인 것은 초기 loss 크기가 예상 범위라는 뜻일 뿐입니다. logits와 target을 축 순서를 틀리게 펼쳐도 ln V 근처가 나와서, 짝짓기가 맞는지는 직접 펼쳐 계산한 값과 비교하는 테스트로 확인해야 했습니다. 생성의 창은 고정이고 문장은 회차마다 1씩 늘어 최종 길이는 처음 길이 + 만든 개수입니다.
  - **분류**: causal이라 문장 전체를 본 위치는 마지막 진짜 token 하나이고, 그 위치 = pad 아닌 칸 수 − 1은 오른쪽 padding이라는 전제 위에서만 맞습니다.
- 남은 질문:
  - BPE를 반복마다 전체를 다시 세지 않고 바뀐 pair만 고치면 Basic의 27분이 얼마나 줄어들까 (ADR-0001을 다시 볼 지점)
  - Light 분류가 59.9%에 머문 것은 사전 학습이 짧아서인지, 분류 데이터 4,000개가 적어서인지, 마지막 블록만 학습해서인지. 한 변수만 바꾼 실험(명세 8절)으로 가를 수 있습니다
  - 실제 서비스는 token 하나를 만들 때마다 창 전체를 다시 계산하지 않고 KV cache로 앞 계산을 재사용한다고 하는데, causal mask가 그것을 어떻게 가능하게 하는지
  - 한국어 리뷰로만 학습한 vocab에서 영어는 글자당 1 token이었는데, 여러 언어를 섞어 학습한 GPT-2 · Llama 3 vocab에서는 한국어가 얼마나 비싸지는지
- 다시 구현할 때 확인할 것: shape는 맞는데 값만 틀리는 곳들입니다. 에러가 나지 않으므로 작은 입력과 테스트로만 잡힙니다.
  - head 나누기는 `view(B, T, H, D)` 다음 `transpose`. 바로 `view(B, H, T, D)`하면 단어가 섞입니다
  - LayerNorm은 마지막 축(C)으로 평균 · 분산을 냅니다
  - mask buffer는 0/1 숫자라 `.bool()`로 바꾸고 `[:T, :T]`로 자릅니다
  - 분류는 `[:, -1]`이 아니라 마지막 non-pad 위치를 읽고, padding이 오른쪽에만 있는지 확인합니다
  - 학습 전 loss가 ln V 근처인지, 한 batch 반복 학습에서 loss가 크게 떨어지는지를 본 학습보다 먼저 봅니다
  - BPE는 동률 규칙까지 맞아야 제공 vocab과 같아집니다. 직접 학습한 merge를 제공 json과 비교합니다
