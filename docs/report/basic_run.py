"""Basic 규모 실행: 노트북 Day 8 Basic 셀과 같은 절차 + 같은 backbone으로 감성 분류.
실행: python -u docs/report/basic_run.py docs/report  (저장소 루트에서)
vocab · checkpoint는 data/에 저장합니다(커밋하지 않음). 그림은 인자로 받은 폴더에 저장합니다.
"""
import sys, time, torch
sys.path.insert(0, "."); sys.path.insert(0, "src")
from pathlib import Path
from torch.utils.data import DataLoader
from utils import set_seed, count_parameters
from configs import BASIC_CONFIG, BASIC_TRAIN, BASIC_DATA, assert_vocab_match
from bpe import BPETokenizer
from dataset import create_dataloader_v1
from model import GPTModel
from train import train_model_simple, generate, text_to_token_ids, token_ids_to_text, plot_losses
from finetune import (load_sentiment_jsonl, NSMCDataset, prepare_for_classification,
                      last_token_logits, train_classifier_simple, calc_accuracy_loader, classify_review)

DEVICE, OUT = "cpu", sys.argv[1]
corpus = Path("data/nsmc_lm_train.txt").read_text(encoding="utf-8")
val_corpus = Path("data/nsmc_lm_val.txt").read_text(encoding="utf-8")
print(f"torch threads {torch.get_num_threads()}", flush=True)

tok = BPETokenizer(vocab_size=BASIC_DATA["vocab_size"])
if Path(BASIC_DATA["vocab_path"]).exists():
    tok.load(BASIC_DATA["vocab_path"]); print("[Basic BPE] 저장된 vocab 재사용", flush=True)
else:
    t0 = time.time()
    tok.train(corpus[:BASIC_DATA["chars"]]).save(BASIC_DATA["vocab_path"])
    print(f"[Basic BPE] 학습 {time.time()-t0:.0f}초, merge {len(tok.merges)}개", flush=True)
assert_vocab_match(BASIC_CONFIG, tok)

ctx = BASIC_CONFIG["context_length"]
t0 = time.time()
tr = create_dataloader_v1(corpus[:BASIC_DATA["chars"]], tok, batch_size=BASIC_TRAIN["batch_size"],
                          max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
va = create_dataloader_v1(val_corpus, tok, batch_size=BASIC_TRAIN["batch_size"],
                          max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
print(f"[Basic encode] {time.time()-t0:.0f}초 | train {len(tr.dataset):,} / val {len(va.dataset):,} sample", flush=True)

set_seed(42)
model = GPTModel(BASIC_CONFIG).to(DEVICE)
print(f"[Basic 모델] params {count_parameters(model):,} | {len(tr)} steps/epoch x {BASIC_TRAIN['num_epochs']}", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=BASIC_TRAIN["learning_rate"], weight_decay=BASIC_TRAIN["weight_decay"])
t0 = time.time()
tl, vl, seen = train_model_simple(model, tr, va, opt, DEVICE, num_epochs=BASIC_TRAIN["num_epochs"],
                                  eval_freq=BASIC_TRAIN["eval_freq"], eval_iter=BASIC_TRAIN["eval_iter"],
                                  start_context="이 영화는", tokenizer=tok,
                                  grad_clip=BASIC_TRAIN["grad_clip"], ckpt_path="data/basic_ckpt.pth")
print(f"[Basic 사전학습] {time.time()-t0:.0f}초 | train {tl[0]:.3f}->{tl[-1]:.3f} val {vl[0]:.3f}->{vl[-1]:.3f} | tokens seen {seen[-1]:,}", flush=True)
fig = plot_losses(torch.linspace(0, BASIC_TRAIN["num_epochs"], len(tl)), seen, tl, vl)
fig.axes[0].set_title("Basic pretraining"); fig.savefig(f"{OUT}/loss_basic.png", dpi=120)
model.eval()
out = generate(model, text_to_token_ids("이 영화는", tok), 40, ctx, temperature=0.0)
print(f"[Basic greedy] {token_ids_to_text(out, tok)!r}", flush=True)

# 감성 분류: Light와 같은 조건(4,000 / 800, 3 epoch), max_length = context_length
pad, L = tok.get_pad_id(), ctx
tr_rows = load_sentiment_jsonl("data/nsmc_sentiment_train.jsonl", limit=4000)
va_rows = load_sentiment_jsonl("data/nsmc_sentiment_val.jsonl", limit=800)
tr_dl = DataLoader(NSMCDataset(tr_rows, tok, max_length=L, pad_token_id=pad), batch_size=16, shuffle=True, drop_last=True)
va_dl = DataLoader(NSMCDataset(va_rows, tok, max_length=L, pad_token_id=pad), batch_size=64, shuffle=False)
set_seed(42); clf = prepare_for_classification(model, 2)
total = sum(p.numel() for p in clf.parameters())
opt = torch.optim.AdamW(clf.parameters(), lr=5e-4, weight_decay=0.1)
t0 = time.time()
train_classifier_simple(clf, tr_dl, va_dl, opt, DEVICE, num_epochs=3, eval_freq=50, eval_iter=5, pad_token_id=pad)
acc = calc_accuracy_loader(va_dl, clf, DEVICE, pad_token_id=pad)
pos = sum(r["label"] for r in va_rows) / len(va_rows)
print(f"[Basic 분류] 학습 params {count_parameters(clf):,}/{total:,} | train 4000 val 800 x 3 epoch | {time.time()-t0:.0f}초 | val 전체 정확도 {acc*100:.1f}% (긍정 비율 {pos*100:.1f}%)", flush=True)
for r in va_rows[:5]:
    print(f"   정답 {'긍정' if r['label'] else '부정'} | 예측 {classify_review(r['text'], clf, tok, DEVICE, max_length=L, pad_token_id=pad)} | {r['text'][:30]}", flush=True)
