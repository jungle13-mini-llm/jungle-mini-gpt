import sys, time, torch
sys.path.insert(0, "."); sys.path.insert(0, "src")
from pathlib import Path
from torch.utils.data import DataLoader
from utils import set_seed, count_parameters
from configs import SMOKE_CONFIG, LIGHT_CONFIG, SMOKE_TRAIN, LIGHT_TRAIN, SMOKE_DATA, LIGHT_DATA, assert_vocab_match
from bpe import BPETokenizer
from dataset import create_dataloader_v1
from model import GPTModel
from train import plot_losses, train_model_simple, generate, text_to_token_ids, token_ids_to_text
from finetune import (load_sentiment_jsonl, NSMCDataset, prepare_for_classification,
                      last_token_logits, train_classifier_simple, calc_accuracy_loader, classify_review)
DEVICE = "cpu"
OUT = sys.argv[1]
corpus = Path("data/nsmc_lm_train.txt").read_text(encoding="utf-8")
val_corpus = Path("data/nsmc_lm_val.txt").read_text(encoding="utf-8")

def pretrain(name, cfg, trn, data, val_div):
    tok = BPETokenizer(data["vocab_size"]).load(data["vocab_path"]); assert_vocab_match(cfg, tok)
    ctx = cfg["context_length"]
    tr = create_dataloader_v1(corpus[:data["chars"]], tok, batch_size=trn["batch_size"], max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
    va = create_dataloader_v1(val_corpus[:data["chars"] // val_div], tok, batch_size=trn["batch_size"], max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    set_seed(42); model = GPTModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=trn["learning_rate"], weight_decay=trn["weight_decay"])
    t0 = time.time()
    tl, vl, seen = train_model_simple(model, tr, va, opt, DEVICE, trn["num_epochs"], trn["eval_freq"], trn["eval_iter"], "이 영화는", tok, grad_clip=trn["grad_clip"])
    ep = torch.linspace(0, trn["num_epochs"], len(tl))
    fig = plot_losses(ep, seen, tl, vl, path=f"{OUT}/loss_{name.lower()}.png"); fig.axes[0].set_title(f"{name} pretraining"); fig.savefig(f"{OUT}/loss_{name.lower()}.png", dpi=120)
    out = generate(model, text_to_token_ids("이 영화는", tok), 40, ctx, temperature=0.0)
    print(f"[{name} 사전학습] params {count_parameters(model):,} | {len(tr)} steps/epoch x {trn['num_epochs']} | {time.time()-t0:.0f}s | train {tl[0]:.3f}->{tl[-1]:.3f} val {vl[0]:.3f}->{vl[-1]:.3f}")
    print(f"[{name} greedy] {token_ids_to_text(out, tok)!r}")
    return model, tok

def sentiment(name, backbone, tok, cfg, n_train, n_val, epochs, lr=5e-4):
    pad = tok.get_pad_id(); L = cfg["context_length"]
    tr_rows = load_sentiment_jsonl("data/nsmc_sentiment_train.jsonl", limit=n_train)
    va_rows = load_sentiment_jsonl("data/nsmc_sentiment_val.jsonl", limit=n_val)
    tr_dl = DataLoader(NSMCDataset(tr_rows, tok, max_length=L, pad_token_id=pad), batch_size=16, shuffle=True, drop_last=True)
    va_dl = DataLoader(NSMCDataset(va_rows, tok, max_length=L, pad_token_id=pad), batch_size=64, shuffle=False)
    set_seed(42); model = prepare_for_classification(backbone, 2)
    total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    t0 = time.time()
    train_classifier_simple(model, tr_dl, va_dl, opt, DEVICE, num_epochs=epochs, eval_freq=50, eval_iter=5, pad_token_id=pad)
    acc = calc_accuracy_loader(va_dl, model, DEVICE, pad_token_id=pad)
    pos = sum(r["label"] for r in va_rows) / len(va_rows)
    print(f"[{name} 분류] 학습 params {count_parameters(model):,}/{total:,} | train {n_train} val {n_val} x {epochs} epoch | {time.time()-t0:.0f}s | val 전체 정확도 {acc*100:.1f}% (긍정 비율 {pos*100:.1f}%)")
    ids = tok.encode("정말 재미있는 영화")[:20]
    a = torch.tensor([ids + [pad] * 2]); b = torch.tensor([ids + [pad] * 8]); model.eval()
    with torch.no_grad():
        print(f"[{name} padding 검사] 마지막 non-pad 같음={torch.allclose(last_token_logits(model, a, pad), last_token_logits(model, b, pad), atol=1e-5)} | [:, -1] 같음={torch.allclose(model(a)[:, -1, :], model(b)[:, -1, :], atol=1e-5)}")
    for r in va_rows[:5]:
        print(f"   정답 {'긍정' if r['label'] else '부정'} | 예측 {classify_review(r['text'], model, tok, DEVICE, max_length=L, pad_token_id=pad)} | {r['text'][:30]}")

torch.set_num_threads(max(1, torch.get_num_threads()))
m, t = pretrain("Smoke", SMOKE_CONFIG, SMOKE_TRAIN, SMOKE_DATA, 5)
sentiment("Smoke", m, t, SMOKE_CONFIG, 2000, 500, 2)
m, t = pretrain("Light", LIGHT_CONFIG, LIGHT_TRAIN, LIGHT_DATA, 10)
sentiment("Light", m, t, LIGHT_CONFIG, 4000, 800, 3)
