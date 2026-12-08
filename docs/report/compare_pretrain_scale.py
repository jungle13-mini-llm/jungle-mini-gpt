"""Light 모델에서 사전 학습 유무와 사전 학습 글 규모가 감성 분류 정확도에 미치는 영향.

모델 크기 · vocab(LIGHT_CONFIG, Light vocab)과 분류 조건(리뷰 4,000 / 800, 3 epoch)은 고정하고
사전 학습만 바꿉니다. 각 조건을 seed 여러 개로 반복합니다.
실행: python -u docs/report/compare_pretrain_scale.py  (저장소 루트에서, 약 20분)
      python -u docs/report/compare_pretrain_scale.py --quick  (동작 확인용 축소 실행)
"""
import argparse, contextlib, io, sys, time
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
from configs import LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN, assert_vocab_match
from bpe import BPETokenizer
from dataset import GPTDatasetV1
from model import GPTModel
from train import calc_loss_batch, calc_loss_loader
from finetune import (load_sentiment_jsonl, NSMCDataset, prepare_for_classification,
                      train_classifier_simple, calc_accuracy_loader)
from finetune import calc_loss_loader as clf_loss_loader
from utils import set_seed

CTX, BATCH = LIGHT_CONFIG["context_length"], LIGHT_TRAIN["batch_size"]


def pretrain(model, loader, epochs):
    """train_model_simple과 같은 갱신(AdamW, grad clip)에서 중간 평가 · 생성만 뺐습니다."""
    opt = torch.optim.AdamW(model.parameters(), lr=LIGHT_TRAIN["learning_rate"],
                            weight_decay=LIGHT_TRAIN["weight_decay"])
    steps = 0
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            opt.zero_grad()
            calc_loss_batch(x, y, model, "cpu").backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=LIGHT_TRAIN["grad_clip"])
            opt.step(); steps += 1
    return steps


def sentiment(model, tok, n_train, n_val, epochs):
    """report_run.py의 분류 조건과 같습니다. 정확도와 loss는 리뷰 전체로 잽니다."""
    pad = tok.get_pad_id()
    tr = DataLoader(NSMCDataset(load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_train.jsonl", limit=n_train),
                                tok, max_length=CTX, pad_token_id=pad), batch_size=16, shuffle=True, drop_last=True)
    va = DataLoader(NSMCDataset(load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_val.jsonl", limit=n_val),
                                tok, max_length=CTX, pad_token_id=pad), batch_size=64, shuffle=False)
    clf = prepare_for_classification(model, 2)
    opt = torch.optim.AdamW(clf.parameters(), lr=5e-4, weight_decay=0.1)
    with contextlib.redirect_stdout(io.StringIO()):   # 중간 로그는 버리고 최종 값만 남깁니다
        train_classifier_simple(clf, tr, va, opt, "cpu", num_epochs=epochs, eval_freq=50, eval_iter=5, pad_token_id=pad)
    clf.eval()
    with torch.no_grad():
        return (calc_accuracy_loader(tr, clf, "cpu", pad_token_id=pad),
                calc_accuracy_loader(va, clf, "cpu", pad_token_id=pad),
                clf_loss_loader(va, clf, "cpu", pad_token_id=pad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    q = args.quick
    seeds = [42] if q else [42, 43, 44]
    small, n_train, n_val, clf_epochs = (5_000, 64, 64, 1) if q else (LIGHT_DATA["chars"], 4000, 800, 3)

    corpus = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")
    full = corpus[:20_000] if q else corpus
    val_text = (ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")[:LIGHT_DATA["chars"] // 10]
    tok = BPETokenizer(LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
    assert_vocab_match(LIGHT_CONFIG, tok)

    t0 = time.time()
    small_ds, full_ds = GPTDatasetV1(corpus[:small], tok, CTX, CTX), GPTDatasetV1(full, tok, CTX, CTX)
    val_dl = DataLoader(GPTDatasetV1(val_text, tok, CTX, CTX), batch_size=BATCH, shuffle=False)
    small_steps = len(small_ds) // BATCH * LIGHT_TRAIN["num_epochs"]
    print(f"[encode] {time.time()-t0:.0f}초 | 학습 글 {len(corpus[:small]):,}자 → {len(small_ds):,}개 / "
          f"{len(full):,}자 → {len(full_ds):,}개 (길이 {CTX} 조각)", flush=True)

    # 조건 이름 → (학습 조각 dataset을 seed로 만드는 함수, epoch). None이면 사전 학습하지 않습니다.
    def same_steps_subset(seed):
        idx = torch.randperm(len(full_ds), generator=torch.Generator().manual_seed(seed))[:small_steps * BATCH]
        return Subset(full_ds, idx.tolist())
    conditions = {
        "사전 학습 없음": None,
        f"{len(corpus[:small]):,}자 x {LIGHT_TRAIN['num_epochs']} epoch": (lambda s: small_ds, LIGHT_TRAIN["num_epochs"]),
        f"전체 {len(full):,}자, step 같게": (same_steps_subset, 1),
        f"전체 {len(full):,}자 x 2 epoch": (lambda s: full_ds, 2),
    }

    results = {name: [] for name in conditions}
    for seed in seeds:
        for name, plan in conditions.items():
            t0 = time.time()
            set_seed(seed); model = GPTModel(LIGHT_CONFIG)        # 조건끼리 같은 초기 가중치
            steps = 0
            if plan:
                ds_for, epochs = plan
                loader = DataLoader(ds_for(seed), batch_size=BATCH, shuffle=True, drop_last=True)
                steps = pretrain(model, loader, epochs)
            model.eval()
            with torch.no_grad():
                lm_val = calc_loss_loader(val_dl, model, "cpu")
            set_seed(seed)
            tr_acc, va_acc, va_loss = sentiment(model, tok, n_train, n_val, clf_epochs)
            results[name].append((lm_val, tr_acc, va_acc, va_loss))
            print(f"seed {seed} | {name:<26} | 사전 학습 {steps:>5} step | 사전 학습 val loss {lm_val:.3f} | "
                  f"분류 train 정확도 {tr_acc*100:5.1f}% | val 정확도 {va_acc*100:5.1f}% | val loss {va_loss:.3f} | "
                  f"{time.time()-t0:.0f}초", flush=True)

    print("\n[요약] seed별 val 정확도 (평균)")
    for name, rows in results.items():
        accs = [r[2] * 100 for r in rows]
        print(f"  {name:<26} | " + " / ".join(f"{a:.1f}%" for a in accs) + f" | 평균 {mean(accs):.1f}%"
              f" | 사전 학습 val loss 평균 {mean(r[0] for r in rows):.3f}")


if __name__ == "__main__":
    main()
