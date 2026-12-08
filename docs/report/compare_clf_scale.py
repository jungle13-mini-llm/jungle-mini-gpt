"""Light와 Basic 사전 학습 모델을 같은 감성 분류 조건으로 학습해 비교합니다.

분류 학습 리뷰를 4,000개(4절과 같음)와 20,000개로 바꾸고, 검증 리뷰 11,999개 전체로 잽니다.
사전 학습은 다시 하지 않습니다. Light는 report_run.py와 같은 순서로 다시 만들고(약 30초),
Basic은 basic_run.py가 저장한 data/basic_ckpt.pth를 불러옵니다.
실행: python -u docs/report/compare_clf_scale.py  (저장소 루트에서, 약 1시간 30분)
      python -u docs/report/compare_clf_scale.py --quick  (동작 확인용 축소 실행)
"""
import argparse, contextlib, io, sys, time
from copy import deepcopy
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
from configs import (LIGHT_CONFIG, LIGHT_TRAIN, LIGHT_DATA, BASIC_CONFIG, BASIC_DATA, assert_vocab_match)
from bpe import BPETokenizer
from dataset import create_dataloader_v1
from model import GPTModel
from train import train_model_simple, load_checkpoint
from finetune import (load_sentiment_jsonl, NSMCDataset, prepare_for_classification,
                      train_classifier_simple, calc_accuracy_loader, calc_loss_loader)
from utils import set_seed


def light_backbone():
    """report_run.py의 pretrain("Light")와 같은 순서 · 같은 seed로 다시 학습합니다."""
    corpus = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_corpus = (ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")
    tok = BPETokenizer(LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
    assert_vocab_match(LIGHT_CONFIG, tok)
    ctx, trn = LIGHT_CONFIG["context_length"], LIGHT_TRAIN
    tr = create_dataloader_v1(corpus[:LIGHT_DATA["chars"]], tok, batch_size=trn["batch_size"], max_length=ctx,
                              stride=ctx, drop_last=True, shuffle=True)
    va = create_dataloader_v1(val_corpus[:LIGHT_DATA["chars"] // 10], tok, batch_size=trn["batch_size"],
                              max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
    set_seed(42); model = GPTModel(LIGHT_CONFIG)
    opt = torch.optim.AdamW(model.parameters(), lr=trn["learning_rate"], weight_decay=trn["weight_decay"])
    with contextlib.redirect_stdout(io.StringIO()):
        _, vl, _ = train_model_simple(model, tr, va, opt, "cpu", trn["num_epochs"], trn["eval_freq"],
                                      trn["eval_iter"], "이 영화는", tok, grad_clip=trn["grad_clip"])
    print(f"[Light 사전 학습 재현] 마지막 val loss {vl[-1]:.3f} (4절 기록 5.633)", flush=True)
    return model, tok


def basic_backbone():
    tok = BPETokenizer(BASIC_DATA["vocab_size"]).load(ROOT / BASIC_DATA["vocab_path"])
    assert_vocab_match(BASIC_CONFIG, tok)
    model = load_checkpoint(GPTModel(BASIC_CONFIG), None, ROOT / "data/basic_ckpt.pth", "cpu")
    return model, tok


def run(name, backbone, tok, cfg, n_trains, n_val, seeds, epochs):
    pad, L = tok.get_pad_id(), cfg["context_length"]
    t0 = time.time()
    tr_ds = NSMCDataset(load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_train.jsonl", limit=max(n_trains)),
                        tok, max_length=L, pad_token_id=pad)
    va_ds = NSMCDataset(load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_val.jsonl", limit=n_val),
                        tok, max_length=L, pad_token_id=pad)
    va_dl = DataLoader(va_ds, batch_size=64, shuffle=False)
    va800 = DataLoader(Subset(va_ds, range(min(800, len(va_ds)))), batch_size=64, shuffle=False)
    pos = sum(r["label"] for r in va_ds.rows) / len(va_ds)
    print(f"[{name} encode] {time.time()-t0:.0f}초 | 학습 {len(tr_ds):,} / 검증 {len(va_ds):,} 리뷰 "
          f"(검증 긍정 비율 {pos*100:.1f}%)", flush=True)
    results = {}
    for n_train in n_trains:
        for seed in seeds:
            t0 = time.time()
            set_seed(seed)
            tr_dl = DataLoader(Subset(tr_ds, range(n_train)), batch_size=16, shuffle=True, drop_last=True)
            clf = prepare_for_classification(deepcopy(backbone), 2)
            opt = torch.optim.AdamW(clf.parameters(), lr=5e-4, weight_decay=0.1)
            with contextlib.redirect_stdout(io.StringIO()):   # 중간 로그는 버리고 최종 값만 남깁니다
                train_classifier_simple(clf, tr_dl, va_dl, opt, "cpu", num_epochs=epochs,
                                        eval_freq=10**9, eval_iter=5, pad_token_id=pad)
            with torch.no_grad():
                tr_acc = calc_accuracy_loader(tr_dl, clf, "cpu", num_batches=125, pad_token_id=pad)
                va_acc = calc_accuracy_loader(va_dl, clf, "cpu", pad_token_id=pad)
                va_loss = calc_loss_loader(va_dl, clf, "cpu", pad_token_id=pad)
                acc800 = calc_accuracy_loader(va800, clf, "cpu", pad_token_id=pad)
            results.setdefault(n_train, []).append(va_acc * 100)
            print(f"{name} | 분류 학습 {n_train:>6,}개 | seed {seed} | 학습 정확도(2,000개) {tr_acc*100:5.1f}% | "
                  f"검증 전체 {va_acc*100:5.2f}% | 검증 앞 800개 {acc800*100:5.1f}% | 검증 loss {va_loss:.3f} | "
                  f"{time.time()-t0:.0f}초", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    q = ap.parse_args().quick
    torch.set_num_threads(max(1, torch.get_num_threads()))
    n_trains, n_val, seeds, epochs = ([64, 128], 128, [42], 1) if q else ([4000, 20000], None, [42, 43, 44], 3)

    summary = {}
    model, tok = light_backbone()
    summary["Light"] = run("Light", model, tok, LIGHT_CONFIG, n_trains, n_val, seeds, epochs)
    model, tok = basic_backbone()
    summary["Basic"] = run("Basic", model, tok, BASIC_CONFIG, n_trains, n_val, seeds, epochs)

    print("\n[요약] 검증 전체 정확도 (seed별 / 평균)")
    for name, by_n in summary.items():
        for n_train, accs in by_n.items():
            print(f"  {name} | 분류 학습 {n_train:>6,}개 | " + " / ".join(f"{a:.2f}%" for a in accs)
                  + f" | 평균 {mean(accs):.2f}%")


if __name__ == "__main__":
    main()
