"""Compare AdamW and mirrored ES on the same Light sentiment classifier and CPU time budget."""
import argparse
from copy import deepcopy
from time import perf_counter

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from compare_clf_scale import ROOT, light_backbone
from compare_light_loop import training_batches
from src.configs import LIGHT_CONFIG
from src.es import es_adamw_step, es_step
from src.finetune import (NSMCDataset, calc_loss_batch, last_token_logits, load_sentiment_jsonl,
                          prepare_for_classification)
from src.utils import set_seed


SEED = 42
BATCH_SIZE = 16
DIRECTIONS = 8
WEIGHT_DECAY = 0.1
ES_LR = 0.001
ES_SIGMA = 0.001


def train(model, data, step, *, max_steps=None, seconds=None, batch_size=BATCH_SIZE):
    # Both methods see the same shuffle order and use deterministic, dropout-free forwards.
    model.eval()
    loader = DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(SEED))
    start = perf_counter()
    for steps, (ids, labels) in enumerate(training_batches(loader), start=1):
        step(ids, labels)
        elapsed = perf_counter() - start
        if steps == max_steps or (seconds is not None and elapsed >= seconds):
            return steps, elapsed


@torch.no_grad()
def report_validation(name, model, val_loader, pad):
    model.eval()
    total_loss = 0.
    correct = 0
    count = 0
    for ids, labels in val_loader:
        logits = last_token_logits(model, ids, pad)
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        count += labels.numel()
    print(f"{name}: val loss {total_loss / count:.6f}, accuracy {correct}/{count} ({100 * correct / count:.3f}%)",
          flush=True)


def prepare_light_sentiment():
    torch.set_num_threads(8)
    print(f"Preparing Light backbone (PyTorch {torch.__version__}, CPU threads {torch.get_num_threads()})", flush=True)
    backbone, tokenizer = light_backbone()
    set_seed(SEED)
    initial = prepare_for_classification(backbone).eval()
    initial.zero_grad(set_to_none=True)
    pad = tokenizer.get_pad_id()
    length = LIGHT_CONFIG["context_length"]
    print("Encoding 4,000 training reviews and the validation split", flush=True)
    train_rows = load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_train.jsonl", limit=4000)
    val_rows = load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_val.jsonl")
    train_data = NSMCDataset(train_rows, tokenizer, length, pad)
    val_loader = DataLoader(NSMCDataset(val_rows, tokenizer, length, pad), batch_size=64)
    print(f"Trainable parameters: {sum(p.numel() for p in initial.parameters() if p.requires_grad):,}", flush=True)
    return initial, train_data, val_loader, pad


def fit_adam(model, train_data, pad, *, max_steps=None, seconds=None):
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=5e-4, weight_decay=WEIGHT_DECAY)

    def adam_step(ids, labels):
        optimizer.zero_grad()
        calc_loss_batch(ids, labels, model, "cpu", pad).backward()
        optimizer.step()

    return train(model, train_data, adam_step, max_steps=max_steps, seconds=seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--es-steps", type=int, help="use a fixed number of ES updates")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--match-es-time", action="store_true",
                      help="run ES for three epochs (or --es-steps), then give AdamW the measured time")
    mode.add_argument("--es-adamw-only", action="store_true",
                      help="run only ES with AdamW updates for three epochs (or --es-steps)")
    args = parser.parse_args()
    if args.es_steps is not None and args.es_steps <= 0:
        parser.error("--es-steps must be positive")

    initial, train_data, val_loader, pad = prepare_light_sentiment()
    report_validation("Initial", initial, val_loader, pad)

    def run_adam(*, max_steps=None, seconds=None):
        adam = deepcopy(initial)
        steps, elapsed = fit_adam(adam, train_data, pad, max_steps=max_steps, seconds=seconds)
        print(f"AdamW: {steps} updates, {elapsed:.3f} s, {steps} forwards, {steps} backwards", flush=True)
        report_validation("AdamW", adam, val_loader, pad)
        return elapsed

    def run_es(*, max_steps=None, seconds=None):
        es = deepcopy(initial)
        params = [p for p in es.parameters() if p.requires_grad]
        noise_rng = torch.Generator().manual_seed(SEED)
        options = dict(directions=DIRECTIONS, sigma=ES_SIGMA, generator=noise_rng)
        optimizer = torch.optim.AdamW(params, lr=ES_LR, weight_decay=WEIGHT_DECAY) if args.es_adamw_only else None

        def update_es(ids, labels):
            def loss():
                return calc_loss_batch(ids, labels, es, "cpu", pad)

            if optimizer is None:
                es_step(params, loss, lr=ES_LR, weight_decay=WEIGHT_DECAY, **options)
            else:
                es_adamw_step(optimizer, loss, **options)

        steps, elapsed = train(es, train_data, update_es, max_steps=max_steps, seconds=seconds)
        name = "ES+AdamW" if args.es_adamw_only else "ES"
        print(f"{name}: {steps} updates, {elapsed:.3f} s, {steps * DIRECTIONS * 2} forwards, 0 backwards", flush=True)
        report_validation(name, es, val_loader, pad)
        return elapsed

    three_epochs = 3 * (len(train_data) // BATCH_SIZE)
    if args.es_adamw_only:
        run_es(max_steps=args.es_steps or three_epochs)
    elif args.match_es_time:
        budget = run_es(max_steps=args.es_steps or three_epochs)
        run_adam(seconds=budget)
    else:
        budget = run_adam(max_steps=three_epochs)
        run_es(max_steps=args.es_steps, seconds=budget if args.es_steps is None else None)


if __name__ == "__main__":
    main()
