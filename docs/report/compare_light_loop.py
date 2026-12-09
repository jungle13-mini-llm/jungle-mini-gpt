"""Measure Light models with independent blocks and repeated groups of blocks."""
import argparse
import math
import sys
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.bpe import BPETokenizer
from src.configs import LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN, assert_vocab_match
from src.dataset import GPTDatasetV1
from src.model import FFN_ACTIVATIONS, GPTModel, TransformerBlock, generate_text_simple
from src.train import calc_loss_batch, warmup_cosine_scheduler
from src.utils import count_parameters, set_seed


BLOCK_ORDERS = ("AB", "AA", "AAA", "AAAA", "ABCD", "ABAB", "ABCD" * 4, "ABCDEFGHIJKLMNOP")


def training_batches(loader):
    if not len(loader):
        raise ValueError("Training requires at least one full batch")
    while True:
        yield from loader


def build_model(block_order, width, activation="gelu", *, tie_word_embeddings=False):
    config = {**LIGHT_CONFIG, "emb_dim": width, "activation": activation,
              "tie_word_embeddings": tie_word_embeddings}
    model = GPTModel(config)
    blocks = dict(zip("AB", model.trf_blocks))
    # Extra blocks must not change the starting RNG state for training dropout.
    with torch.random.fork_rng(devices=[]):
        for name in block_order:
            if name not in blocks:
                blocks[name] = TransformerBlock(config)
    model.trf_blocks = torch.nn.Sequential(*(blocks[name] for name in block_order))
    return model


@torch.no_grad()
def validation_loss(model, val_loader):
    model.eval()
    loss_sum = 0.0
    token_count = 0
    for inputs, targets in val_loader:
        loss_sum += calc_loss_batch(inputs, targets, model, "cpu").item() * targets.numel()
        token_count += targets.numel()
    return loss_sum / token_count, token_count


def report_loss(model, val_loader, block_order, width, steps, tokens_seen, elapsed):
    loss, token_count = validation_loss(model, val_loader)
    print(f"{block_order}, width {width}: {count_parameters(model):,} params, {steps} steps, "
          f"{tokens_seen:,} training tokens, {elapsed:.4f} s, {tokens_seen / elapsed:,.1f} tokens/s, "
          f"val loss {loss:.6f} over {token_count} tokens", flush=True)


def evaluate_extra_loops(model, val_loader, block_order, loops):
    trained_blocks = model.trf_blocks
    try:
        model.trf_blocks = torch.nn.Sequential(*(list(trained_blocks) * loops))
        loss, tokens = validation_loss(model, val_loader)
        print(f"Trained {block_order}, inference {block_order} x {loops}: {count_parameters(model):,} params, "
              f"val loss {loss:.6f} over {tokens} tokens", flush=True)
    finally:
        model.trf_blocks = trained_blocks


def run(block_order, train_data, val_loader, width, seconds=None, also_at_seconds=None, *,
        lr_schedule="fixed", activation="gelu", tie_word_embeddings=False):
    set_seed(42)
    model = build_model(block_order, width, activation, tie_word_embeddings=tie_word_embeddings)
    named_blocks = dict(zip(block_order, model.trf_blocks, strict=True))
    assert len(set(named_blocks.values())) == len(named_blocks)
    assert all(block is named_blocks[name] for name, block in zip(block_order, model.trf_blocks))
    print(f"Training {block_order}: {len(named_blocks)} distinct blocks, {len(model.trf_blocks)} passes, "
          f"{lr_schedule} LR, {activation} activation, tie_word_embeddings={tie_word_embeddings}", flush=True)
    train_loader = DataLoader(
        train_data, batch_size=LIGHT_TRAIN["batch_size"], shuffle=True,
        drop_last=True, generator=torch.Generator().manual_seed(42),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LIGHT_TRAIN["learning_rate"], weight_decay=LIGHT_TRAIN["weight_decay"],
    )
    epoch_steps = len(train_loader) * LIGHT_TRAIN["num_epochs"]
    scheduler = None
    if lr_schedule == "warmup-cosine":
        scheduler = warmup_cosine_scheduler(
            optimizer, epoch_steps, LIGHT_TRAIN["warmup_steps"], LIGHT_TRAIN["min_lr_ratio"],
        )
    elif lr_schedule != "fixed":
        raise ValueError(f"Unknown learning rate schedule: {lr_schedule}")
    model.train()
    steps = 0
    tokens_seen = 0
    target_steps = epoch_steps if seconds is None else None
    target_seconds = seconds if seconds is not None else also_at_seconds
    fixed_step_model = None
    start = perf_counter()
    for inputs, targets in training_batches(train_loader):
        optimizer.zero_grad()
        loss = calc_loss_batch(inputs, targets, model, "cpu")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), LIGHT_TRAIN["grad_clip"])
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        steps += 1
        tokens_seen += targets.numel()
        pause = perf_counter()
        elapsed = pause - start
        reached_steps = steps == target_steps
        reached_time = target_seconds is not None and elapsed >= target_seconds
        if not (reached_steps or reached_time):
            continue
        # Validation must not advance the training dropout RNG or the training clock.
        with torch.random.fork_rng(devices=[]):
            report_loss(model, val_loader, block_order, width, steps, tokens_seen, elapsed)
        if reached_time:
            target_seconds = None
        if reached_steps:
            target_steps = None
            fixed_step_model = model if target_seconds is None else deepcopy(model)
        if target_steps is None and target_seconds is None:
            return model if fixed_step_model is None else fixed_step_model
        model.train()
        start += perf_counter() - pause


@torch.inference_mode()
def time_generation(model, tokenizer, prompt):
    context = LIGHT_CONFIG["context_length"]
    start = perf_counter()
    inputs = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    model_start = perf_counter()
    first = generate_text_simple(model, inputs, 1, context)
    first_ready = perf_counter()
    output = generate_text_simple(model, first, 39, context)
    end = perf_counter()
    assert output.shape[1] == inputs.shape[1] + 40
    return (first_ready - start) * 1000, (first_ready - model_start) * 1000, 39 / (end - first_ready)


def compare_inference(models, tokenizer):
    prompt = "이 영화는"
    print(f"Prompt {prompt!r}, {len(tokenizer.encode(prompt))} tokens", flush=True)
    for model in models.values():
        time_generation(model, tokenizer, prompt)
    samples = {name: [] for name in models}
    for trial in range(6):
        for name in (models if trial % 2 == 0 else reversed(models)):
            samples[name].append(time_generation(models[name], tokenizer, prompt))
    for name, rows in samples.items():
        ttft, model_only, rate = map(median, zip(*rows))
        print(f"{name}: TTFT {ttft:.4f} ms, model-only {model_only:.4f} ms, decode {rate:.3f} tokens/s")


def load_light_data():
    tokenizer = BPETokenizer().load(ROOT / LIGHT_DATA["vocab_path"])
    assert_vocab_match(LIGHT_CONFIG, tokenizer)
    ctx = LIGHT_CONFIG["context_length"]
    chars = LIGHT_DATA["chars"]
    train_text = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")[:chars]
    val_text = (ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")[:chars // 10]
    train_data = GPTDatasetV1(train_text, tokenizer, ctx, ctx)
    val_data = GPTDatasetV1(val_text, tokenizer, ctx, ctx)
    val_loader = DataLoader(val_data, batch_size=LIGHT_TRAIN["batch_size"])
    return tokenizer, train_data, val_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+", choices=BLOCK_ORDERS, help="block orders to train in sequence")
    parser.add_argument("--width", type=int, default=LIGHT_CONFIG["emb_dim"], help="embedding width")
    parser.add_argument("--activation", choices=FFN_ACTIVATIONS, default="gelu", help="feed-forward activation")
    parser.add_argument("--tie-word-embeddings", action="store_true", help="share input and output token weights")
    parser.add_argument("--lr-schedule", choices=("fixed", "warmup-cosine"), default="fixed",
                        help="warmup-cosine follows the epoch budget and holds the final LR after it")
    parser.add_argument("--seconds", type=float, help="train to this wall-clock budget instead of the epoch limit")
    parser.add_argument("--compare-inference", action="store_true", help="compare warm greedy decoding for AB/100 and AAAA/128")
    parser.add_argument("--measure-generation", action="store_true", help="measure greedy decoding for the selected models")
    parser.add_argument("--also-at-seconds", type=float, help="also evaluate at this training time on the same trajectory")
    parser.add_argument("--eval-loops", type=int, help="also evaluate the trained block sequence repeated this many times")
    args = parser.parse_args()
    if args.compare_inference and (args.model or args.seconds is not None or args.also_at_seconds is not None
                                   or args.measure_generation or args.eval_loops is not None
                                   or args.width != LIGHT_CONFIG["emb_dim"]):
        parser.error("--compare-inference uses fixed models, widths and training steps")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("seconds must be finite and positive")
    if args.also_at_seconds is not None and (args.seconds is not None or not math.isfinite(args.also_at_seconds)
                                             or args.also_at_seconds <= 0):
        parser.error("--also-at-seconds requires a positive finite time and a fixed-step run")
    if args.width <= 0 or args.width % LIGHT_CONFIG["n_heads"] != 0:
        parser.error("width must be positive and divisible by the Light attention head count")
    if args.eval_loops is not None and args.eval_loops < 1:
        parser.error("--eval-loops must be positive")
    torch.set_num_threads(8)
    print(f"PyTorch {torch.__version__}, CPU threads {torch.get_num_threads()}", flush=True)
    tokenizer, train_data, val_loader = load_light_data()
    print(f"Training windows: {len(train_data)}, validation windows: {len(val_loader.dataset)}", flush=True)
    if args.compare_inference:
        models = {order: run(order, train_data, val_loader, width, lr_schedule=args.lr_schedule,
                             activation=args.activation, tie_word_embeddings=args.tie_word_embeddings)
                  for order, width in (("AB", 100), ("AAAA", 128))}
        compare_inference(models, tokenizer)
        return
    models = {}
    for order in args.model or ["AB", "AA"]:
        model = run(order, train_data, val_loader, args.width, args.seconds, args.also_at_seconds,
                    lr_schedule=args.lr_schedule, activation=args.activation, tie_word_embeddings=args.tie_word_embeddings)
        if args.eval_loops is not None:
            evaluate_extra_loops(model, val_loader, order, args.eval_loops)
        if args.measure_generation:
            models[order] = model
    if models:
        compare_inference(models, tokenizer)


if __name__ == "__main__":
    main()
