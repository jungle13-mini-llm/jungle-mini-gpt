"""Compare greedy generation with and without a request-local KV cache on CPU."""
import argparse
from statistics import median
from time import perf_counter

import torch

from compare_light_loop import ROOT, load_light_data, run
from src.bpe import BPETokenizer
from src.configs import BASIC_CONFIG, BASIC_DATA, LIGHT_CONFIG, assert_vocab_match
from src.model import GPTModel, generate_text_simple
from src.train import load_checkpoint


PROMPT = "이 영화는"
NEW_TOKENS = 40


@torch.inference_mode()
def compare(name, model, tokenizer):
    model.eval()
    inputs = torch.tensor([tokenizer.encode(PROMPT)], dtype=torch.long)
    context = model.pos_emb.num_embeddings

    def generate(use_cache):
        return generate_text_simple(model, inputs, NEW_TOKENS, context, use_cache=use_cache)

    # Warm both modes. Each timed call generates all tokens with a fresh request.
    generate(False)
    generate(True)
    rates = {False: [], True: []}
    matches = []
    for trial in range(6):
        outputs = {}
        for use_cache in ((False, True) if trial % 2 == 0 else (True, False)):
            start = perf_counter()
            output = generate(use_cache)
            elapsed = perf_counter() - start
            outputs[use_cache] = output[0, inputs.size(1):]
            assert outputs[use_cache].numel() == NEW_TOKENS
            rates[use_cache].append(NEW_TOKENS / elapsed)
        matches.append(int((outputs[False] == outputs[True]).sum().item()))

    off, on = median(rates[False]), median(rates[True])
    print(f"{name}: prompt={inputs.size(1)} tokens, generated={NEW_TOKENS}, "
          f"matched IDs per pair={matches}, off={off:.3f} tok/s, on={on:.3f} tok/s, "
          f"speedup={on / off:.3f}x", flush=True)
    for use_cache in (False, True):
        print(f"  cache={use_cache}: {tokenizer.decode(outputs[use_cache].tolist())!r}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", action="store_true", help="measure RSS and retained KV separately from speed (requires psutil)")
    args = parser.parse_args()
    if args.memory:
        from kv_cache_memory import compare_memory

        def benchmark(name, model, tokenizer):
            compare_memory(name, model, tokenizer.encode(PROMPT), NEW_TOKENS)
    else:
        benchmark = compare
    torch.set_num_threads(8)
    print(f"PyTorch {torch.__version__}, CPU threads={torch.get_num_threads()}, prompt={PROMPT!r}", flush=True)
    basic_tokenizer = BPETokenizer().load(ROOT / BASIC_DATA["vocab_path"])
    assert_vocab_match(BASIC_CONFIG, basic_tokenizer)
    basic = load_checkpoint(GPTModel(BASIC_CONFIG), None, ROOT / "data/basic_ckpt.pth", "cpu")
    benchmark("Basic ABCD", basic, basic_tokenizer)

    tokenizer, train_data, val_loader = load_light_data()
    for order in ("ABCD", "ABCD" * 4):
        model = run(order, train_data, val_loader, LIGHT_CONFIG["emb_dim"])
        benchmark(f"Light {order}", model, tokenizer)


if __name__ == "__main__":
    main()
