"""Compare full Light BPE training with Python and NumPy pair counts."""
import argparse
import platform
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import bpe
from configs import LIGHT_DATA


def numpy_count_array(ids):
    # All Light token IDs are smaller than the configured vocabulary size.
    base = LIGHT_DATA["vocab_size"]
    tokens = np.asarray(ids, dtype=np.intp)
    pair_ids = tokens[:-1] * base + tokens[1:]
    return np.bincount(pair_ids)


def numpy_pair_counts(ids):
    base = LIGHT_DATA["vocab_size"]
    counts = numpy_count_array(ids)
    present = np.flatnonzero(counts)
    return {
        divmod(key, base): count
        for key, count in zip(present.tolist(), counts[present].tolist())
    }


def numpy_select_merge_pair(ids):
    counts = numpy_count_array(ids)
    if counts.size == 0:
        return None
    # The first maximum has the lexicographically smallest (left, right) IDs.
    key = int(counts.argmax())
    if counts[key] < 2:
        return None
    return divmod(key, LIGHT_DATA["vocab_size"])


def train_light(corpus, name):
    tokenizer = bpe.BPETokenizer(LIGHT_DATA["vocab_size"])
    start = perf_counter()
    tokenizer.train(corpus)
    seconds = perf_counter() - start
    print(f"{name}: {seconds:.4f} s", flush=True)
    return tokenizer, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--argmax", action="store_true", help="compare NumPy dictionary selection with array argmax")
    args = parser.parse_args()
    corpus = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")[:LIGHT_DATA["chars"]]
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, {len(corpus)} characters")
    if args.argmax:
        with patch.object(bpe, "get_pair_counts", numpy_pair_counts):
            baseline, baseline_time = train_light(corpus, "NumPy + dict/max")
        with patch.object(bpe, "_select_merge_pair", numpy_select_merge_pair):
            candidate, candidate_time = train_light(corpus, "NumPy + argmax")
    else:
        baseline, baseline_time = train_light(corpus, "Python")
        with patch.object(bpe, "get_pair_counts", numpy_pair_counts):
            candidate, candidate_time = train_light(corpus, "NumPy")

    reference = bpe.BPETokenizer().load(ROOT / LIGHT_DATA["vocab_path"])
    for name in ("merges", "id_to_token", "token_to_id"):
        expected = getattr(baseline, name)
        same = expected == getattr(candidate, name)
        matches_reference = expected == getattr(reference, name)
        print(f"{name} ({len(expected)}): baseline == candidate: {same}, baseline == reference: {matches_reference}")
        if not (same and matches_reference):
            raise AssertionError(f"Tokenizer mismatch: {name}")
    print(f"Time saved: {baseline_time - candidate_time:.4f} s ({(1 - candidate_time / baseline_time):.2%})")
    print(f"Speedup: {baseline_time / candidate_time:.3f}x")


if __name__ == "__main__":
    main()
