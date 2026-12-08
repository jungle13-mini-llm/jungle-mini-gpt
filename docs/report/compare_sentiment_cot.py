"""Paired direct vs. rationale-first sentiment predictions using the frozen Basic GPT."""
import argparse
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.bpe import BPETokenizer
from src.configs import BASIC_CONFIG, BASIC_DATA, assert_vocab_match
from src.finetune import load_sentiment_jsonl
from src.model import GPTModel
from src.train import generate, load_checkpoint

LABELS = ("부정", "긍정")
REASON_LIMIT = 24


class SentimentPrompt:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.context = BASIC_CONFIG["context_length"]
        self.intro = tokenizer.encode("부정=0, 긍정=1.\n영화 리뷰: ")
        self.reason_prompt = torch.tensor([tokenizer.encode("\n이 리뷰의 판단 근거: ")])
        self.answer_prompt = torch.tensor([tokenizer.encode("\n최종 답(0 또는 1): ")])
        codes = [tokenizer.encode(code) for code in ("0", "1")]
        assert all(len(ids) == 1 for ids in codes) and codes[0] != codes[1]
        self.label_ids = [ids[0] for ids in codes]
        # Reserve the same room for both modes so each sees the same review tokens.
        self.review_limit = (self.context - len(self.intro) - self.reason_prompt.numel()
                             - REASON_LIMIT - self.answer_prompt.numel())
        assert self.review_limit > 0

    @torch.inference_mode()
    def predict(self, review, reason_first, diagnostics=None):
        review_ids = self.tokenizer.encode(review)
        inputs = torch.tensor([self.intro + review_ids[:self.review_limit]])
        reason_ids = None
        if reason_first:
            prefix = torch.cat((inputs, self.reason_prompt), dim=1)
            inputs = generate(self.model, prefix, REASON_LIMIT, self.context,
                              temperature=0.0, eos_id=self.tokenizer.get_eos_id())
            reason_ids = inputs[0, prefix.size(1):]
        inputs = torch.cat((inputs, self.answer_prompt), dim=1)
        scores = self.model(inputs)[0, -1, self.label_ids]
        label = LABELS[scores.argmax().item()]
        if diagnostics is not None:
            diagnostics.update(truncated=len(review_ids) > self.review_limit, reason_ids=reason_ids)
        return label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-reasons", action="store_true",
                        help="show the first three generated rationales for qualitative inspection")
    args = parser.parse_args()
    torch.set_num_threads(8)
    tokenizer = BPETokenizer().load(ROOT / BASIC_DATA["vocab_path"])
    assert_vocab_match(BASIC_CONFIG, tokenizer)
    model = load_checkpoint(GPTModel(BASIC_CONFIG), None, ROOT / "data/basic_ckpt.pth", "cpu").eval()
    predict = SentimentPrompt(model, tokenizer)
    rows = load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_val.jsonl", limit=800)
    assert len(rows) == 800
    print(f"PyTorch {torch.__version__}, {torch.get_num_threads()} CPU threads, "
          f"{len(rows)} paired reviews, {predict.review_limit} review tokens, up to {REASON_LIMIT} rationale tokens")
    for reason_first in (False, True):
        predict.predict("이 영화를 봤다.", reason_first)

    seconds = Counter()
    correct = Counter()
    predictions = {False: Counter(), True: Counter()}
    transitions = Counter()
    reason_lengths = Counter()
    clipped = 0
    for index, row in enumerate(rows):
        gold = LABELS[row["label"]]
        labels = {}
        for reason_first in ((False, True) if index % 2 == 0 else (True, False)):
            info = {}
            start = perf_counter()
            label = predict.predict(row["text"], reason_first, info)
            seconds[reason_first] += perf_counter() - start
            labels[reason_first] = label
            correct[reason_first] += label == gold
            predictions[reason_first][label] += 1
            if reason_first:
                clipped += info["truncated"]
                reason_ids = info["reason_ids"]
                reason_lengths[reason_ids.numel()] += 1
                if args.inspect_reasons and index < 3:
                    print(f"Sample {index + 1} generated rationale: {tokenizer.decode(reason_ids.tolist())!r}")
        transitions[(labels[False] == gold, labels[True] == gold)] += 1
        if index < 3:
            print(f"Sample {index + 1}: direct={labels[False]}, rationale-first={labels[True]}, gold={gold}")
    for mode, name in ((False, "direct"), (True, "rationale-first")):
        print(f"{name}: {correct[mode]}/{len(rows)} correct, {100 * correct[mode] / len(rows):.3f}%, "
              f"{1000 * seconds[mode] / len(rows):.4f} ms/review, predictions={dict(predictions[mode])}")
    print(f"Paired correctness (direct, rationale-first): {dict(transitions)}")
    print(f"Gold: {dict(Counter(LABELS[row['label']] for row in rows))}, truncated reviews: {clipped}, "
          f"generated rationale token counts: {dict(reason_lengths)}")


if __name__ == "__main__":
    main()
