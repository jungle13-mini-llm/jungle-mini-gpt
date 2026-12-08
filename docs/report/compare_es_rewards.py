"""Compare cross-entropy and macro-F1 rewards after supervised Light sentiment training."""
from copy import deepcopy

import torch
import torch.nn.functional as F

from compare_light_es import (BATCH_SIZE, DIRECTIONS, ES_LR, ES_SIGMA, SEED, WEIGHT_DECAY,
                              fit_adam, prepare_light_sentiment, train)
from src.es import es_adamw_step
from src.finetune import last_token_logits


REWARD_BATCH_SIZE = 200


def confusion_matrix(logits, labels):
    """Counts indexed by true class (row) and predicted class (column)."""
    predictions = logits.argmax(dim=1)
    return torch.bincount(2 * labels + predictions, minlength=4).reshape(2, 2)


def class_f1(counts):
    # The denominator is actual positives + predicted positives for each class.
    # When neither occurs, that class receives zero in the two-class average.
    return 2 * counts.diag().double() / (counts.sum(dim=0) + counts.sum(dim=1)).clamp_min(1)


@torch.no_grad()
def report_validation(name, model, loader, pad):
    model.eval()
    counts = torch.zeros(2, 2, dtype=torch.long)
    loss_sum = 0.0
    for ids, labels in loader:
        logits = last_token_logits(model, ids, pad)
        counts += confusion_matrix(logits, labels)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
    f1 = class_f1(counts)
    total = counts.sum().item()
    correct = counts.diag().sum().item()
    print(f"{name}: macro-F1 {f1.mean():.6f}, negative F1 {f1[0]:.6f}, positive F1 {f1[1]:.6f}, "
          f"accuracy {correct}/{total} ({100 * correct / total:.3f}%), CE {loss_sum / total:.6f}, "
          f"confusion {counts.tolist()}", flush=True)


def compare_reward(name, supervised, train_data, val_loader, pad):
    model = deepcopy(supervised).eval()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=ES_LR, weight_decay=WEIGHT_DECAY)
    noise_rng = torch.Generator().manual_seed(SEED)
    tied_pairs = 0
    flat_steps = 0

    def step(ids, labels):
        nonlocal tied_pairs, flat_steps
        scores = []

        def candidate_loss():
            logits = last_token_logits(model, ids, pad)
            if name == "macro-F1":
                reward = class_f1(confusion_matrix(logits, labels)).mean().item()
            else:
                reward = -F.cross_entropy(logits, labels).item()
            scores.append(reward)
            return -reward  # es_adamw_step minimizes the supplied scalar

        es_adamw_step(optimizer, candidate_loss, directions=DIRECTIONS, sigma=ES_SIGMA, generator=noise_rng)
        tied_pairs += sum(plus == minus for plus, minus in zip(scores[::2], scores[1::2]))
        flat_steps += int(min(scores) == max(scores))

    print(f"Training reward: {name}", flush=True)
    steps, elapsed = train(model, train_data, step, batch_size=REWARD_BATCH_SIZE,
                           max_steps=3 * (len(train_data) // REWARD_BATCH_SIZE))
    print(f"{name}: {steps} updates, {steps * DIRECTIONS * 2} candidate forwards, {elapsed:.3f} s, "
          f"tied mirrored pairs {tied_pairs}/{steps * DIRECTIONS}, "
          f"all candidates tied {flat_steps}/{steps} updates", flush=True)
    report_validation(name, model, val_loader, pad)


def main():
    supervised, train_data, val_loader, pad = prepare_light_sentiment()
    steps, elapsed = fit_adam(supervised, train_data, pad, max_steps=3 * (len(train_data) // BATCH_SIZE))
    print(f"Supervised AdamW: {steps} updates, {elapsed:.3f} s", flush=True)
    report_validation("Supervised start", supervised, val_loader, pad)
    for reward in ("negative CE", "macro-F1"):
        compare_reward(reward, supervised, train_data, val_loader, pad)


if __name__ == "__main__":
    main()
