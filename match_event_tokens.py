"""Build and match a train-only vocabulary of recurring retail events."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel

from journeys import ACTIONS, event_token, load
from model import ACTION_PHRASES, BASE, is_validation


def build_vocabulary(data, size, min_count):
    journeys = [events for key, events in data["journeys"].items() if not is_validation(key)]
    frequency = Counter(event_token(event) for events in journeys for event in events)
    recurring = sorted((token for token, count in frequency.items() if len(token) > 1 and count >= min_count),
                       key=lambda token: (-frequency[token], token))
    tokens = [(action,) for action in ACTIONS] + recurring[:size - len(ACTIONS)]
    index = {token: i for i, token in enumerate(tokens)}
    counts = np.zeros((len(tokens), len(tokens)), dtype=np.int64)
    for events in journeys:
        sequence = [index.get(event_token(event), index[(event["action"],)]) for event in events]
        for first, second in zip(sequence, sequence[1:]):
            counts[first, second] += 1
    return tokens, counts, frequency


def describe_token(token, prices):
    action, *detail = token
    phrase = ACTION_PHRASES[action]
    if not detail:
        return phrase
    kind, *ids = detail
    description = f"{phrase}, {kind} " + " ".join(key[:12] for key in ids)
    if kind == "sku" and len(ids) == 1 and prices.get(ids[0]) is not None:
        description += f", price bucket {prices[ids[0]]}"
    return description


def match(conditional, observed, prevalence, rng, restarts, proposals):
    """Refine a permutation by scoring only rows and columns affected by a swap."""
    size = len(observed)
    weights = prevalence[:, None] / size

    def score(matrix):
        return float(np.sum(weights * (matrix - observed) ** 2))

    best_order, best_score = None, float("inf")
    for _ in range(restarts):
        order = rng.permutation(size)
        matrix = conditional[np.ix_(order, order)]
        errors = weights * (matrix - observed) ** 2
        for first, second in rng.integers(0, size, size=(proposals, 2)):
            if first == second:
                continue
            pair = [first, second]
            reverse = pair[::-1]
            rows = matrix[reverse, :].copy()
            rows[:, pair] = rows[:, reverse]
            cols = matrix[:, reverse]
            row_errors = weights[pair] * (rows - observed[pair, :]) ** 2
            col_errors = weights * (cols - observed[:, pair]) ** 2
            col_errors[pair, :] = 0
            old_cols = errors[:, pair].copy()
            old_cols[pair, :] = 0
            if row_errors.sum() + col_errors.sum() < errors[pair, :].sum() + old_cols.sum():
                matrix[:, pair] = cols
                matrix[pair, :] = rows
                errors[:, pair] = col_errors
                errors[pair, :] = row_errors
                order[pair] = order[reverse]
        value = score(matrix)
        if value < best_score:
            best_order, best_score = order, value
    return best_order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/journeys.json"))
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--output", type=Path, default=Path("artifacts/event-match.json"))
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--restarts", type=int, default=6)
    parser.add_argument("--proposals", type=int, default=12000)
    args = parser.parse_args()
    if not len(ACTIONS) <= args.size <= 512 or min(args.min_count, args.restarts, args.proposals) < 1:
        parser.error("size must be 8–512 and minimum count, restarts, and proposals must be positive")
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    data = load(args.data)
    tokens, counts, frequency = build_vocabulary(data, args.size, args.min_count)
    totals = counts.sum(axis=1)
    if not totals.sum():
        parser.error("the training split contains no transitions")
    observed = counts / np.maximum(totals[:, None], 1)
    prevalence = totals / totals.sum()
    model = GPT2LMHeadModel.from_pretrained(args.base).eval()
    with torch.inference_mode():
        eos = model.config.eos_token_id
        logits = model(input_ids=torch.tensor([[eos]]), use_cache=False).logits[0, 0]
        for special in {eos, model.config.bos_token_id, model.config.pad_token_id} - {None}:
            logits[special] = -torch.inf
        pool = logits.topk(512).indices.numpy()
        ids = rng.choice(pool, len(tokens), replace=False)
        logits = model(input_ids=torch.tensor(ids)[:, None], use_cache=False).logits[:, 0]
        full = logits.float().softmax(-1)[:, ids].numpy().astype(np.float64)
    retained = full.sum(axis=1)
    conditional = full / retained[:, None]
    order = match(conditional, observed, prevalence, rng, args.restarts, args.proposals)
    shuffled = rng.permutation(order)
    while np.any(shuffled == order):
        shuffled = rng.permutation(order)

    def describe_assignment(permutation):
        fitted = conditional[np.ix_(permutation, permutation)]
        return dict(token_ids=ids[permutation].tolist(), retained_mass=retained[permutation].tolist(),
                    row_mse=((fitted - observed) ** 2).mean(axis=1).tolist(),
                    mse=float(prevalence @ ((fitted - observed) ** 2).mean(axis=1)))

    matched = describe_assignment(order)
    control = describe_assignment(shuffled)
    prices = {p["id"]: p.get("price") for p in data["catalog"]}
    report = dict(actions=list(ACTIONS), tokens=tokens, phrases=[describe_token(t, prices) for t in tokens],
                  counts=counts.tolist(), token_counts=[frequency[t] for t in tokens],
                  training_events=sum(frequency.values()), base=args.base, seed=args.seed,
                  pools=[dict(matched=matched, shuffled=control)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(tokens)} tokens, {sum(frequency[t] for t in tokens[len(ACTIONS):]):,} recurring events "
          f"out of {sum(frequency.values()):,}. MSE {matched['mse']:.6f} matched, {control['mse']:.6f} shuffled.")


if __name__ == "__main__":
    main()
