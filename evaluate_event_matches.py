"""Measure next action and exact action-plus-SKU matches on the held-out window sample."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from journeys import ACTIONS, CONTEXT, DIMS, PRODUCT_ACTIONS, encode, load, product_features
from model import collate, is_validation, restore


def validation_windows(data, products, vocabulary):
    for key, events in data["journeys"].items():
        if is_validation(key):
            rows = encode(events, products, vocabulary)
            for offset in range(0, len(rows) - 1, CONTEXT):
                window = rows[offset:offset + CONTEXT + 1]
                yield window, events[offset + 1:offset + len(window)]


def evaluate(model, data, batch_size):
    from itertools import islice

    products = {p["id"]: product_features(p) for p in data["catalog"]}
    sku_ids = list(products)
    catalog = F.normalize(torch.as_tensor(np.stack(list(products.values()))), dim=-1)
    validation = list(islice(validation_windows(data, products, model.vocabulary), 128))
    action_hits = action_total = event_hits = event_total = 0
    recurring_hits = recurring_total = 0
    with torch.inference_mode():
        for offset in range(0, len(validation), batch_size):
            windows, targets = zip(*validation[offset:offset + batch_size])
            tokens, metadata, profiles, mask = collate(windows, "cpu")
            logits, forecasts, _ = model(tokens[:, :-1], metadata[:, :-1], profiles[:, :-1], mask[:, :-1])
            predicted = logits.argmax(-1)
            valid = mask[:, 1:]
            correct = predicted == model.token_actions[tokens[:, 1:]]
            recurring = valid & (tokens[:, :-1] >= len(ACTIONS))
            action_hits += (valid & correct).sum().item()
            action_total += valid.sum().item()
            recurring_hits += (recurring & correct).sum().item()
            recurring_total += recurring.sum().item()
            for row, events in enumerate(targets):
                for position, event in enumerate(events):
                    items = set(event.get("items", []))
                    if event["action"] not in PRODUCT_ACTIONS or not items or not items <= products.keys():
                        continue
                    event_total += 1
                    if correct[row, position]:
                        action = predicted[row, position]
                        vector = forecasts[row, position, action, :DIMS]
                        sku = sku_ids[(catalog @ vector).argmax().item()]
                        event_hits += int(items == {sku})
    return dict(action_hits=action_hits, action_total=action_total,
                event_hits=event_hits, event_total=event_total,
                recurring_hits=recurring_hits, recurring_total=recurring_total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--data", type=Path, default=Path("artifacts/journeys.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/event-match-metrics.json"))
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(2)
    data = load(args.data)
    results = {}
    for checkpoint in args.checkpoints:
        model, _ = restore(checkpoint)
        result = evaluate(model, data, args.batch_size)
        results[checkpoint.stem] = result
        print(checkpoint.stem, result, flush=True)
        del model
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
