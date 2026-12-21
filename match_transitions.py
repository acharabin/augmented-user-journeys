"""Match journey action transitions to pretrained GPT-2 token transitions."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel

from journeys import ACTIONS, load
from model import BASE, is_validation


def journey_counts(data):
    indices = {action: index for index, action in enumerate(ACTIONS)}
    counts = np.zeros((len(ACTIONS), len(ACTIONS)), dtype=int)
    for key, events in data["journeys"].items():
        if not is_validation(key):
            for first, second in zip(events, events[1:]):
                counts[indices[first["action"]], indices[second["action"]]] += 1
    return counts


def match_pool(model, ids, observed, prevalence, permutations, rng):
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor(ids)[:, None], use_cache=False).logits[:, 0]
        full = logits.float().softmax(-1)[:, ids].cpu().numpy()
    mass = full.sum(axis=1)
    conditional = full / mass[:, None]
    matrices = conditional[permutations[:, :, None], permutations[:, None, :]]
    row_mse = ((matrices - observed) ** 2).mean(axis=-1)
    scores = row_mse @ prevalence
    best = int(scores.argmin())
    shuffled = int(rng.choice(np.flatnonzero(np.arange(len(permutations)) != best)))

    def assignment(index):
        order = permutations[index]
        return dict(token_ids=ids[order].tolist(), matrix=matrices[index].tolist(),
                    retained_mass=mass[order].tolist(), row_mse=row_mse[index].tolist(),
                    mse=float(scores[index]))

    return dict(matched=assignment(best), shuffled=assignment(shuffled),
                permutation_mse_median=float(np.median(scores)))


def write_heatmaps(path, report):
    observed = np.array(report["observed"])
    prevalence = np.array(report["prevalence"])
    headings = "".join(f"<th scope='col'>{action.replace('_', ' ')}</th>" for action in ACTIONS)

    def heatmap(title, values, residual=False):
        rows = []
        for action, row, weight in zip(ACTIONS, values, prevalence):
            cells = []
            for value in row:
                hue = (12 if value > 0 else 221) if residual else 163
                alpha = min(1, abs(value)) if weight else 0
                label = f"{100 * value:+.0f} pp" if residual else f"{value:.0%}"
                cells.append(f"<td style='background:hsl({hue} 75% 42% / {alpha:.3f})'>"
                             f"{label if weight else '—'}</td>")
            rows.append(f"<tr><th scope='row'>{action.replace('_', ' ')}</th>{''.join(cells)}</tr>")
        return (f"<section><h2>{title}</h2><table><thead><tr><th>From ↓ / To →</th>"
                f"{headings}</tr></thead><tbody>{''.join(rows)}</tbody></table></section>")

    sections = []
    for index, pool in enumerate(report["pools"], 1):
        matched = pool["matched"]
        matrix = np.array(matched["matrix"])
        details = "".join(
            f"<tr><th scope='row'>{action.replace('_', ' ')}</th><td>{weight:.2%}</td>"
            f"<td>{token}</td><td>{mass:.3%}</td><td>{error if weight else '—'}</td></tr>"
            for action, weight, token, mass, error in zip(
                ACTIONS, prevalence, matched["token_ids"], matched["retained_mass"],
                (f"{value:.5f}" for value in matched["row_mse"]))
        )
        sections.append(
            f"<h2>Token pool {index}</h2><p>Weighted MSE {matched['mse']:.5f} matched · "
            f"{pool['shuffled']['mse']:.5f} shuffled · {pool['permutation_mse_median']:.5f} median permutation</p>"
            f"<div class='panels'>{heatmap('Observed journey', observed)}"
            f"{heatmap('Matched GPT-2', matrix)}{heatmap('GPT-2 minus observed', matrix-observed, True)}</div>"
            "<table><thead><tr><th>Action</th><th>Journey weight</th><th>GPT-2 token ID</th>"
            "<th>Retained probability</th><th>Row MSE</th></tr></thead>"
            f"<tbody>{details}</tbody></table>"
        )
    path.write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Journey transition matching</title><style>
body{background:#111827;color:#f1f5f9;font:15px system-ui;margin:24px}h2{font-size:1rem}
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:18px}
section{min-width:0;overflow:auto}section table{width:100%;table-layout:fixed}
section th{overflow-wrap:anywhere}section th[scope=row]{white-space:normal}
table{border-collapse:collapse;margin:8px 0 22px;font-size:.78rem}
th,td{padding:5px;border:1px solid #475569;text-align:right}th{font-weight:600}
th[scope=row]{white-space:nowrap}
</style><h1>Journey transition matching</h1>
<p>Rows are current actions and columns are next actions. GPT-2 probabilities are conditional on the
eight IDs in the pool. Retained probability shows their total mass before normalization.
A dash means the journey data supplied no outgoing transitions for that action.</p>"""
        + "".join(sections) + "</html>", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/journeys.json"))
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--output", type=Path, default=Path("artifacts/transition-match.json"))
    parser.add_argument("--pools", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.pools < 1:
        parser.error("--pools must be positive")
    torch.set_num_threads(4)
    rng = np.random.default_rng(args.seed)
    counts = journey_counts(load(args.data))
    totals = counts.sum(axis=1)
    if not totals.sum():
        parser.error("the training split has no transitions")
    observed = counts / np.maximum(totals[:, None], 1)
    prevalence = totals / totals.sum()
    permutations = np.array(list(itertools.permutations(range(len(ACTIONS)))))
    model = GPT2LMHeadModel.from_pretrained(args.base).eval()
    with torch.inference_mode():
        start = torch.tensor([[model.config.eos_token_id]])
        logits = model(input_ids=start, use_cache=False).logits[0, 0]
        for special in {model.config.bos_token_id, model.config.eos_token_id, model.config.pad_token_id} - {None}:
            logits[special] = -torch.inf
        candidates = logits.topk(512).indices.cpu().numpy()
    pools = []
    for index in range(args.pools):
        ids = rng.choice(candidates, size=len(ACTIONS), replace=False)
        pool = match_pool(model, ids, observed, prevalence, permutations, rng)
        pools.append(pool)
        print(f"Pool {index + 1}: matched {pool['matched']['mse']:.5f}, "
              f"shuffled {pool['shuffled']['mse']:.5f}", flush=True)
    report = dict(actions=list(ACTIONS), base=args.base, counts=counts.tolist(),
                  prevalence=prevalence.tolist(), observed=observed.tolist(), pools=pools, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_heatmaps(args.output.with_suffix(".html"), report)


if __name__ == "__main__":
    main()
