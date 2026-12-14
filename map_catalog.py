"""Propagate a fictional catalog label along observed search-product links."""

import argparse
import csv
import heapq
import itertools
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from journeys import load

SEEDS = (
    ("Juniper Travel Mug", "A sage-green insulated travel mug with a locking lid."),
    ("Cairn Daypack", "A compact canvas daypack with a padded shoulder harness."),
    ("Alder Reading Lamp", "An adjustable bedside reading lamp with a warm matte finish."),
)
SKU_HASH = re.compile(r"[0-9a-f]{64}")


def observed_graph(path, sku_ids, row_limit):
    counts = defaultdict(lambda: [0, 0])
    with path.open(newline="", encoding="utf-8") as source:
        rows = itertools.islice(csv.DictReader(source), row_limit)
        for row in rows:
            clicked = set(SKU_HASH.findall(row["clicked_skus_hash"] or "")) & sku_ids
            if not clicked:
                continue
            shown = set(SKU_HASH.findall(row["product_skus_hash"] or "")) & sku_ids
            for pair in itertools.combinations(sorted(clicked), 2):
                counts[pair][0] += 1
            for first in clicked:
                for second in shown - clicked:
                    pair = tuple(sorted((first, second)))
                    counts[pair][1] += 1
    graph = defaultdict(dict)
    for (first, second), (co_click, shown_with_click) in counts.items():
        edge = (co_click, shown_with_click)
        graph[first][second] = graph[second][first] = edge
    return graph


def largest_component(graph):
    remaining = set(graph)
    largest = set()
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        component = {start}
        pending = [start]
        while pending:
            neighbors = remaining.intersection(graph[pending.pop()])
            remaining.difference_update(neighbors)
            component.update(neighbors)
            pending.extend(neighbors)
        if len(component) > len(largest):
            largest = component
    return largest


def best_paths(graph, start):
    routes = {start: (0.0, 0, 0, None)}
    pending = [(0.0, start)]
    while pending:
        cost, sku = heapq.heappop(pending)
        if cost != routes[sku][0]:
            continue
        _, hops, weak_links, _ = routes[sku]
        for neighbor, (co_clicks, shown_with_click) in graph.get(sku, {}).items():
            # A co-click is stronger evidence than a click on one item in a shared result list.
            edge_cost = 1 + 1 / co_clicks if co_clicks else 3 + 1 / shown_with_click
            candidate = (cost + edge_cost, hops + 1, weak_links + int(not co_clicks), sku)
            existing = routes.get(neighbor)
            if existing is None or candidate < existing:
                routes[neighbor] = candidate
                heapq.heappush(pending, (candidate[0], neighbor))
    return routes


def describe_mapping(sku_ids, graph, start, name, description):
    routes = best_paths(graph, start)
    products = {}
    for sku in sorted(sku_ids):
        route = routes.get(sku)
        if route is None:
            products[sku] = {"status": "unlinked"}
            continue
        _, hops, weak_links, parent = route
        if parent is None:
            products[sku] = dict(status="seed", name=name, description=description, hops=0)
            continue
        co_clicks, shown_with_click = graph[sku][parent]
        products[sku] = dict(status="mapped", name=f"{name} · {sku[:8].upper()}",
                             hops=hops, result_only_links=weak_links, via=parent,
                             co_clicks=co_clicks, shown_with_click=shown_with_click)
    return products


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/journeys.json"))
    parser.add_argument("--search", type=Path,
                        default=Path("SIGIR-ecom-data-challenge/train/search_train.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/graph-catalog.json"))
    parser.add_argument("--search-rows", type=int)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--sku", help="Optional exact SKU or an unambiguous SKU prefix.")
    parser.add_argument("--name")
    parser.add_argument("--description")
    args = parser.parse_args()
    if args.search_rows is not None and args.search_rows <= 0:
        parser.error("--search-rows must be positive")
    sku_ids = {product["id"] for product in load(args.data)["catalog"]}
    graph = observed_graph(args.search, sku_ids, args.search_rows)
    rng = random.Random(args.random_seed)
    if args.sku:
        matches = sorted(sku for sku in sku_ids if sku.startswith(args.sku.casefold()))
        if len(matches) != 1:
            parser.error("--sku must identify exactly one catalog product")
        start = matches[0]
    elif graph:
        start = rng.choice(sorted(largest_component(graph)))
    else:
        parser.error("No observed search links join SKUs in this catalog")
    default_name, default_description = rng.choice(SEEDS)
    if bool(args.name) != bool(args.description):
        parser.error("Provide both --name and --description to describe your own seed")
    name, description = args.name or default_name, args.description or default_description
    products = describe_mapping(sku_ids, graph, start, name, description)
    result = dict(seed=dict(sku=start, name=name, description=description), products=products)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(args.output)
    mapped = sum(product["status"] == "mapped" for product in products.values())
    print(f"{name} ({start[:8]}) mapped to {mapped:,} other SKUs; "
          f"{len(products) - mapped - 1:,} SKUs are unlinked.")


if __name__ == "__main__":
    main()
