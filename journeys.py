"""Prepare a bounded Coveo extract and encode action-start metadata."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ACTIONS = ("session_start", "browse", "search", "click", "add_to_cart",
           "remove_from_cart", "purchase", "session_end")
DIMS = 64
PAGE_DIMS = 16
METADATA_DIMS = DIMS + 3 + PAGE_DIMS
CONTEXT = 64
PRODUCT_ACTIONS = {"click", "add_to_cart", "remove_from_cart", "purchase"}


def hashed(value, size):
    result = np.zeros(size, dtype=np.float32)
    if value:
        for word in value.casefold().split():
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            for offset in range(0, 8, 2):
                result[digest[offset] % size] += 1 if digest[offset + 1] % 2 else -1
        result /= max(1, np.linalg.norm(result))
    return result


def dense(values, size):
    result = np.zeros(size, dtype=np.float32)
    for index, value in enumerate(values):
        result[index % size] += value * (-1 if index // size % 2 else 1)
    return result / max(1e-8, np.linalg.norm(result))


def product_features(product):
    result = np.zeros(DIMS, dtype=np.float32)
    result[:24] = dense(product.get("description", []), 24)
    result[24:40] = dense(product.get("image", []), 16)
    result[40:51] = hashed(product.get("category", ""), 11)
    if product.get("price") is not None:
        result[51] = min(float(product["price"]) / 10, 2)
    result[52:] = hashed(product["id"], 12)
    return result / max(1e-8, np.linalg.norm(result))


def event_features(event, products):
    vector = np.zeros(DIMS, dtype=np.float32)
    if "prototype" in event:
        return np.asarray(event["prototype"], dtype=np.float32)
    items = [products[item] for item in event.get("items", []) if item in products]
    if items:
        return np.mean(items, axis=0)
    if event["action"] == "search" and event.get("query"):
        return dense(event["query"], DIMS)
    return hashed(event.get("page") or event.get("text", ""), DIMS)


def profile_step(profile, action, features):
    signal = np.concatenate((np.eye(len(ACTIONS), dtype=np.float32)[action], features))
    return profile * 0.9 + signal * 0.1


def event_token(event):
    action = event["action"]
    if event.get("items"):
        return (action, "sku", *sorted(event["items"]))
    if event.get("query"):
        query = np.asarray(event["query"], dtype="<f4")
        return (action, "query", hashlib.sha256(query.tobytes()).hexdigest()[:16])
    if event.get("page"):
        return (action, "page", event["page"])
    return (action,)


def encode(events, products, vocabulary=None):
    profile = np.zeros(len(ACTIONS) + DIMS, dtype=np.float32)
    rows = []
    for event in events:
        action = ACTIONS.index(event["action"])
        features = event_features(event, products)
        profile = profile_step(profile, action, features)
        gap = event.get("gap")
        time = [math.log1p(gap) / 16 if gap is not None else 0, float(gap is None)]
        page = hashed(event.get("page", ""), PAGE_DIMS)
        group_size = math.log1p(len(event.get("items", [])))
        metadata = np.concatenate((features, time, [group_size], page), dtype=np.float32)
        token = action if vocabulary is None else vocabulary.get(event_token(event), action)
        rows.append((token, metadata, profile))
    return rows


def append_event(events, action, timestamp, **metadata):
    if events and timestamp < events[-1]["at"]:
        raise ValueError("Actions must be in chronological order.")
    gap = (timestamp - events[-1]["at"]) / 1000 if events else None
    events.append(dict(action=action, at=timestamp, gap=gap, **metadata))


def load(path):
    with open(path, encoding="utf-8") as source:
        return json.load(source)


def prepare(source, browse_rows, search_rows):
    sessions = defaultdict(list)
    counts = Counter()
    mapping = {"detail": "click", "add": "add_to_cart", "remove": "remove_from_cart",
               "purchase": "purchase"}
    with (source / "browsing_train.csv").open(newline="", encoding="utf-8") as file:
        for row in itertools.islice(csv.DictReader(file), browse_rows):
            action = "browse" if row["event_type"] == "pageview" else mapping.get(row["product_action"])
            if action is None:
                continue
            sku = row["product_sku_hash"]
            counts.update([sku] if sku else [])
            sessions[row["session_id_hash"]].append(
                (int(row["server_timestamp_epoch_ms"]), action,
                 {"items": [sku] if sku else [], "page": row["hashed_url"]}))
        # The last sampled session may have been cut in the middle.
        if len(sessions) > 1:
            del sessions[next(reversed(sessions))]
    with (source / "search_train.csv").open(newline="", encoding="utf-8") as file:
        header = next(file)
        for line in itertools.islice(file, search_rows):
            session = line.split(",", 1)[0]
            if session not in sessions:
                continue
            row = next(csv.DictReader([header, line]))
            sessions[session].append((int(row["server_timestamp_epoch_ms"]), "search",
                                      {"query": json.loads(row["query_vector"] or "[]") or []}))
    catalog = {sku: {"id": sku, "name": "SKU " + sku[:8].upper()} for sku in counts}
    with (source / "sku_to_content.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            sku = row["product_sku_hash"]
            if sku in catalog:
                catalog[sku].update(
                    description=json.loads(row["description_vector"] or "[]") or [],
                    image=json.loads(row["image_vector"] or "[]") or [],
                    category=row["category_hash"], price=float(row["price_bucket"]) if row["price_bucket"] else None)
    journeys = {}
    for key, source_events in sessions.items():
        source_events.sort(key=lambda entry: entry[0])
        events = []
        append_event(events, "session_start", source_events[0][0])
        for timestamp, action, metadata in source_events:
            append_event(events, action, timestamp, **metadata)
        append_event(events, "session_end", source_events[-1][0])
        journeys[key] = events
    return {"journeys": journeys, "catalog": list(catalog.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("SIGIR-ecom-data-challenge/train"))
    parser.add_argument("--browse-rows", type=int, default=40_000)
    parser.add_argument("--search-rows", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/journeys.json"))
    args = parser.parse_args()
    data = prepare(args.source, args.browse_rows, args.search_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"Prepared {len(data['journeys']):,} journeys and {len(data['catalog']):,} SKUs.")
