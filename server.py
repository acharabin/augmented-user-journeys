"""Local journey simulator and JSON inference endpoint."""

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from journeys import (ACTIONS, CONTEXT, DIMS, PRODUCT_ACTIONS, append_event, encode,
                      event_features, load, product_features)

ROOT = Path(__file__).resolve().parent


def softmax(logits):
    weights = np.exp(logits - np.max(logits))
    return weights / weights.sum()


class Simulator:
    def __init__(self, data, checkpoint, graph_catalog=None):
        self.journeys = data["journeys"]
        self.catalog = {product["id"]: product for product in data["catalog"]}
        if not self.journeys or not self.catalog:
            raise ValueError("Prepare an extract with at least one journey and product.")
        self.features = {key: product_features(value) for key, value in self.catalog.items()}
        self.ids = list(self.features)
        self.matrix = np.stack(list(self.features.values()))
        self.graph_products = {
            key: product for key, product in graph_catalog["products"].items() if key in self.catalog
        } if graph_catalog else {}
        self.graph_seed = graph_catalog["seed"] if self.graph_products else None
        if self.graph_seed and (
            self.graph_seed["name"], self.graph_seed["description"]
        ) == ("Juniper Travel Mug", "A sage-green insulated travel mug with a locking lid."):
            self.graph_seed = {**self.graph_seed, "image": "/assets/juniper-travel-mug.png"}
        self.photo_products = {
            product["id"]: product for product in load(ROOT / "assets" / "photo-catalog.json")
            if product["anchor"] in self.features
        }
        self.photo_ids = list(self.photo_products)
        self.features.update({
            key: self.features[product["anchor"]] for key, product in self.photo_products.items()
        })
        self.photo_matrix = np.stack([self.features[key] for key in self.photo_ids]) if self.photo_ids else None
        self.transitions = defaultdict(Counter)
        self.targets = defaultdict(Counter)
        return_gaps = []
        pages = {}
        for events in self.journeys.values():
            for previous, event in zip(events, events[1:]):
                action = event["action"]
                self.transitions[previous["action"]][action] += 1
                self.targets[action].update(event.get("items", []))
                if action == "browse" and event.get("page"):
                    pages.setdefault(event["page"], event)
                if action == "session_start" and event.get("gap") is not None:
                    return_gaps.append(event["gap"])
        self.return_gap = float(np.median(return_gaps)) if return_gaps else None
        self.pages = list(pages.values())
        self.page_matrix = np.stack([event_features(event, self.features) for event in self.pages]) if self.pages else None
        self.model = None
        self.label = "Coveo transition baseline"
        if checkpoint.exists():
            import torch
            from model import restore
            torch.set_num_threads(4)
            self.model, self.label = restore(checkpoint)

    def forecast(self, events):
        rows = encode(events, self.features, self.model.vocabulary if self.model is not None else None)
        if self.model is None:
            profile = rows[-1][2] if rows else np.zeros(len(ACTIONS) + DIMS)
            counts = self.transitions[events[-1]["action"]] if events else Counter()
            logits = np.log([counts[action] + 0.25 for action in ACTIONS])
            if events and events[-1]["action"] == "session_end":
                logits[ACTIONS.index("session_start")] = 0
            forecasts = []
            for action in ACTIONS:
                popular = self.targets[action].most_common(30)
                center = sum((self.features[key] * count for key, count in popular),
                             np.zeros(DIMS)) / max(1, sum(count for _, count in popular))
                gap = (self.return_gap or 0) if action == "session_start" else 10
                forecasts.append(np.r_[center + 3 * profile[len(ACTIONS):], math.log1p(gap) / 16])
            previous = rows[-2][2] if len(rows) > 1 else np.zeros_like(profile)
            return logits, np.stack(forecasts), profile, previous
        import torch
        from model import tensors
        if not rows:
            profile = np.zeros(self.model.profile.out_features, dtype=np.float32)
            return np.zeros(len(ACTIONS)), np.zeros((len(ACTIONS), DIMS + 1)), profile, profile
        with torch.inference_mode():
            inputs = (value.unsqueeze(0) for value in tensors(rows[-CONTEXT:], "cpu"))
            logits, forecasts, profiles = self.model(*inputs)
            profile = profiles[0, -1]
            previous = profiles[0, -2] if profiles.size(1) > 1 else torch.zeros_like(profile)
            return logits[0, -1].numpy(), forecasts[0, -1].numpy(), profile.numpy(), previous.numpy()

    def replay(self, user, additions):
        events = list(self.journeys.get(user, []))
        if not isinstance(additions, list):
            raise ValueError("Simulation events must be a list.")
        for item in additions:
            action = item["action"]
            if action not in self.allowed(events):
                raise ValueError("Start a session before recording storefront actions.")
            timestamp = int(item["at"])
            if not 0 <= timestamp <= 10**15:
                raise ValueError("Invalid action timestamp.")
            items = item.get("items", [])
            if not isinstance(items, list) or any(key not in self.features for key in items):
                raise ValueError("Select products from the reference catalog.")
            if action in PRODUCT_ACTIONS and not items and "prototype" not in item:
                raise ValueError("This action requires a product.")
            metadata = dict(items=items, text=str(item.get("text", ""))[:200],
                            page=str(item.get("page", ""))[:200])
            if "prototype" in item:
                vector = np.asarray(item["prototype"], dtype=np.float32)
                if vector.shape != (DIMS,) or not np.isfinite(vector).all() or np.max(np.abs(vector)) > 10:
                    raise ValueError("Invalid hypothesized metadata vector.")
                metadata.update(prototype=vector.tolist(), synthetic_id=str(item.get("synthetic_id", ""))[:32])
            append_event(events, action, timestamp, **metadata)
        return events

    @staticmethod
    def allowed(events):
        if not events or events[-1]["action"] == "session_end":
            return ("session_start",)
        return ACTIONS[1:]

    def predict(self, user, additions, category, mode, scope="reference"):
        if mode not in ("catalog", "hypothesis") or category not in ("", *ACTIONS):
            raise ValueError("Select a recognized action and inference mode.")
        scope = self.catalog_scope(scope)
        photo = scope == "photo"
        ids = self.photo_ids if photo else self.ids
        matrix = self.photo_matrix if photo else self.matrix
        products = self.photo_products if photo else self.catalog
        events = self.replay(user, additions)
        allowed = self.allowed(events)
        logits, forecasts, profile, previous = self.forecast(events)
        action_probs = softmax(np.asarray([logits[ACTIONS.index(action)] for action in allowed]))
        candidates = []
        for action, action_prob in zip(allowed, action_probs):
            if category and category != action:
                continue
            forecast = forecasts[ACTIONS.index(action)]
            vector = forecast[:DIMS] / max(1e-8, np.linalg.norm(forecast[:DIMS]))
            gap = round(math.expm1(float(np.clip(forecast[DIMS] * 16, 0, 14))))
            if action == "session_start" and self.return_gap is None:
                gap = None
            metadata = {}
            if mode == "hypothesis" and action not in ("session_start", "session_end"):
                digest = hashlib.sha256(np.round(vector, 4).astype("<f4").tobytes()).hexdigest()[:10]
                synthetic_id = "SYN-" + digest.upper()
                metadata.update(prototype=vector.tolist(), synthetic_id=synthetic_id)
            weighted = float(1 if category else action_prob)
            if mode == "catalog" and (action in PRODUCT_ACTIONS or (photo and action == "browse")):
                probabilities = softmax(matrix @ vector * 12)
                top = np.argsort(-probabilities)[:5]
                for index in top:
                    key = ids[index]
                    label = products[key]["name"]
                    if scope == "graph":
                        label = self.graph_products.get(key, {}).get("name", label)
                    candidate = dict(action=action, probability=weighted * float(probabilities[index]),
                                     items=[key], label=label, gap=gap)
                    if photo:
                        candidate["tile"] = products[key]["tile"]
                        candidate["page"] = "/products/" + key
                    candidates.append(candidate)
                continue
            if action == "browse" and mode == "catalog":
                if self.page_matrix is not None:
                    probabilities = softmax(self.page_matrix @ vector * 12)
                    for index in np.argsort(-probabilities)[:5]:
                        page = self.pages[index]
                        candidates.append(dict(action=action, probability=weighted * float(probabilities[index]),
                                               page=page["page"], items=page.get("items", []),
                                               label="Page " + page["page"][:8].upper(), gap=gap))
                    continue
            label = metadata.get("synthetic_id") or (
                self.catalog[metadata["items"][0]]["name"] if metadata.get("items") else
                "Predicted query" if action == "search" else "")
            if action == "search" and mode == "catalog":
                metadata.update(prototype=vector.tolist())
            candidates.append(dict(action=action, probability=weighted, label=label, gap=gap, **metadata))
        item_labels = {key: product["name"] for key, product in self.photo_products.items()}
        if photo:
            item_labels.update({p["anchor"]: p["name"] for p in self.photo_products.values()})
        elif scope == "graph":
            for event in events[-35:]:
                for key in event.get("items", []):
                    label = self.graph_products.get(key, {}).get("name")
                    if label:
                        item_labels[key] = label
        return dict(engine=self.label, total=len(events), events=events[-35:], item_labels=item_labels,
                    actions=[dict(action=action, probability=float(prob))
                             for action, prob in sorted(zip(allowed, action_probs), key=lambda x: -x[1])],
                    candidates=sorted(candidates, key=lambda x: -x["probability"]),
                    allowed=allowed, profile=profile.tolist(),
                    delta=float(np.linalg.norm(profile - previous)), norm=float(np.linalg.norm(profile)),
                    latest=events[-1]["at"] if events else None)

    def catalog_scope(self, scope):
        if scope not in ("reference", "photo", "graph"):
            raise ValueError("Select a recognized storefront catalog.")
        if (scope == "photo" and not self.photo_products) or (scope == "graph" and not self.graph_products):
            return "reference"
        return scope

    def products(self, query, offset, scope="reference"):
        query = query.casefold().strip()
        scope = self.catalog_scope(scope)
        if scope == "photo":
            words = {word.removesuffix("s") for word in re.findall(r"[a-z0-9]+", query)}
            results = []
            for product in self.photo_products.values():
                index = " ".join(product[key] for key in ("id", "name", "category", "description"))
                searchable = {word.removesuffix("s") for word in re.findall(r"[a-z0-9]+", index.casefold())}
                if words <= searchable:
                    results.append({key: value for key, value in product.items() if key != "anchor"})
            return dict(scope="photo", total=len(results), products=results[offset:offset + 12])
        results = []
        for product in self.catalog.values():
            key = product["id"]
            mapping = self.graph_products.get(key, {"status": "unlinked"}) if scope == "graph" else {}
            name = mapping.get("name", product["name"])
            searchable = f'{key} {name} {product.get("category", "")} {product.get("price", "")}'
            if query and query not in searchable.casefold():
                continue
            results.append(dict(id=key, name=name,
                                category=product.get("category", "").split("/")[-1][:8].upper(),
                                price=product.get("price"), mapping=mapping or None))
        if scope == "graph" and not query:
            results.sort(key=lambda product: (
                product["mapping"].get("hops", math.inf), product["mapping"].get("result_only_links", 0)))
        return dict(scope=scope, total=len(results), products=results[offset:offset + 12],
                    graph_seed=self.graph_seed if scope == "graph" else None)

    def users(self):
        ranked = sorted(self.journeys, key=lambda key: (
            -len({e["action"] for e in self.journeys[key]}), abs(len(self.journeys[key]) - 12)))
        return [dict(id=key, label=f"Journey {key[:8].upper()}", count=len(self.journeys[key]))
                for key in ranked[:12]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "artifacts" / "journeys.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "journey.pt")
    parser.add_argument("--graph-catalog", type=Path, default=ROOT / "artifacts" / "graph-catalog.json")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    graph_catalog = load(args.graph_catalog) if args.graph_catalog.exists() else None
    simulator = Simulator(load(args.data), args.checkpoint, graph_catalog)

    class Handler(BaseHTTPRequestHandler):
        def send_content(self, data, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, data, status=200):
            self.send_content(json.dumps(data, allow_nan=False).encode(), "application/json", status)

        def do_GET(self):
            if self.path == "/":
                self.send_content((ROOT / "demo.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/users":
                self.send_json(simulator.users())
            elif self.path == "/assets/photo-catalog.png":
                self.send_content((ROOT / "assets" / "photo-catalog.png").read_bytes(), "image/png")
            elif self.path == "/assets/juniper-travel-mug.png":
                self.send_content((ROOT / "assets" / "juniper-travel-mug.png").read_bytes(), "image/png")
            else:
                self.send_json({"error": "Unknown endpoint."}, 404)

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 2_000_000:
                    raise ValueError("Invalid request size.")
                request = json.loads(self.rfile.read(size))
                if self.path == "/api/products":
                    result = simulator.products(str(request.get("query", ""))[:200],
                                                max(0, int(request.get("offset", 0))), request.get("scope", "reference"))
                elif self.path == "/api/predict":
                    result = simulator.predict(str(request.get("user_id", "")), request.get("events", []),
                                               request.get("category", ""), request.get("mode", "catalog"),
                                               request.get("scope", "reference"))
                    result["server_time"] = int(time.time() * 1000)
                else:
                    self.send_json({"error": "Unknown endpoint."}, 404)
                    return
                self.send_json(result)
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                self.send_json({"error": str(error)}, 400)

    print(f"Journey Lab running at http://127.0.0.1:{args.port} ({simulator.label})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
