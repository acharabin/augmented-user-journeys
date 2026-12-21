"""Fine-tune GPT-2 decoder blocks on shifted journey targets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2Config, GPT2Model

from journeys import ACTIONS, CONTEXT, DIMS, METADATA_DIMS, PRODUCT_ACTIONS, encode, load, product_features

BASE = "distilbert/distilgpt2"
ACTION_PHRASES = {
    "session_start": "start a session",
    "browse": "browse a page",
    "search": "search for a product",
    "click": "click a product",
    "add_to_cart": "add an item to the cart",
    "remove_from_cart": "remove an item from the cart",
    "purchase": "complete a purchase",
    "session_end": "end the session",
}


def is_validation(key):
    return hashlib.sha256(key.encode()).digest()[0] < 26


def language_action_vectors(backbone, tokenizer, shuffled, phrases=None):
    phrases = [" " + phrase for phrase in (phrases or ACTION_PHRASES.values())]
    token_ids = tokenizer(phrases, add_special_tokens=False)["input_ids"]
    weights = backbone.get_input_embeddings().weight.detach()
    vectors = torch.stack([weights[ids].mean(dim=0) for ids in token_ids])
    if shuffled:
        rng = np.random.default_rng(42)
        order = rng.permutation(len(phrases))
        while np.any(order == np.arange(len(phrases))):
            order = rng.permutation(len(phrases))
        vectors = vectors[order]
    return vectors


class JourneyModel(nn.Module):
    def __init__(self, backbone, event_tokens=None):
        super().__init__()
        self.backbone = backbone
        self.backbone.wte = nn.Identity()
        width = backbone.config.n_embd
        tokens = event_tokens or [(action,) for action in ACTIONS]
        self.event_tokens = event_tokens
        self.vocabulary = {tuple(token): i for i, token in enumerate(tokens)} if event_tokens else None
        self.register_buffer("token_actions", torch.tensor([ACTIONS.index(token[0]) for token in tokens]),
                             persistent=False)
        self.actions = nn.Embedding(len(tokens), width)
        self.metadata = nn.Linear(METADATA_DIMS, width)
        self.profile = nn.Linear(DIMS + len(ACTIONS), width, bias=False)
        self.normalize = nn.LayerNorm(width)
        self.action_head = nn.Linear(width, len(ACTIONS))
        self.metadata_head = nn.Linear(width, len(ACTIONS) * (DIMS + 1))

    def forward(self, actions, metadata, profiles, mask=None):
        user_query = self.profile(profiles)
        embeddings = self.normalize(self.actions(actions) + self.metadata(metadata) + user_query)
        hidden = self.backbone(inputs_embeds=embeddings, attention_mask=mask,
                               use_cache=False).last_hidden_state
        return (self.action_head(hidden),
                self.metadata_head(hidden).unflatten(-1, (len(ACTIONS), DIMS + 1)),
                user_query)


def tensors(rows, device):
    columns = zip(*rows)
    return tuple(torch.as_tensor(np.stack(column), device=device) for column in columns)


def collate(sequences, device):
    length = max(map(len, sequences))
    pad = (0, np.zeros(METADATA_DIMS, np.float32), np.zeros(DIMS + len(ACTIONS), np.float32))
    batch = [tensors(rows + [pad] * (length - len(rows)), device) for rows in sequences]
    mask = torch.arange(length, device=device)[None, :] < torch.tensor(
        list(map(len, sequences)), device=device)[:, None]
    return (*map(torch.stack, zip(*batch)), mask)


def predict_loss(model, batch):
    actions, metadata, profiles, mask = batch
    logits, forecasts, _ = model(actions[:, :-1], metadata[:, :-1], profiles[:, :-1], mask[:, :-1])
    valid = mask[:, 1:]
    labels = model.token_actions[actions[:, 1:][valid]]
    logits = logits[valid]
    predicted = forecasts[valid][torch.arange(len(labels), device=labels.device), labels]
    target = metadata[:, 1:][valid]
    has_features = target[:, :DIMS].norm(dim=-1) > 0
    feature_loss = (1 - F.cosine_similarity(predicted[:, :DIMS], target[:, :DIMS]))
    feature_loss = (feature_loss * has_features).sum() / has_features.sum().clamp_min(1)
    has_time = 1 - target[:, DIMS + 1]
    time_loss = ((predicted[:, DIMS] - target[:, DIMS]).square() * has_time).sum()
    loss = F.cross_entropy(logits, labels) + feature_loss + time_loss / has_time.sum().clamp_min(1)
    return loss, (logits.argmax(-1) == labels).sum().item(), len(labels)


def restore(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = GPT2Config.from_dict(saved["config"])
    config.vocab_size = 1
    model = JourneyModel(GPT2Model(config), saved.get("event_tokens"))
    model.load_state_dict(saved["model"])
    return model.eval(), saved["label"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("artifacts/journeys.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/journey.pt"))
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--action-init", type=Path, help="Transition matching report JSON.")
    initialization.add_argument("--language-init", action="store_true",
                                help="Initialize actions from mean-pooled pretrained phrase vectors.")
    parser.add_argument("--assignment", choices=("matched", "shuffled"), default="matched")
    parser.add_argument("--metrics", type=Path, help="Write held-out metrics to JSON.")
    parser.add_argument("--event-vocab", type=Path, help="Optional recurring event vocabulary report.")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.threads) < 1:
        parser.error("steps, batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load(args.data)
    event_report = load(args.event_vocab) if args.event_vocab else None
    event_tokens = event_report["tokens"] if event_report else None
    vocabulary = {tuple(token): i for i, token in enumerate(event_tokens)} if event_tokens else None
    products = {product["id"]: product_features(product) for product in data["catalog"]}
    train, validation = [], []
    for key, events in data["journeys"].items():
        rows = encode(events, products, vocabulary)
        for offset in range(0, len(rows) - 1, CONTEXT):
            window = rows[offset:offset + CONTEXT + 1]
            if is_validation(key):
                validation.append((window, events[offset + 1:offset + len(window)]))
            else:
                train.append(window)
    if not train or not validation:
        parser.error("the extract needs sessions in both training and validation")
    print(f"Training on {device} with {len(train):,} windows and {len(validation):,} validation windows.",
          flush=True)
    if args.fresh:
        config = GPT2Config.from_pretrained(args.base)
        config.vocab_size = 1
        backbone = GPT2Model(config)
    else:
        backbone = GPT2Model.from_pretrained(args.base)
    source = GPT2Model.from_pretrained(args.base) if args.fresh and (args.action_init or args.language_init) else backbone
    initial_actions = None
    if args.language_init:
        tokenizer = AutoTokenizer.from_pretrained(args.base)
        phrases = event_report["phrases"] if event_report else None
        initial_actions = language_action_vectors(source, tokenizer, args.assignment == "shuffled", phrases)
    if args.action_init:
        report = load(args.action_init)
        assigned = report["pools"][0][args.assignment]["token_ids"]
        if (report.get("tokens") != event_tokens or report["actions"] != list(ACTIONS)
                or len(assigned) != (len(event_tokens) if event_tokens else len(ACTIONS))):
            parser.error("the report must match the model's action vocabulary")
        initial_actions = source.get_input_embeddings().weight.detach()[assigned].clone()
    del source
    # Seed the new heads identically in the transfer and fresh runs.
    torch.manual_seed(43)
    model = JourneyModel(backbone, event_tokens).to(device)
    if initial_actions is not None:
        with torch.no_grad():
            model.actions.weight.copy_(initial_actions)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    for step in range(1, args.steps + 1):
        batch = [train[index] for index in rng.integers(len(train), size=args.batch_size)]
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = predict_loss(model, collate(batch, device))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        if step == 1 or step % 20 == 0 or step == args.steps:
            print(f"Step {step}/{args.steps} training loss {loss.item():.4f}", flush=True)
    model.eval()
    losses, correct, total = [], 0, 0
    retrieved, eligible = 0, 0
    product_indices = {key: index for index, key in enumerate(products)}
    catalog = F.normalize(torch.as_tensor(np.stack(list(products.values())), device=device), dim=-1)
    validation = validation[:128]
    with torch.inference_mode():
        for index in range(0, len(validation), args.batch_size):
            windows, targets = zip(*validation[index:index + args.batch_size])
            batch = collate(windows, device)
            loss, hits, count = predict_loss(model, batch)
            losses.append(loss.item())
            correct += hits
            total += count
            actions, metadata, profiles, mask = batch
            _, forecasts, _ = model(actions[:, :-1], metadata[:, :-1], profiles[:, :-1], mask[:, :-1])
            for row, events in enumerate(targets):
                for position, event in enumerate(events):
                    relevant = {product_indices[key] for key in event.get("items", []) if key in product_indices}
                    if event["action"] not in PRODUCT_ACTIONS or not relevant:
                        continue
                    predicted = forecasts[row, position, ACTIONS.index(event["action"]), :DIMS]
                    top = (catalog @ predicted).topk(min(5, len(products))).indices.tolist()
                    eligible += len(relevant)
                    retrieved += len(relevant.intersection(top))
    print(f"Validation loss {np.mean(losses):.4f}; action accuracy {correct / total:.2%} ({total} events).")
    if eligible:
        print(f"Conditional catalog recall@5 {retrieved / eligible:.2%} ({eligible} target SKUs).")
    if args.metrics:
        metrics = dict(validation_loss=float(np.mean(losses)), action_hits=correct, action_total=total,
                       retrieved=retrieved, eligible=eligible, steps=args.steps)
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    label = f"{'Fresh' if args.fresh else 'Pretrained'} GPT-2 · {args.steps} training steps"
    if initial_actions is not None:
        method = "language" if args.language_init else "transition"
        label += f" · {method} {args.assignment} action initialization"
    torch.save({"config": backbone.config.to_dict(), "model": model.state_dict(), "label": label,
                "event_tokens": event_tokens}, temporary)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
