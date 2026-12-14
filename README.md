# Augmented User Journey Modelling

A domain-neutral approach to combining first-party event histories with pretrained models and task-specific predictions. **Journey Lab** is the interactive retail demo, using a causal next-event model and the bundled [Coveo SIGIR eCommerce challenge data](https://github.com/coveooss/SIGIR-ecom-data-challenge).

## Why this architecture

1. **Adapt general-purpose models to first-party retail data.** Retailers observe what shoppers search, view, click, add to cart, and buy. Pretrained models bring broadly learned sequence representations. The demo encodes retail events as model inputs and fine-tunes a pretrained decoder on those journeys.
2. **Share journey context across specialized models.** A click-through-rate model can use the searches, views, and cart activity observed before an impression. A purchase-intent model can use the same journey representation with its own target and evaluation metric. Each prediction head can be trained and evaluated for its objective while drawing on the available journey history.

The broader idea is to transfer capabilities from general-purpose models, including frontier models where their weights and deployment constraints permit adaptation. This demo packages the approach in a small, distilled DistilGPT2 model and a local browser GUI. Its current heads predict the next action, timing, and product features. Click-through rate and purchase intent illustrate additional objectives that could use the shared representation. The experiment below measures transfer from DistilGPT2 on this extract.

```mermaid
flowchart LR
    A["First-party retail data<br/>Search, browse, click, cart, purchase"]
    K["Product catalog<br/>SKU and product features"]
    E["Retail event encoder<br/>Action, metadata, elapsed time"]
    U["Running shopper profile<br/>Uses observed events"]
    P["General-purpose pretrained weights<br/>DistilGPT2 in this demo"]
    T["Causal transformer<br/>Fine-tuned on retail journeys"]
    H["Retail prediction heads<br/>Next action, time, product features"]
    R["Catalog matching<br/>Rank existing SKUs"]
    N["Hypothetical product metadata<br/>Feature vector and synthetic ID"]
    G["Storefront simulator<br/>Explore predictions and record events"]
    A --> E
    K --> E
    E --> U
    E --> T
    U --> T
    P -. initializes .-> T
    T --> H
    H --> R
    H --> N
    K --> R
    R --> G
    N --> G
    G -->|Simulated events| E
```

The demo replaces the original text-token embeddings and vocabulary head with retail-specific inputs and outputs. The transformer updates during fine-tuning. At inference, the model sees the observed journey prefix and ranks possible next actions. The catalog then turns a predicted product representation into candidate SKUs, which a shopper can add to the simulation and inspect in the next prediction.

## Run the demo

Run these commands from the project directory with uv and Python 3.12.

```powershell
uv sync --locked
uv run --locked journeys.py
uv run --locked map_catalog.py
uv run --locked server.py
```

Open http://127.0.0.1:8765. The storefront opens on the seeded catalog, with the illustrated **Juniper Travel Mug** first. Start a session, open the product details, add items, and check out. Each action updates the history and user query vector. Select **Fictional photo catalog** to try searches such as **Waterproof trail shoes** or **Hiking backpacks**. Before starting a subsequent session, enter an idle time to simulate a return visit. The demo shows a Coveo transition baseline until a trained checkpoint exists. Simulations live in the browser tab and can be replayed by passing their events to the API.

The photo catalog groups six fictional outdoor products into three pairs. Each pair uses feature vectors from two anonymized Coveo SKUs that shoppers clicked together after the same search. The product names, prices, photos, and readable searches were created for the demo. They do not describe or identify the original products or queries. Select **Coveo reference catalog** to search the full anonymized extract by SKU, category hash, or price bucket. The photo catalog uses the supplied extract's mapped SKUs and the demo falls back to the reference catalog if none are present.

### Seeded catalog

```powershell
uv run --locked map_catalog.py
uv run --locked server.py
```

The seeded catalog shows the full reference catalog with fictional aliases for SKUs connected to one seed. The mapper chooses a reproducible random SKU from the largest connected component and assigns one fictional name and description. Use `--random-seed 7` to change the draw, or provide `--sku`, `--name`, and `--description` for a specific starting point. The generated mug illustration applies to the original fictional seed. Linked items retain their search evidence without inheriting that illustration.

The mapper links products clicked for the same search and products shown alongside a clicked product. It prefers paths with stronger co-click evidence and records the hop count and strength of the last link. The seed description stays on the seed. Connected items receive distinct aliases, and unlinked items keep their SKU labels. The observed links support the relationships in this experiment. The names and descriptions remain fictional.

The mapper writes `artifacts/graph-catalog.json`. It uses observed search links without comparing query or product embeddings. The storefront still uses the original SKU IDs and model vectors, and predictions rank across the complete reference catalog. Restart the server after changing the seed so it loads the new mapping.

Select **Any action** for joint next-action and product ranking, or select **Click product** for product ranks conditional on the click. Catalog mode ranks candidates by cosine similarity to the predicted metadata and applies a softmax across the selected catalog. Hypothetical mode returns the predicted feature vector with a stable synthetic ID. Its probability describes the action because the metadata decoder produces one point estimate. Apply any result to continue the journey. The scores are model estimates and have not been calibrated.

## Train and compare

```powershell
uv run --locked model.py --steps 200
uv run --locked model.py --fresh --steps 200 --output artifacts/fresh.pt
uv run --locked server.py
```

The default run fine-tunes a model initialized from [DistilGPT2](https://huggingface.co/distilbert/distilgpt2) weights, which it downloads on first use. Pass a local Hugging Face model directory with `--base` for offline training. The server uses `artifacts/journey.pt` by default. Pass `--checkpoint artifacts/fresh.pt` to serve the model trained from random initialization. Both runs use the same session split, optimizer, head initialization and training window sample order. The trainer prints held-out action accuracy, joint loss and conditional catalog recall@5.

Each input position represents an event. An action embedding, metadata projection and learned projection of the running user summary feed GPT-2 through `inputs_embeds`. The original token embedding table and vocabulary head are replaced. GPT-2 supplies causal attention and positions. Targets are shifted one position and include next action, action-conditioned metadata and elapsed time. The summary updates at every action and uses only the observed prefix. Product groups are pooled for input. The catalog decoder returns individual SKU candidates, and the simulator supports multi-item purchases. The model uses a 64-event context and carries the running profile across windows.

The initial 200-step comparison used 5,506 extracted sessions and 4,193 catalog SKUs. Evaluation covered 1,013 held-out events and 267 eligible SKU targets from 128 validation windows.

| Initialization | Action accuracy | Conditional SKU recall@5 | Validation loss |
| --- | ---: | ---: | ---: |
| Fine-tuned from DistilGPT2 | 60.91% | 0.37% | 1.7975 |
| Trained from random initialization, same architecture | 59.43% | 1.12% | 1.8595 |

DistilGPT2 initialization improved next-action accuracy by 1.48 percentage points in this run. Catalog recall was low for both models.

## Data and API

The default extraction reads a prefix of 40,000 browse records and joins matching search records by session ID. Adjust `--browse-rows` to change the sample size or `--search-rows` to cap the search scan for a quick smoke test. Source products have anonymized IDs and vectors, so the storefront uses SKU labels. Storefront search text uses a hash-based feature encoding and Coveo searches use the supplied anonymized query vectors. Detail views serve as the click proxy. Search results and attributed clicks are excluded from the search input because they can include events after search start.

Coveo supplies session IDs and server timestamps. The importer uses the first and last observed timestamps as session boundaries, with unknown elapsed time for the first session start. There is no cross-session user identifier or true session-end timestamp in the source. Cross-session gaps in the demo come from successive simulated sessions or supplied multi-session histories. The bundled extract cannot establish how accurately the model forecasts return timing.

`POST /api/predict` accepts a JSON object with `user_id`, optional additional `events`, optional `category`, `mode` (`catalog` or `hypothesis`), and `scope` (`reference` by default, `photo`, or `graph`). `POST /api/products` accepts `query`, `offset`, and the same `scope`. Event records have an `action` and an `at` timestamp in Unix milliseconds, with optional `items`, `page` or `text`. To replace the source data, pass `--data` to both training and serving. The prepared JSON maps user IDs to ordered event histories under `journeys` and stores product records under `catalog`. Prepared event records include a `gap` in seconds or null for an unknown gap. Product records include `id`, `name` and optional description and image vectors, category, and price bucket.
