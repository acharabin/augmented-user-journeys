# Augmented User Journey Modelling

A domain-neutral approach to combining first-party event histories with pretrained models and task-specific predictions. **Journey Lab** is the interactive retail demo, using a causal next-event model and the bundled [Coveo SIGIR eCommerce challenge data](https://github.com/coveooss/SIGIR-ecom-data-challenge).

## Why this architecture

1. **Adapt general-purpose models to first-party retail data.** Retailers observe what shoppers search, view, click, add to cart, and buy. Pretrained models bring broadly learned sequence representations. The demo encodes retail events as model inputs and fine-tunes a pretrained decoder on those journeys.
2. **Share journey context across specialized models.** A click-through-rate model can use the searches, views, and cart activity observed before an impression. A purchase-intent model can use the same journey representation with its own target and evaluation metric. Each prediction head can be trained and evaluated for its objective while drawing on the available journey history.

The broader idea is to transfer capabilities from general-purpose models, including frontier models where their weights and deployment constraints permit adaptation. This demo packages the approach in a small, distilled DistilGPT2 model and a local browser GUI. Its current heads predict the next action, timing, and product features. Click-through rate and purchase intent illustrate additional objectives that could use the shared representation. The experiment below measures transfer from DistilGPT2 on this extract.

```mermaid
flowchart LR
    J["User journey<br/>Search → View → Add to cart"]
    E["Event tokens<br/>SEARCH → CLICK → ADD_TO_CART"]
    T["Autoregressive<br/>transformer"]
    A["Action head<br/>What happens next?"]
    M["Metadata head<br/>Which product? When?"]
    J --> E --> T
    T --> A
    T --> M
```

Each touchpoint becomes an event token, with metadata and journey context carried alongside it. The shared transformer predicts the next event through two heads. See the [technical architecture](docs/architecture.md) for the full model and simulator flow.

The demo replaces the original text-token embeddings and vocabulary head with retail-specific inputs and outputs. The transformer updates during fine-tuning. At inference, the model sees the observed journey prefix and ranks possible next actions. The catalog then turns a predicted product representation into candidate SKUs, which a shopper can add to the simulation and inspect in the next prediction.

## Evaluation design

The experiment varies event-token embeddings and autoregressive transformer weights independently. Each cell reports next-action accuracy after 100 training steps with a shared 128-token vocabulary.

| Event-token initialization | Pretrained DistilGPT2 | Transformer from scratch |
| --- | ---: | ---: |
| Random | **62.78%** | 60.41% |
| Transition-based token projection | 61.01% | 61.70% |
| Touchpoint language projection | 62.39% | 61.60% |

- **Random** initializes new journey-token embeddings from scratch.
- **Transition-based token projection** transfers pretrained token vectors selected by matching language-model next-token probabilities to observed journey transitions. See [transition-based initialization](#transition-based-initialization-details).
- **Touchpoint language projection** transfers averaged pretrained token vectors from descriptive event phrases. See [language-initialized action embeddings](#language-initialization-details).

### Touchpoint language projection

Represent each touchpoint using a descriptive phrase. Average its pretrained token embeddings and copy the resulting vector into the corresponding journey-token embedding. The illustration uses hypothetical cosine similarities to show how relative semantic proximity may carry into the new embedding table.

```mermaid
flowchart LR
    subgraph L["Pretrained language embeddings"]
        direction TB
        W1["browse a product"]
        W2["click a product"]
        W3["complete a purchase"]
        W1 <-->|"cos 0.85"| W2
        W2 <-->|"cos 0.40"| W3
        W1 <-->|"cos 0.25"| W3
    end
    subgraph J["Journey token embeddings"]
        direction TB
        T1["BROWSE"]
        T2["CLICK"]
        T3["PURCHASE"]
        T1 <-->|"cos 0.85"| T2
        T2 <-->|"cos 0.40"| T3
        T1 <-->|"cos 0.25"| T3
    end
    W1 -->|copy vector| T1
    W2 -->|copy vector| T2
    W3 -->|copy vector| T3
```

### Transition-based token projection

Select pretrained language tokens whose next-token probabilities resemble the observed touchpoint transitions, then copy their input embeddings into the journey vocabulary. The probabilities below are illustrative. The implemented objective minimizes prevalence-weighted squared error across transition probabilities.

```mermaid
flowchart LR
    subgraph L["Language token transitions"]
        direction TB
        W1["token A"]
        W2["token B"]
        W3["token C"]
        W1 -->|"P = 0.75"| W2
        W2 -->|"P = 0.40"| W3
        W1 -->|"P = 0.10"| W3
    end
    subgraph J["Observed journey transitions"]
        direction TB
        T1["BROWSE"]
        T2["CLICK"]
        T3["PURCHASE"]
        T1 -->|"P = 0.70"| T2
        T2 -->|"P = 0.45"| T3
        T1 -->|"P = 0.10"| T3
    end
    W1 -. copy embedding .-> T1
    W2 -. copy embedding .-> T2
    W3 -. copy embedding .-> T3
```

The preferred approach in this pilot is **pretrained transformer weights with random event-token embeddings**, which achieved the highest next-action accuracy on 1,013 held-out targets. Exact event prediction remains unresolved, with no correct top-one action-plus-SKU matches across the 267 SKU-bearing targets in any run.

**Limitations and next steps**

- **Transition-based token projection.** The eight-action experiment achieved a Pearson correlation of 0.687 between observed and matched language-model transition probabilities in the first token pool (versus -0.283 for the shuffled assignment across 64 matrix entries). This is an in-sample alignment measure. The matched token initialization did not outperform random embeddings with the pretrained transformer in the scaled experiment. Matching longer event prefixes and validating alignment on unseen journeys could better capture autoregressive behavior.
- **Touchpoint language projection.** Coveo's anonymized product identifiers and query vectors provide limited semantic information for descriptive phrases. Repeat the experiment with natural-language searches, product descriptions and meaningful event metadata to test whether semantic initialization improves transfer.
- **Model capacity and evaluation.** Repeat the comparison with a more capable pretrained transformer, larger journey samples, longer training and multiple random seeds. Evaluate action accuracy and product retrieval separately to establish where improvements occur.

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

## Transition-based initialization details

Train-split journeys provide an eight-by-eight table of observed next-action probabilities. The matcher samples three pools of eight GPT-2 IDs from the 512 most probable IDs after the end-of-text token, excluding special tokens. For each ID it takes the model's next-token distribution after a one-token prefix and normalizes it within the pool. It scores all 40,320 assignments by mean squared error, weighted by the number of outgoing journey transitions per action. Actions with no outgoing training transitions have zero weight.

```powershell
uv run --locked match_transitions.py
uv run --locked model.py --action-init artifacts/transition-match.json --assignment matched --steps 100 --output artifacts/transition-matched.pt --metrics artifacts/transition-matched-metrics.json
uv run --locked model.py --action-init artifacts/transition-match.json --assignment shuffled --steps 100 --output artifacts/transition-shuffled.pt --metrics artifacts/transition-shuffled-metrics.json
uv run --locked model.py --steps 100 --output artifacts/transition-random.pt --metrics artifacts/transition-random-metrics.json
```

Open `artifacts/transition-match.html` for the observed, matched, and residual heatmaps and each row's retained probability mass. The two transfer runs initialize the action embedding table with the same eight pretrained rows from the first pool, in matched or shuffled order. The random control uses the original action initialization. The trainer uses the same pretrained backbone, metadata and shopper-profile inputs, journey split, sample order, and evaluation metrics in all three runs. Pass the same `--base` to the matcher and trainer if using a local checkpoint.

In the first pool, the matched transition MSE was 0.01204 and the shuffled MSE was 0.06847. The selected token IDs retained 0.63%–1.09% of the language model's next-token probability per row before normalization.

| Action initialization | Held-out action accuracy | Validation loss | Conditional SKU recall@5 |
| --- | ---: | ---: | ---: |
| Transition matched | 609/1,013 (60.12%) | 1.8583 | 0/267 |
| Same tokens, shuffled | 609/1,013 (60.12%) | 1.8723 | 0/267 |
| Random embeddings | 603/1,013 (59.53%) | 1.8629 | 0/267 |

This single 100-step comparison found equal action accuracy for the two pretrained token assignments. The matched run had a slightly lower validation loss.

### Language initialization details

The language experiment averages the original GPT-2 input vectors for one short phrase per action, such as “search for a product” or “complete a purchase.” The shuffled control assigns the same eight phrase vectors to different actions. Both runs use the same pretrained decoder, journey split, training settings, metadata projections, and randomly initialized prediction heads as the earlier pilot.

```powershell
uv run --locked model.py --language-init --steps 100 --output artifacts/language-matched.pt --metrics artifacts/language-matched-metrics.json
uv run --locked model.py --language-init --assignment shuffled --steps 100 --output artifacts/language-shuffled.pt --metrics artifacts/language-shuffled-metrics.json
```

For offline use, the local checkpoint directory supplied via `--base` also needs the matching GPT-2 tokenizer files.

| Action initialization, 100 steps | Held-out action accuracy | Validation loss | Conditional SKU recall@5 |
| --- | ---: | ---: | ---: |
| Action phrases | 608/1,013 (60.02%) | 1.8764 | 2/267 (0.75%) |
| Same phrase vectors, shuffled | 610/1,013 (60.22%) | 1.8571 | 0/267 |

The action results differ by two events. The matched phrases retrieved two eligible SKUs in the top five. This single run leaves the effect of matching phrase meanings to actions uncertain.

### Recurring event vocabulary

The scaled pilot builds up to 128 tokens from the training split. It reserves eight action-only fallbacks and fills the remaining slots with common action-plus-SKU, page, or query combinations observed at least five times. Timing stays continuous. An event outside the vocabulary uses its action fallback and still contributes its original metadata and shopper context. Checkpoints store the vocabulary for inference.

```powershell
uv run --locked match_event_tokens.py
uv run --locked model.py --event-vocab artifacts/event-match.json --action-init artifacts/event-match.json --steps 100 --output artifacts/scaled-transition-matched.pt
```

Use the same `--event-vocab` in every run. Add `--assignment shuffled` to shuffle a matched initialization, use `--language-init` in place of `--action-init` for the phrase variants, and omit both flags for random event embeddings. All five use the same pretrained decoder and predict the original eight action classes and product metadata. Language phrases include the action and available structured descriptors. Coveo's hashed identifiers remain opaque.

Exact enumeration is infeasible at this size. The scaled matcher uses multiple random starts and proposes two-token swaps, evaluating the same prevalence-weighted transition MSE on each swap. The JSON records the vocabulary, train-only transition counts, both assignments, and retained next-token probabilities.

The experiment varies the starting transformer weights and input embeddings independently. Add `--fresh` to any of the three initialization commands to start the transformer from random weights. The phrase and transition variants still copy their selected input vectors from the original DistilGPT2 checkpoint.

One transformer feeds two existing prediction heads. The action head predicts the next action, and the metadata head produces an action-conditioned vector used to rank catalog SKUs. **Action accuracy** scores all held-out targets. **Exact event accuracy** scores SKU-bearing product targets and requires both the next action and the top-ranked SKU to match. For a target with multiple SKUs, a single predicted SKU cannot match the full item set.

```powershell
uv run --locked evaluate_event_matches.py artifacts/scaled-transition-matched.pt
```

#### Scaled validation results

The [evaluation grid](#evaluation-design) summarizes the six initialization runs.

With a pretrained transformer, the shuffled transition control scored **61.60% / 0.00%**, and the shuffled language control scored **61.11% / 0.00%**. The best action score came from the pretrained transformer with random input embeddings. The effect of input initialization differed by backbone. No run produced an exact top-one action-plus-SKU match in this sample.

## Data and API

The default extraction reads a prefix of 40,000 browse records and joins matching search records by session ID. Adjust `--browse-rows` to change the sample size or `--search-rows` to cap the search scan for a quick smoke test. Source products have anonymized IDs and vectors, so the storefront uses SKU labels. Storefront search text uses a hash-based feature encoding and Coveo searches use the supplied anonymized query vectors. Detail views serve as the click proxy. Search results and attributed clicks are excluded from the search input because they can include events after search start.

Coveo supplies session IDs and server timestamps. The importer uses the first and last observed timestamps as session boundaries, with unknown elapsed time for the first session start. There is no cross-session user identifier or true session-end timestamp in the source. Cross-session gaps in the demo come from successive simulated sessions or supplied multi-session histories. The bundled extract cannot establish how accurately the model forecasts return timing.

`POST /api/predict` accepts a JSON object with `user_id`, optional additional `events`, optional `category`, `mode` (`catalog` or `hypothesis`), and `scope` (`reference` by default, `photo`, or `graph`). `POST /api/products` accepts `query`, `offset`, and the same `scope`. Event records have an `action` and an `at` timestamp in Unix milliseconds, with optional `items`, `page` or `text`. To replace the source data, pass `--data` to both training and serving. The prepared JSON maps user IDs to ordered event histories under `journeys` and stores product records under `catalog`. Prepared event records include a `gap` in seconds or null for an unknown gap. Product records include `id`, `name` and optional description and image vectors, category, and price bucket.
