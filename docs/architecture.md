# Technical architecture

```mermaid
flowchart LR
    A["First-party retail data<br/>Search, browse, click, cart, purchase"]
    K["Product catalog<br/>SKU and product features"]
    E["Retail event encoder<br/>Action, metadata, elapsed time"]
    U["Running shopper profile<br/>Uses observed events"]
    I["Input embedding initialization<br/>Random, transition-matched, or language-initialized"]
    P["Transformer initialization<br/>Pretrained DistilGPT2 or random weights"]
    T["Causal transformer<br/>Fine-tuned on retail journeys"]
    H["Next-action head"]
    M["Action-conditioned metadata head<br/>Time and product features"]
    R["Catalog matching<br/>Rank existing SKUs"]
    N["Hypothetical product metadata<br/>Feature vector and synthetic ID"]
    G["Storefront simulator<br/>Explore predictions and record events"]
    A --> E
    K --> E
    I -. initializes input embeddings .-> E
    E --> U
    E --> T
    U --> T
    P -. initializes .-> T
    T --> H
    T --> M
    H --> G
    M --> R
    M --> N
    K --> R
    R --> G
    N --> G
    G -->|Simulated events| E
```

The event encoder combines token embeddings, metadata and the running shopper profile. The causal transformer produces a shared representation for the next-action and action-conditioned metadata heads. The metadata head predicts elapsed time and product features, which can be matched against catalog SKUs. The storefront feeds simulated events back into the observed journey.
