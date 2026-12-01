# Architecture

```mermaid
flowchart TD
  U[Field engineer: question, site, optional artifact] --> G[Safety preflight]
  G -->|Explicit prohibited request or hazard| S[Safe response with SOP evidence]
  G -->|Other requests| A[LangChain Gemini agent]
  A --> K[Knowledge search]
  A --> V[Artifact retrieval and image analysis]
  A --> H[Site and incident lookup]
  K --> F[FAISS and BM25]
  F --> R[RRF, model filtering, FlashRank]
  V --> I[Allowlisted PNG and Gemini vision]
  H --> C[Read-only CSV exact filters]
  R --> A
  I --> A
  C --> A
  A --> O[Cited answer and tool trace]
  S --> O
  O --> UI[Streamlit or notebook]
  O --> E[Separate evaluation log]
```

No live monitoring, physical controls, incident writes or arbitrary file access. Agent execution is bounded by a graph recursion limit. Safety is not certified; all outputs require review against fictional sources.
