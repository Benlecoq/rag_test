# RAG discovery — internal architecture decision playbook

For the implementer only. Companion to `RAG_CLIENT_QUESTIONNAIRE.md` and `RAG_PRODUCTION_GUIDE_REVISED.md`. The client describes business needs; the implementer selects technical approaches. The decision rules below are proposed discovery heuristics, not validated universal thresholds.

## 1. Interpret needs, not feature requests

For each capability and document collection record:

| Field | Record |
|---|---|
| Presence | Share of in-scope pages/files containing relevant content |
| Demand | Share and estimated count of queries actually requiring it |
| Information gap | Can approved existing text, metadata or structured data answer it? |
| Criticality | Minor / operational / severe consequence of error |
| Priority | Launch requirement / later / unnecessary / unknown |
| Current performance | Baseline success and failure examples |
| Incremental cost | Build, ingestion, query compute, storage, operations |
| Decision | Baseline / selective route / full capability / defer / manual escalation |

Do not sum overlapping question categories. Convert estimated shares to absolute workload: 2% of 10,000 questions/day is 200 questions/day. Conversely a rare capability may be essential if failures are costly or dangerous. Validate estimates on representative samples. Treat unknown as an investigation task, not as zero. Security and regulatory requirements are hard gates, not weighted preferences.

## 2. Proportional capability levels

| Level | Meaning | Example for visual content |
|---|---|---|
| 0 — Not needed | Present but irrelevant, or not present | Ignore decorative logos/photos |
| 1 — Simple handling | Existing text/metadata or small manual effort suffices | Link diagrams, extract tables, OCR scans, describe a handful of images |
| 2 — Selective | Important subset needs specialized processing | Index only relevant schematic pages; call vision model when needed |
| 3 — Broad | Core workload depends on capability and simpler alternatives fail | Visual retrieval across large visual corpus, combined with text retrieval |
| Critical exception | Rare but high consequence | Validated targeted route, source verification and human review; no automatic unsafe answer |

Example: 30% of PDFs contain a logo, but no real question depends on logos: level 0. Only 2% of pages contain diagrams, but some safety-critical troubleshooting relies on them: targeted level 2 or human escalation, not blanket multimodal ingestion. If most questions require understanding diagrams and structured extraction cannot cope, benchmark level 3. Use this same reasoning for graph retrieval, long context, caching and iterative retrieval.

## 3. Map questionnaire answers to architecture

| Area / questionnaire | Start simple | Upgrade trigger / candidate tools | Main trade-off and test |
|---|---|---|---|
| Source loading (2) | PyMuPDFLoader for text PDFs; WebBaseLoader for suitable web pages; retain source metadata | Complex layouts: UnstructuredPDFLoader; scans: OCR; use structured exports/connectors for business data | Extraction fidelity vs ingestion speed; test rows, units, headings, permissions |
| Chunking (2,4) | Recursive; 200–1,000 tokens, 10–20% overlap as tuning range | Header/code/clause-aware splitters; semantic for topic-shifting text with recursive fallback | Recall vs chunk count and tokens; preserve tables/procedures |
| Embeddings (2,7,9) | Compatible single model: text-embedding-3-small, Gemini or local Ollama/Nomic depending on approved deployment | Multilingual or domain-specific model if benchmark fails; reduce dimensions only if supported | Recall, RAM, cost, reindexing; never mix embedding spaces |
| Hybrid retrieval (4) | BM25 + vector via EnsembleRetriever/RRF, 0.5/0.5 | Codes/IDs heavy: test 0.7/0.3; semantic heavy: test 0.3/0.7; exact filters when needed | Lexical precision vs semantic recall; in-memory BM25 rebuilds on updates |
| Larger evidence (4) | Small retrieved chunks with metadata | ParentDocumentRetriever when answers need surrounding section | More context tokens; authorize parents and measure answer completeness |
| Context loss (2,4) | Titles, headings, overlap | Contextual Retrieval for ambiguous passages; Jina or specialized token-level models for late chunking | Extra ingestion compute vs retrieval gain; benchmark before reindexing |
| Noisy results (4,5) | Deduplicate, metadata filters, bounded top-k | Reranking / ContextualCompressionRetriever if noise or context budget is a real problem | Latency and possible evidence loss; test recall and citations |
| Vague queries (4) | Clarify when user intent is ambiguous | MultiQueryRetriever for alternative phrasing; Agentic RAG with LangGraph when evidence is weak and retries demonstrably help | Extra calls, latency; cap retries and preserve intent; abstain if insufficient |
| Whole-document tasks (4) | Retrieve relevant sections | Long Context for selected full documents; direct context for small/low-traffic corpus | Token usage vs completeness; fit full prompt and output reserve |
| Relationships (4) | Metadata filters or SQL joins for explicit structured relationships; ordinary hybrid RAG for facts | GraphRAG (NetworkX prototype, Microsoft GraphRAG, Neo4j + LangGraph, LlamaIndex) for repeated cross-document multi-hop gaps; global community summaries for corpus themes | Extraction errors, graph maintenance, indexing cost; validate edges and permissions |
| Visuals (3) | Text extraction, OCR, structured table parsing, source links | Targeted image analysis or descriptions; ColPali/ColQwen2 with native multi-vector MaxSim for visual retrieval, PyMuPDF/pdf2image/Pillow, PyTorch, vision LLM | GPU/RAM, storage, latency, numerical accuracy; measure visual-only queries separately |
| Live values/actions (1,4,6) | Read-only approved source queries; deterministic calculations | Authorized API/SQL/tool integration; human approval for consequential writes | Freshness, permissions, side effects; do not treat static embeddings as live database |
| Sources and risk (5) | Grounded answer, clickable authorized source/page, explicit insufficient-evidence response | More stringent evidence checks, approved human review, domain-specific evaluation | Verification effort vs risk; relevance score is not confidence |
| Freshness (6) | Scheduled incremental ingestion and version metadata | Event-driven sync for strict freshness, live queries for rapidly changing facts | Reindex cost vs freshness; propagate deletions and permissions to all indexes/caches |
| Caching (4,6,7,8) | Embedding cache; bounded TTL/LRU where safe | Redis for shared cache; semantic cache only after repeated-query validation (e.g. test 0.95 threshold) | Freshness, tenant scope, false hits; verify exact identifiers, model, history, versions and permissions |
| Inference (7–9) | Approved cloud model or local Ollama/Qwen3 | Local vision Qwen3-VL; model routing and smaller grading models | API fees vs hardware, quality, concurrency and maintenance; local is not automatically private end to end |
| Vector store (2,8,9) | ChromaDB for prototypes; managed pgvector/Supabase reasonable general starting point | Neon/AWS RDS or Pinecone when operational needs justify; self-host when control or total cost warrants | SQL/control vs managed simplicity; estimate actual vectors, traffic, memory, ops |
| HNSW/scaling (8,9) | M=16, ef_search=40–100 as trial settings | Test M=32/ef_search=200 for higher recall; tune ef_construction; vertical scale before sharding | Recall vs p95 latency, build time and RAM; benchmark under real filters and concurrency |
| Security (7) | Authentication, least privilege, RLS where applicable, mandatory filters for BM25/vector and all derived evidence | Dedicated tenant indexes/instances or on-premises where required | Security boundaries are not optional; privileged roles can bypass RLS; test access and deletion |
| Cost/latency (8,9) | Token budgets, bounded retrieval, right-sized infrastructure | Supported dimensionality reduction, quantization, batching when delay allowed, selective routing | Accuracy, throughput, cost; measure end-to-end before optimizing |
| Reliability (5,8,9) | Timeouts, bounded exponential-backoff retries with jitter, health/readiness, graceful errors | Approved fallback models, circuit breaker, redundancy, backup/restore and load controls based on availability targets | Cost vs uptime; never bypass privacy in a fallback |
| Observability (7–9,11) | Structured JSON stdout + native hosting logs; protected metrics | Grafana Alloy/Loki/Prometheus/Grafana; LangSmith for approved tracing; Datadog if justified | Retention and privacy vs debugging visibility; track per-tenant usage safely |
| Delivery (1,9,11) | FastAPI, Pydantic, SlowAPI, Docker non-root, Docker Compose for local/staging, documented env example | SSO/integration and deployment environments according to client needs | Integration complexity; test auth, rate limits, secrets, backups and rollbacks |

## 4. Quantify before committing

- Corpus: count pages, tokens, actual chunks and visual vectors from a representative sample; extrapolate by collection, not file count alone. Vector storage estimate = vector count × dimensions × bytes per element, plus index, metadata, source storage and operational overhead. Visual multi-vector pages may be much larger than single-vector text chunks.
- Traffic: daily active users × questions/user/day × operating days; estimate peak concurrency separately. Measure p50/p95 latency and throughput on intended hardware, including retrieval, reranking and generation.
- Cost: setup + ongoing ingestion + generation/auxiliary calls + database/storage + hosting + monitoring + maintenance. Model low/base/peak usage scenarios. Local inference avoids per-call external AI fees only for local stages; include hardware, energy and staff time. Course prices, savings and scale ranges are illustrative, not quotes.
- Caching: measure real repeat rates and safe hit rates. Do not assume similar wording means equivalent answers, especially across versions, customers or identifiers.
- Freshness: test ingestion-to-search lag, deletions and permission revocation in every retrieval path, cache, source link and graph summary. Do not wait for a normal refresh to enforce mandatory access revocation.

## 5. Pilot and acceptance

1. Agree on a prioritized scope and obtain approved samples. Include representative easy, difficult, visual, ambiguous, unanswerable, outdated and unauthorized cases.
2. Implement the smallest suitable baseline (or direct context/structured lookup if RAG is unnecessary).
3. Evaluate on real questions with trusted evidence. Keep a separate held-out set and enough examples per critical category; 10–20 discovery questions are only a starting point.
4. Measure retrieval recall@k where labels exist, answer correctness/groundedness, citation accuracy, appropriate abstention, access isolation, update lag, p95 latency, throughput and cost. Review by question category, not just overall averages.
5. For each proposed upgrade, compare baseline and candidate on the same questions and budgets. Adopt only if it resolves a demonstrated gap or mandatory requirement; otherwise defer.
6. Agree measurable targets with client (no universal accuracy target), human escalation rules and launch approval. Test backups, monitoring, rate limits, failures, retries and peak load before production.

## 6. Architecture recommendation template (one per client)

| Decision | Selected option / justification / evidence / trade-off |
|---|---|
| Client goal and launch scope | |
| Mandatory constraints and prohibited data flows | |
| Data sources, volume, formats, permissions and update SLA | |
| Loading, chunking and embedding strategy | |
| Search, ranking, context and citations | |
| Advanced retrieval: enabled / selective / deferred, why | |
| Visual and graph handling | |
| Generation models, routing and hosting | |
| Storage, HNSW settings and capacity plan | |
| Caching, token and cost budgets | |
| Security, access, logging and retention | |
| Reliability, deployment and operational owners | |
| Estimated setup and monthly cost (low/base/peak) | |
| Acceptance targets, test set and launch approver | |
| Assumptions, unknowns, blockers, deferred features | |

Golden rule: do not sell a technique because it exists in the guide. Select it because the client's measured workload needs it, or because a mandatory constraint requires it. Security and safe failure behavior apply even to a tiny pilot.
