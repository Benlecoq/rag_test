# Production RAG — Baseline Guide

A practical reminder for designing, building and deploying reliable, cost-efficient RAG systems.

## 1. Start with the use case

Understand the client's data, needs, budget, document types, data volume, update frequency, privacy requirements, expected traffic and accuracy/latency targets. Always consider trade-offs between retrieval quality, speed, memory, cost and operational complexity.

**Start simple. Benchmark before optimizing. Scale only when necessary.**

## 2. Document loading

| Content | Tool | When to use |
|---|---|---|
| PDF | `PyMuPDFLoader` | Fast extraction, rich metadata, high-volume ingestion |
| Complex PDF | `UnstructuredPDFLoader` | Tables and complex layouts; slower and more resource-intensive |
| Web | `WebBaseLoader` | Web page text extraction |

Preserve source URLs, document IDs, page numbers, headings and access-control metadata. Keep tables, figures and their captions associated with their original context where possible.

## 3. Chunking

| Strategy | When to use |
|---|---|
| Recursive | Reliable, inexpensive default; respects natural text boundaries; good for well-formatted documents and prototypes |
| Semantic | Flowing, unstructured text with topic changes; consider when retrieval quality is critical |
| Late chunking | Contextualize document tokens before pooling individual chunk embeddings, so chunks retain surrounding context |
| Content-aware | Split according to the structure of code, legal documents, Markdown, tables, etc. |

- General starting point: **200–1,000 tokens per chunk**, with **10–20% overlap**.
- General documents: recursive, 500–1,000 as the course's suggested size (unit not specified in the slide).
- Complex technical text: semantic, adaptive size with a maximum length.
- Code: language-aware splitter, function/class boundaries.
- Markdown: header-based splitting.
- Legal: article, clause and section boundaries.
- Start with recursive for prototypes and simple structured documents. For suitable complex corpora, use semantic as primary and recursive as fallback; handle failures gracefully.
- Course 80/20 heuristic: recursive gets most of the way; semantic may provide the remaining improvement. This is not a measured universal performance ratio.
- Validate chunk quality and avoid breaking procedures, tables or important logical units.

## 4. Embeddings

- OpenAI `text-embedding-3-small`: 1,536 dimensions by default; good cost/quality trade-off.
- Gemini embeddings: potential free-tier option; 768 dimensions supported by some model configurations. Verify the model and tier before use.
- Keep query and document embedding models, dimensions and preprocessing compatible. Never mix incompatible embedding spaces; re-embed when changing models.
- Cache unchanged document embeddings. Version the embedding configuration.

## 5. Retrieval

### Hybrid search — strong default

Combine vector search (semantic meaning, paraphrases) with BM25 (lexical matching, product IDs, error codes, legal references and technical terminology). Use `EnsembleRetriever` or equivalent rank fusion, preferably RRF rather than directly mixing incompatible scores.

| Query type | BM25 weight | Vector weight |
|---|---:|---:|
| Codes / IDs heavy | 0.7 | 0.3 |
| Mixed — start here | 0.5 | 0.5 |
| Semantic / natural language heavy | 0.3 | 0.7 |

Tune using real query patterns. Preserve exact identifiers; BM25 is lexical relevance, not guaranteed exact matching. LangChain's in-memory `BM25Retriever` generally needs rebuilding when documents change; persistent search engines may support incremental indexing.

### Advanced retrieval

- `ParentDocumentRetriever`: search small child chunks, retrieve larger parent sections for context.
- `ContextualCompressionRetriever`: filter irrelevant documents or extract relevant passages; additional latency/cost and risk of removing evidence.
- `MultiQueryRetriever`: generate alternative search queries, merge and deduplicate results; improves recall but adds LLM calls and latency. Use selectively.
- Rerank and deduplicate candidates before assembling context. Use an evidence sufficiency check and bounded corrective retrieval when evidence is weak; abstain if still insufficient.
- Cite sources and provide clickable links to authorized documents, ideally with page/section references. Do not invent citations.

Suggested flow: hybrid search → rerank → parent expansion → conditional compression → evidence check → token budget → grounded generation with citations.

## 6. Five RAG failure modes

| Failure | Prevention |
|---|---|
| Bad chunking | Content-aware boundaries, test chunk sizes and overlap |
| Embedding mismatch | Compatible models, dimensions and versioned indexes |
| Retrieval noise | Hybrid search, filters, reranking, deduplication and compression |
| Context overflow | Token budgets, bounded top-k, context trimming and reserved output tokens |
| Hallucination | Evidence-based prompts, source citations, corrective retrieval and abstention |

## 7. Index tuning — HNSW (ChromaDB / pgvector)

- `M`: graph connections. Low (8–16) means smaller index and faster builds; high (32–62 in the course notes; 32–64 is a common range to test) means more memory and potentially better recall. Respect implementation limits.
- `ef_construction`: index-building search effort; higher values can improve index quality at the expense of build time.
- `ef_search`: query search effort. Low: 32–64; high: 200+. Test 64–128 for balance.
- Higher M → more connections → more RAM. Higher ef_search → more search work → usually slower, higher recall.

| Profile | M | ef_search | Priority |
|---|---:|---:|---|
| Prototype | 16 | 40 | Speed |
| Production | 16 | 100 | Balanced |
| High accuracy | 32 | 200 | Recall |

These are benchmark starting points, not guarantees. Balance accuracy, speed and memory; measure recall@k, p95 latency and index size.

## 8. Vector databases and scaling

- **ChromaDB:** simple, local/open-source option; useful for learning and prototypes.
- **pgvector:** PostgreSQL extension; control, SQL, metadata and relational data together; managed or self-hosted.
- **Pinecone:** fully managed cloud vector database; minimizes database infrastructure management and maintenance.

### Course decision framework

| Scale | Suggested option | Reason |
|---|---|---|
| <100K vectors | Chroma / local | Free software, simple |
| 100K–1M | Pinecone serverless | Low operational effort |
| 1M–10M | Managed pgvector | Potentially cost-effective |
| 10M+ | Self-hosted pgvector | Potential infrastructure savings |

Alternative course rule: under 1M, a single pgvector instance is a reasonable option. Over 1M, choose managed/Pinecone if there is no DevOps team; with a DevOps team, consider self-hosted pgvector if cost is the priority, or Pinecone for convenience otherwise. Managed pgvector is also an option at any suitable scale.

- Managed: provider handles much of scaling and operations; less control, potentially higher usage costs.
- Self-hosted: greater control, significant operational responsibility (backups, upgrades, availability, monitoring, recovery).
- Vertical scaling: add RAM/CPU; course heuristic is under 5–10M vectors.
- Horizontal scaling: partition/shard if needed; course heuristic is over 10M vectors.
- Most applications never need sharding. Vector count alone does not determine capacity: dimensions, indexes, query load, filtering and hardware matter.
- Self-host when measured monthly savings outweigh operational costs. Zero ops capacity → managed.

### Illustrative monthly costs from the course slides

| Vectors | Pinecone | Managed pgvector | Self-hosted pgvector |
|---|---:|---:|---:|
| 500K | $30 | $35 | $20 |
| 5M | $400 | $100 | $75 |
| 50M | $1,500+ | $400 | $300 |

Course examples only, not verified prices or like-for-like capacity benchmarks. Self-hosting may save substantial amounts at scale, but include staff time, replicas, backups and infrastructure in total cost.

### Production hosting — course estimates

| Provider | Reference monthly cost | Positioning |
|---|---:|---|
| Supabase | $25 | First choice for this project |
| Neon | $19 | Serverless PostgreSQL |
| AWS RDS | $60 | Enterprise / managed PostgreSQL |

These are unverified reference estimates from the notes, not current quotes. Actual cost depends on plan, compute, storage, region and traffic.

## 9. Cost and performance optimization

| Technique | Course savings estimate | Effort |
|---|---:|---|
| Reduce embedding dimensions (1,536 → 512) | 30–60% | Low |
| Quantization (float32 → int8) | 50–75% | Medium |
| Batch queries / requests | 10–30% | Low |
| Cache frequent queries | 10–40% | Medium |
| Right-size infrastructure | 20–50% | Low |

Savings are illustrative, workload-dependent and not additive. Dimension reduction and quantization primarily reduce vector storage/memory; they do not necessarily reduce embedding API charges. Use only supported configurations and benchmark recall. Batch requests when delays are acceptable; avoid over-provisioning. Start with low-effort, high-impact options.

### Token budgets

- Estimate full prompt usage before generation (system prompt, history, retrieved context, images and output reserve).
- Trim context or reject requests exceeding hard limits; bound total tokens, retrieval attempts and expensive auxiliary calls.
- Log actual usage and cost by user/tenant in LangSmith or equivalent to identify cost drivers.
- Use model routing, local models where appropriate, and conditional multi-query/compression.

### Caching

- Embedding cache: avoid recomputing unchanged embeddings.
- Retrieval cache: LRU cache for vector similarity search results; avoid redundant embedding and retrieval calls.
- Response cache: TTL (e.g. 300 seconds); Redis for shared cache across instances, persistence if configured.
- Semantic cache: embed query → search cached query vectors → reuse response if similarity exceeds a calibrated threshold (e.g. 0.95) and context/permissions match.
- Include tenant, authorization scope, conversation context, model/prompt and document/index version in cache keys. Invalidate when documents or permissions change. Never cache failed responses or reuse answers for merely similar but materially different questions.
- Track cache hit/miss rates, expose protected cache statistics, bound memory and evict expired entries.

## 10. Security — Supabase and API

- Always enable RLS on exposed Supabase tables and configure appropriate policies. Privileged postgres/service roles can bypass RLS; enabling it alone is insufficient.
- Store tenant/user identifiers in document metadata.
- Mandatory authorization filters in vector AND BM25 retrieval.
- Restricted database roles and least privilege.
- Tenant-aware caching; authorize parent documents and source citations too.
- Authenticate users; validate requests with Pydantic; rate-limit requests (SlowAPI, e.g. 20/minute as a starting point).
- Input sanitization and prompt injection checks; treat retrieved content as untrusted data too. Regex checks are only a basic defense.
- Detect and mask PII in inputs and outputs where required by the use case and permissions.
- Validate model output before returning or caching it.
- Non-root Docker user; secrets in environment variables or secret manager, never hardcoded or committed.
- Local Ollama can reduce external model-provider exposure, but cloud databases/tracing and internal leakage still require protection.

## 11. Reliability

- Primary model → bounded retries for transient errors with exponential backoff and jitter → fallback model → graceful error response.
- Circuit breaker and timeouts; do not retry permanent failures indefinitely.
- Keep fallback models within the same privacy policy.
- Health/readiness endpoint; check actual critical dependencies where appropriate.
- No stack traces or sensitive exception details returned to clients.
- Bound concurrency and avoid blocking async API endpoints with synchronous inference.

## 12. Observability — three pillars

| Pillar | Role |
|---|---|
| Structured JSON logging | What happened: searchable application events and errors |
| Metrics collection | How much happened: numerical measurements for dashboards |
| Instrumented LLM | Wrap LLM calls and RAG stages to record both, plus traces |

- Python `logging` / `JSONFormatter`: emit logs to stdout/stderr and collect via hosting platform native logging. LangSmith traces complement logs; it is not the primary general-purpose log store.
- Prometheus: scrape/store numerical metrics; Grafana for dashboards and alerts. For centralized logs use hosting logs, Loki or Datadog. Datadog is an alternative managed monitoring platform.
- LangSmith: trace every request when privacy and budget permit; sample/redact or disable external tracing for sensitive workloads.
- Monitor request volume, error rates, retrieval/generation latency (p50/p95/p99), actual tokens, costs, cache hits, CPU/RAM/GPU, database connections and queue depth.
- Include request IDs and authorized user/tenant identifiers in appropriate logs; avoid sensitive content and high-cardinality metric labels.
- Expose protected `/metrics` (Prometheus format if scraped by Prometheus) and `/cache/stats`; persist metrics outside the process. Configure retention and alerts.

### Production monitoring — default stack

- **Python logging:** Structured JSON logs emitted to stdout.
- **Grafana Alloy:** Collect and forward logs and metrics.
- **Grafana Loki:** Centralized log storage and search.
- **Prometheus:** Numerical application and infrastructure metrics.
- **Grafana:** Dashboards, monitoring and alerts.
- **LangSmith:** Optional LLM-specific tracing and RAG evaluation.

Prefer native hosting logs for simple applications and Grafana Cloud for scalable, centralized monitoring. Self-host for sensitive workloads. Redact confidential data before exporting logs and configure retention policies to control costs. Avoid Datadog unless its additional capabilities justify the expense.

## 13. Production API request flow

Priority hierarchy: **Security → Cost optimization → Error handling → Monitoring**. All four apply throughout the request.

```mermaid
flowchart TD
    A[Client request] --> B[Authentication and rate limiter]
    B --> C[Security middleware: injection check and PII masking]
    C --> D{Authorized cache hit?}
    D -->|Yes| E[Cached response]
    D -->|No| F[Retrieval and token budget]
    F --> G[Primary model]
    G -->|Transient failure| H[Bounded retries and fallback]
    G -->|Success| I[Output validation and citations]
    H -->|Success| I
    H -->|Failure| J[Graceful error]
    I --> K[Cache validated successful response]
    E --> L[Metrics and logging]
    K --> L
    J --> L
    L --> M[JSON response]
```

The course diagram groups model execution under output validation; keep them separate in implementation: generate first, validate afterward. Record rejected and failed requests as well as successes.

## 14. Production readiness checklist

### Security
- [ ] Input validation and prompt injection defenses tested.
- [ ] PII protection and output validation tested.
- [ ] Authentication, authorization, RLS and tenant isolation tested.
- [ ] Rate limiting and Pydantic request validation enabled.
- [ ] Docker runs as non-root; secrets are not hardcoded.

### Performance and reliability
- [ ] Response cache with TTL, safe invalidation and statistics endpoint.
- [ ] Token budget and context limits enforced.
- [ ] Model fallback chain and bounded retries with exponential backoff.
- [ ] Circuit breaker, timeouts and graceful errors; no client stack traces.
- [ ] Health/readiness checks and realistic load tests.
- [ ] Retrieval quality evaluated on representative questions (recall@k, groundedness, citations and unanswerable queries).

### Observability
- [ ] LangSmith tracing configured according to privacy requirements.
- [ ] Structured JSON logs collected by hosting platform.
- [ ] Metrics collection for latency, tokens, errors and cache.
- [ ] Protected metrics endpoint, persistent metrics and alerts.

### Deployment
- [ ] Docker container with health check.
- [ ] Docker Compose for local/staging.
- [ ] `.env.example` documented, without real secrets.
- [ ] Unit and integration tests written and passing.
- [ ] Backups and recovery plan tested before production.

---

**Golden rule:** Optimize for the client's actual workload, not theoretical scale. Retrieve relevant, authorized evidence, fit it within a controlled budget, generate grounded answers, measure the results and improve only where necessary.

## Long Context vs. RAG

### Use Long Context when:
- Document corpus is small (<50K tokens).
- Query volume is low (<100 queries/day).
- Entire document analysis is required.
- Documents change frequently (no re-embedding overhead).
- Simplicity is more important than cost optimization.

### Use RAG when:
- Document corpus is large (>100K tokens).
- Query volume is high (thousands of queries/day).
- Users ask about specific topics rather than entire documents.
- Cost and latency matter.
- Citations and source tracking are important.
- Documents are relatively stable.

### Hybrid Approach — Best of Both

1. Use RAG to retrieve relevant candidate documents/chunks.
2. Load larger sections or full documents into the LLM's context,
   within the available token budget.
3. Generate a detailed, context-aware answer with citations.

Best for complex questions requiring both precise retrieval and
deep document analysis.

### Golden Rule

It is not RAG vs. Long Context, but RAG AND Long Context.
Use both strategically depending on query complexity, document
size, latency requirements and budget.

The token and query volume thresholds above are starting
heuristics, not strict production limits.

## Contextual Retrieval

Standard chunking can cause chunks to lose important context from
their original document. Contextual Retrieval solves this by adding
document-specific context BEFORE embedding.

### How it works

1. Split the document into chunks.
2. Provide the original document and each chunk to an LLM.
3. Generate a short 1–2 sentence contextual prefix for each chunk.
4. Prepend the generated context to the original chunk.
5. Embed and index the enriched chunk.
6. Combine contextual embeddings with BM25 hybrid search.

### Example

Original chunk:
"The company's revenue increased by 15%."

Contextualized chunk:
"This section is from Apple's 2024 annual financial report,
discussing European revenue performance.
The company's revenue increased by 15%."

### When to use

- Documents contain important context in headers and titles.
- Entities are referenced indirectly ("the company", "they", "it").
- Documents come from multiple sources.
- Technical, legal or financial documents require precise context.
- Standard chunking produces ambiguous or incomplete chunks.
- Retrieval accuracy is critical.

### Production considerations

- Cost: ~$0.01–0.05 per document for context generation.
- One-time processing cost at indexing time for unchanged documents.
- Latency: approximately 1–2 additional seconds per chunk during indexing.
- Batch process documents offline to accelerate ingestion.
- No additional LLM contextualization call at query time.
- Storage: enriched chunks are approximately 20–30% larger.
- Cache generated context to avoid unnecessary recomputation.
- Regenerate context when source documents change.
- Preserve original chunks and metadata for accurate citations.

### Benefits

- Reduces context loss caused by chunking.
- Improves retrieval relevance and accuracy.
- Reduces ambiguous search results.
- Works well with BM25 and vector hybrid search.
- Anthropic reported up to 67% fewer retrieval failures when
  combining contextual embeddings, contextual BM25 and reranking.

### Golden Rule

Contextualize BEFORE embedding, not after retrieval.

Contextual Retrieval enriches chunks during ingestion, whereas
ContextualCompressionRetriever removes irrelevant information
during retrieval. Both techniques can be combined.

Cost, latency, storage and retrieval improvement figures are
illustrative estimates, not guaranteed production benchmarks.

## Late Chunking

Traditional chunking splits documents before embedding, causing
individual chunks to lose surrounding document context.

Late Chunking preserves document-level context by contextualizing
the entire document BEFORE producing individual chunk embeddings.

### How it works

Traditional chunking:
Full document → Split text → Embed each chunk independently

Late chunking:
Full document → Generate contextualized token embeddings →
Split token embeddings by chunk boundaries → Pool into chunk vectors

Each chunk embedding retains information from the surrounding
document, improving semantic retrieval.

### Example

Document: Steve Jobs founded Apple in 1976.

Subsequent chunk: "He later founded NeXT Computer."

- Traditional chunking: The embedding may not associate "He"
  with Steve Jobs.
- Late chunking: The embedding retains the surrounding context,
  helping associate "He" with Steve Jobs.

### When to use

- Long and complex technical documents.
- Documents with frequent pronoun references.
- Documents with strong dependencies between sections.
- When isolated chunks lose important semantic meaning.
- When retrieval accuracy is critical.

### Implementation options

1. Native Late Chunking
   - Jina Embeddings or specialized embedding models.
   - Requires token-level embeddings and long-context support.
   - Preserves document context during embedding.

2. Contextual Retrieval
   - Prepend LLM-generated context before embedding each chunk.
   - Compatible with standard embedding models.
   - Additional LLM cost during indexing.
   - Alternative to native late chunking, not the same technique.

3. ParentDocumentRetriever
   - Search small chunks and retrieve larger parent sections.
   - Restores context at retrieval time.
   - Does not improve the original child embeddings.

4. Overlap + Document Headers
   - Use 10–20% chunk overlap.
   - Prepend document titles or existing summaries to chunks.
   - Simple, inexpensive, but limited context preservation.

### Estimated retrieval accuracy improvements

| Approach             | Improvement | Trade-off          |
|----------------------|-------------|--------------------|
| Overlapping chunks   | +3–5%       | Additional storage |
| Contextual Retrieval | +15–20%     | LLM indexing cost  |
| Late Chunking        | +10–12%     | Specialized model  |
| Combined approaches  | +25–30%     | Higher complexity  |

Figures are illustrative estimates from the course, not
guaranteed or necessarily additive improvements.

### Production recommendations

- Start with contextual retrieval and meaningful chunk overlap.
- Consider native late chunking with compatible embedding models.
- Combine with ParentDocumentRetriever when larger context is needed.
- Respect the embedding model's maximum context window.
- Maintain embedding compatibility between indexing and querying.
- Benchmark retrieval quality before increasing complexity.

Standard OpenAI embeddings do not expose the token-level
representations required for true late chunking.

### Golden Rule

- Traditional chunking: Split → Embed.
- Late chunking: Contextualize tokens → Split → Pool.
- Contextual Retrieval: Enrich chunks → Embed.
- ParentDocumentRetriever: Retrieve small → Return larger context.

These techniques are complementary and can be combined
strategically to reduce context loss and retrieval failures.



*Source note: consolidated from the supplied course screenshots and personal notes. Course percentages, costs, vector thresholds and tuning profiles are retained as heuristics, not independently verified benchmarks. The slide's claim that 90% of RAG projects fail is not treated as an established statistic. Checklists are targets, not a certification that the current application passes them. Clarifications on embedding compatibility, authorization, caching, observability and request ordering are implementation safeguards added to reconcile the notes.*
