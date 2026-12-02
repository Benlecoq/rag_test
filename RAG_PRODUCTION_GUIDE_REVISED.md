# Production RAG — Baseline Guide

A practical, reusable reference for designing, building and deploying reliable, cost-efficient RAG systems.

Each topic is organized around purpose, tools, when to use it, trade-offs and production considerations where applicable. Start with the baseline and add advanced techniques only when the workload warrants them.

> All course prices, savings, improvement percentages, tuning profiles and scale thresholds are illustrative, not verified current pricing or universal benchmarks.

## Contents

- [1. Start with the use case](#1-start-with-the-use-case)
- [2. Document loading](#2-document-loading)
- [3. Chunking](#3-chunking)
- [4. Embeddings](#4-embeddings)
- [5. Hybrid search and advanced retrieval](#5-hybrid-search-and-advanced-retrieval)
- [6. Long Context vs. RAG](#6-long-context-vs-rag)
- [7. Contextual Retrieval](#7-contextual-retrieval)
- [8. Late Chunking](#8-late-chunking)
- [9. Agentic RAG with LangGraph](#9-agentic-rag-with-langgraph)
- [10. GraphRAG (Knowledge Graph-based RAG)](#10-graphrag-knowledge-graph-based-rag)
- [11. Multimodal RAG with ColPali](#11-multimodal-rag-with-colpali)
- [12. Five RAG failure modes](#12-five-rag-failure-modes)
- [13. Index tuning — HNSW (ChromaDB / pgvector)](#13-index-tuning--hnsw-chromadb--pgvector)
- [14. Vector databases, hosting and scaling](#14-vector-databases-hosting-and-scaling)
- [15. Cost and performance optimization](#15-cost-and-performance-optimization)
- [16. Security — Supabase and API](#16-security--supabase-and-api)
- [17. Reliability](#17-reliability)
- [18. Observability — three pillars](#18-observability--three-pillars)
- [19. Production API request flow](#19-production-api-request-flow)
- [20. Production readiness checklist](#20-production-readiness-checklist)
- [21. Quick reference — tool stack and technique selection](#21-quick-reference--tool-stack-and-technique-selection)

---

## 1. Start with the use case

RAG is an architecture for retrieving relevant evidence and generating grounded answers. Design it around the client's actual workload, not theoretical scale.

### What to establish

- Data: document types, volume, structure, update frequency and visual content.
- Users: expected traffic, query types, accuracy requirements and access permissions.
- Constraints: budget, latency, privacy, hardware and operational capacity.

### Trade-offs

Retrieval quality vs. speed vs. memory vs. cost vs. operational complexity. More sophisticated retrieval can improve recall but also increase indexing time, query latency and maintenance.

### Golden Rule

Start simple. Benchmark before optimizing. Scale only when necessary.

## 2. Document loading

Load documents into a consistent representation while preserving their structure, provenance and permissions.

### Tools and when to use

| Content | Tool | When to use | Trade-off |
|---|---|---|---|
| PDF | `PyMuPDFLoader` | High-volume, mostly text-based PDFs | Fast, rich metadata; complex layout may be lost |
| Complex PDF | `UnstructuredPDFLoader` | Tables and complex layouts | Richer structure; slower and more resource-intensive |
| Web | `WebBaseLoader` | Web page text extraction | Simple; may miss dynamic or visual content |
| Visual PDF | PyMuPDF / `pdf2image` | Render pages for multimodal RAG | Preserves visual information; extra compute and storage |

### Production considerations

Preserve source URLs, document IDs, page numbers, headings and access-control metadata. Keep tables, figures and their captions associated with their original context where possible.

### Golden Rule

Choose the loader according to the document, not the convenience of the API.

## 3. Chunking

Split documents into searchable units without destroying the meaning of the original text.

### Strategies and when to use

| Strategy | When to use |
|---|---|
| Recursive | Reliable, inexpensive default; respects natural text boundaries; good for well-formatted documents and prototypes |
| Semantic | Flowing, unstructured text with topic changes; consider when retrieval quality is critical |
| Late chunking | Contextualize document tokens before pooling individual chunk embeddings, so chunks retain surrounding context |
| Content-aware | Split according to the structure of code, legal documents, Markdown, tables, etc. |

### Starting configuration and production considerations

- General starting point: **200–1,000 tokens per chunk**, with **10–20% overlap**.
- General documents: recursive, 500–1,000 as the course's suggested size (unit not specified in the slide).
- Complex technical text: semantic, adaptive size with a maximum length.
- Code: language-aware splitter, function/class boundaries.
- Markdown: header-based splitting.
- Legal: article, clause and section boundaries.
- Start with recursive for prototypes and simple structured documents. For suitable complex corpora, use semantic as primary and recursive as fallback; handle failures gracefully.
- Course 80/20 heuristic: recursive gets most of the way; semantic may provide the remaining improvement. This is not a measured universal performance ratio.
- Validate chunk quality and avoid breaking procedures, tables or important logical units.

### Trade-offs

Small chunks improve retrieval precision but can lose context. Larger chunks preserve context but increase noise and token usage. Semantic splitting adds indexing work; overlap adds storage and redundant text.

### Golden Rule

Start recursive; move to semantic or content-aware splitting when evaluation justifies it.

## 4. Embeddings

Convert documents and queries into vectors in a shared semantic space.

### Tools and when to use

| Model | When to use | Trade-off |
|---|---|---|
| OpenAI `text-embedding-3-small` | General-purpose baseline; 1,536 dimensions by default | Good cost/quality balance; external API |
| Gemini embeddings | Potential free-tier option; 768 dimensions supported by some configurations | Verify model, limits and tier |
| Local Nomic Embed Text via Ollama | Private or local inference | No per-call API fees; local compute and model evaluation |
| Jina / specialized token-level models | Native late chunking | Special model and longer input processing |
| ColPali / ColQwen2 | Visual page retrieval | Multi-vector indexing and more compute |

### Production considerations

- Keep query and document embedding models, dimensions and preprocessing compatible. Never mix incompatible embedding spaces; re-embed when changing models.
- Cache unchanged document embeddings. Version the embedding configuration.

### Golden Rule

Never mix incompatible embedding spaces. Benchmark any change and reindex when required.

## 5. Hybrid search and advanced retrieval

### How it works — hybrid search

Combine vector search (semantic meaning, paraphrases) with BM25 (lexical matching, product IDs, error codes, legal references and technical terminology). Use `EnsembleRetriever` or equivalent rank fusion, preferably RRF rather than directly mixing incompatible scores.

| Query type | BM25 weight | Vector weight |
|---|---:|---:|
| Codes / IDs heavy | 0.7 | 0.3 |
| Mixed — start here | 0.5 | 0.5 |
| Semantic / natural language heavy | 0.3 | 0.7 |

Tune using real query patterns. Preserve exact identifiers; BM25 is lexical relevance, not guaranteed exact matching. LangChain's in-memory `BM25Retriever` generally needs rebuilding when documents change; persistent search engines may support incremental indexing.

### Tools and advanced retrieval

- `ParentDocumentRetriever`: search small child chunks, retrieve larger parent sections for context.
- `ContextualCompressionRetriever`: filter irrelevant documents or extract relevant passages; additional latency/cost and risk of removing evidence.
- `MultiQueryRetriever`: generate alternative search queries, merge and deduplicate results; improves recall but adds LLM calls and latency. Use selectively.
- Rerank and deduplicate candidates before assembling context. Use an evidence sufficiency check and bounded corrective retrieval when evidence is weak; abstain if still insufficient.
- Cite sources and provide clickable links to authorized documents, ideally with page/section references. Do not invent citations.

### Production workflow

Suggested flow: hybrid search → rerank → parent expansion → conditional compression → evidence check → token budget → grounded generation with citations.

### When to use and trade-offs

| Technique | When to use | Trade-off |
|---|---|---|
| BM25 + vector (`EnsembleRetriever`) | Mixed queries, codes, IDs, paraphrases | Two indexes to maintain |
| `ParentDocumentRetriever` | Small hits lack context | Larger prompts and parent storage |
| `ContextualCompressionRetriever` | Retrieved text contains noise | Additional computation; may discard evidence |
| `MultiQueryRetriever` | Ambiguous wording or low recall | Extra LLM calls and latency |
| Reranking | Candidate order is unreliable | Extra scoring time and cost |

### Golden Rule

Start with balanced hybrid retrieval and add advanced techniques only to address measured failures.

## 6. Long Context vs. RAG

Long context sends the selected full documents directly to an LLM; RAG retrieves relevant passages first.

### When to use Long Context
- Document corpus is small (<50K tokens).
- Query volume is low (<100 queries/day).
- Entire document analysis is required.
- Documents change frequently (no re-embedding overhead).
- Simplicity is more important than cost optimization.

### When to use RAG
- Document corpus is large (>100K tokens).
- Query volume is high (thousands of queries/day).
- Users ask about specific topics rather than entire documents.
- Cost and latency matter.
- Citations and source tracking are important.
- Documents are relatively stable.

### How it works — hybrid approach

1. Use RAG to retrieve relevant candidate documents/chunks.
2. Load larger sections or full documents into the LLM's context,
   within the available token budget.
3. Generate a detailed, context-aware answer with citations.

Best for complex questions requiring both precise retrieval and
deep document analysis.

### Trade-offs

Long context is simpler and supports whole-document analysis, but may consume more tokens. RAG requires indexing and retrieval, but limits context and can be more economical for repeated queries. Both can preserve citations with source metadata.

### Golden Rule

It is not RAG vs. Long Context, but RAG AND Long Context.
Use both strategically depending on query complexity, document
size, latency requirements and budget.

The token and query volume thresholds above are starting
heuristics, not strict production limits.

## 7. Contextual Retrieval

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

### Trade-offs and production considerations

- Cost: ~$0.01–0.05 per document for context generation.
- One-time processing cost at indexing time for unchanged documents.
- Latency: approximately 1–2 additional seconds per chunk during indexing.
- Batch process documents offline to accelerate ingestion.
- No additional LLM contextualization call at query time.
- Storage: enriched chunks are approximately 20–30% larger.
- Cache generated context to avoid unnecessary recomputation.
- Regenerate context when source documents change.
- Preserve original chunks and metadata for accurate citations.

### Benefits and retrieval quality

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

## 8. Late Chunking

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

### Tools and implementation options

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

### Trade-offs and estimated retrieval accuracy improvements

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

## 9. Agentic RAG with LangGraph

Traditional RAG is a one-shot process: retrieve documents and
generate an answer without evaluating retrieval quality.

Agentic RAG introduces evaluation, decision-making and retry loops,
allowing the system to self-correct before generating an answer.

### Traditional RAG vs. Agentic RAG

Traditional:
Query → Retrieve → Generate

Agentic:
Query → Retrieve → Evaluate → Rewrite if needed → Retrieve again
→ Generate or Fallback

### How it works

1. Retrieve candidate documents from the vector database.
2. Grade each document's relevance using an LLM.
3. Filter out irrelevant documents.
4. Evaluate overall retrieval quality.
5. If relevance is sufficient, generate an answer with citations.
6. If relevance is insufficient, rewrite the query and retry.
7. If all retries fail, generate a graceful fallback when
   no relevant information is available.

### Tools and implementation — LangGraph

Use StateGraph to create a cyclic, stateful retrieval workflow.

State:
- Original query
- Rewritten query
- Retrieved documents
- Generated answer
- Relevance score
- Retry count
- Maximum retries

Nodes:
- retrieve_documents: Retrieve candidate documents.
- grade_documents: Evaluate and filter retrieved documents.
- rewrite_query: Reformulate the query to improve retrieval.
- generate_answer: Generate a grounded answer with citations.
- generate_fallback: Handle unsuccessful retrieval gracefully.

Conditional edges determine which node to execute next.

### Document grading

Use an LLM to assign each retrieved document a relevance score.

| Score | Meaning                          |
|-------|----------------------------------|
| 1.0   | Highly relevant, directly answers |
| 0.7   | Somewhat relevant                |
| 0.3   | Marginally relevant              |
| 0.0   | Completely irrelevant            |

Starting configuration from the course:
- Top K: 3 documents.
- Document relevance threshold: 0.5.
- Average relevance threshold: 0.5.
- Maximum retrieval retries: 2.

These parameters must be evaluated against real queries.

### Query rewriting

When retrieval quality is insufficient:
- Add synonyms and related terminology.
- Make the question more specific.
- Rephrase the query to match documentation terminology.
- Preserve the original user intent.
- Retrieve again using the rewritten query.
- Generate the final answer using the original question.

### Routing logic

- Sufficient relevance → Generate.
- Insufficient relevance + retries remaining → Rewrite and retrieve.
- No relevant documents + retries exhausted → Fallback.

The course allows generation with remaining documents after retries
are exhausted. For stricter production grounding, abstain when
the available evidence is insufficient to answer the question.

### When to use Agentic RAG

- Complex queries requiring reformulation.
- High-stakes applications where answer accuracy matters.
- Large, heterogeneous knowledge bases.
- Technical documentation with specialized terminology.
- User-facing applications requiring reliable answers.
- When traditional RAG frequently retrieves irrelevant documents.

### Trade-offs and production considerations

- Additional LLM calls increase latency and computational costs.
- Use smaller or local LLMs for grading and query rewriting.
- Limit retries to prevent infinite loops.
- Enforce cumulative token, latency and cost budgets.
- Reuse the existing vector store instead of rebuilding it.
- Log relevance scores, rewritten queries and retry counts.
- Validate grader outputs instead of blindly trusting them.
- Evaluate evidence sufficiency, not just document relevance.
- Preserve source metadata and clickable citations.
- Combine with hybrid search, reranking, parent-child retrieval
  and contextual compression when beneficial.
- Treat retrieved documents as untrusted data.
- Never relax authorization filters during corrective retrieval.

### Benefits

- Self-correcting retrieval.
- Reduced retrieval noise.
- Improved retrieval relevance.
- Better handling of ambiguous questions.
- Reduced hallucination risk.
- Graceful failure when information is unavailable.

### Golden Rule

Never blindly trust the first retrieval results.

Retrieve → Evaluate → Correct → Verify → Generate.

Use LangGraph to orchestrate bounded corrective retrieval loops.
Prioritize sufficient evidence over generating an answer at all costs.

## 10. GraphRAG (Knowledge Graph-based RAG)

Traditional RAG can struggle with multi-hop reasoning because
vector similarity does not explicitly traverse relationships
between entities across multiple documents.

GraphRAG builds a knowledge graph from documents, enabling
relationship-based retrieval, multi-hop reasoning and global
understanding of a knowledge base.

### Core concepts

- Nodes: Entities (people, companies, machines, components, concepts).
- Edges: Relationships between entities (WORKS_FOR, PART_OF,
  DEPENDS_ON, MANAGES, LOCATED_IN).
- Graph traversal: Following relationships to retrieve connected
  information across multiple documents.

### Example

Question: "Which employees work in the same department as
the CEO's assistant?"

Graph traversal:
CEO → Assistant → Department → Other employees

Traditional vector search might miss intermediate relationships.
GraphRAG explicitly follows these connections.

Technical documentation example:
Machine → Component → Error code → Cause → Repair procedure

### Architecture

Indexing phase:
1. Load and chunk documents.
2. Use an LLM to extract entities and relationships.
3. Build a knowledge graph.
4. Detect communities (groups of related entities).
5. Generate summaries of each community.

Query phase:
1. Identify entities in the user's question.
2. Retrieve relevant entities and relationships.
3. Traverse the knowledge graph.
4. Provide relevant evidence to the LLM.
5. Generate a grounded answer with citations.

### Two search modes

Local Search:
- Focuses on specific entities and their relationships.
- Supports multi-hop reasoning.
- Best for questions about specific connections.

Global Search:
- Uses community summaries.
- Aggregates knowledge across multiple documents.
- Best for identifying themes, trends and relationships
  across the entire knowledge base.

### Tools and implementation options

| Tool                   | Advantage                | Trade-off              |
|------------------------|--------------------------|------------------------|
| NetworkX               | Simple local prototyping | Limited scalability    |
| Microsoft GraphRAG     | Full GraphRAG framework  | Expensive indexing     |
| LangGraph + Neo4j      | Flexibility and control  | More infrastructure    |
| LlamaIndex             | Easier integration       | Framework dependency   |
| Hybrid Vector + Graph  | Combines both approaches | Added complexity       |

### Hybrid approach — Vector + Graph

1. Use hybrid search (BM25 + vector) to retrieve relevant chunks.
2. Identify entities in the retrieved documents.
3. Traverse the knowledge graph for additional relationships.
4. Combine graph evidence with original document chunks.
5. Generate a grounded answer with clickable citations.

Use standard RAG for simple questions and activate graph retrieval
when relationship-based or multi-hop reasoning is required.

### When to use GraphRAG

- Complex technical documentation.
- Machine components and dependencies.
- Organizational structures.
- Legal and regulatory documents.
- Research papers and interconnected knowledge.
- Questions involving multiple entities or documents.
- Global summarization across large knowledge bases.

### When NOT to use GraphRAG

- Simple factual retrieval.
- Small document collections (e.g. fewer than 100 documents).
- Frequently changing data requiring immediate indexing.
- Cost-sensitive applications where standard RAG is sufficient.
- Documents without meaningful entity relationships.

### Trade-offs and production considerations

- Higher indexing costs due to LLM-based entity extraction.
- Additional infrastructure and storage requirements.
- Entity extraction can introduce incorrect relationships.
- Deduplicate entities and resolve aliases.
- Preserve source references for every node and relationship.
- Update graph relationships when source documents change.
- Limit traversal depth to prevent excessive latency and noise.
- Enforce tenant isolation throughout graph traversal.
- Validate extracted relationships against source documents.
- Use local LLMs for entity extraction when privacy matters.
- Activate GraphRAG selectively to control complexity and costs.

### Golden Rule

Traditional RAG retrieves information based on similarity.
GraphRAG retrieves information based on relationships.
Agentic RAG evaluates retrieval and decides what to do next.

These approaches are complementary:

Hybrid Search → Relevance Evaluation → Graph Traversal (if needed)
→ Context Assembly → Grounded Answer

Start with standard hybrid RAG. Introduce GraphRAG when evaluation
demonstrates that multi-hop reasoning or relationship-based
retrieval is a genuine limitation.

## 11. Multimodal RAG with ColPali

Traditional text-based RAG can lose important visual information
during document extraction, including:
- Table structure, rows and columns.
- Charts, graphs and trends.
- Diagrams, flowcharts and relationships.
- Mathematical equations.
- Visual indicators, annotations and document layout.

Multimodal RAG preserves and retrieves visual information by
processing documents as images rather than relying solely on text.

### Traditional RAG vs. Multimodal RAG

Traditional:
PDF → Extract text → Chunk → Embed text → Retrieve → LLM

Multimodal:
PDF → Convert pages to images → Embed images → Retrieve relevant
page images → Vision LLM → Answer

### ColPali

ColPali is a visual document retrieval model based on PaliGemma,
Google's vision-language model.

- Embeds document pages directly as images.
- Captures textual information and visual layout.
- Matches text queries against document images.
- Does not require traditional text extraction or OCR.
- Uses multiple vectors per page and late-interaction scoring.
- Returns relevant page images to a vision-capable LLM.

ColPali handles retrieval, while the vision LLM handles generation.

### Implementation

Indexing phase:
1. Convert PDF pages into images using pdf2image (e.g. 150 DPI).
2. Generate visual embeddings using ColPali.
3. Store embeddings in a compatible vector database.
4. Store original page images and associated metadata.
5. Preserve document IDs, page numbers and source references.

Query phase:
1. Embed the user's text query using ColPali.
2. Search document page embeddings using late-interaction scoring.
3. Retrieve the most relevant page images (e.g. top 3).
4. Send retrieved images and the question to a vision LLM.
5. Generate a grounded answer with clickable page-level citations.

### Tools

| Tool                  | Purpose                         |
|-----------------------|---------------------------------|
| pdf2image             | Convert PDF pages into images   |
| Pillow                | Image processing                |
| ColPali / colpali-engine | Visual document retrieval    |
| PyTorch               | Model inference                 |
| Vector database       | Store and search embeddings     |
| Vision LLM            | Analyze retrieved page images   |
| GPU                   | Accelerate visual inference     |

Vision LLM options include OpenAI and Claude vision-capable models,
or compatible locally hosted vision models through Ollama.

### When to use Multimodal RAG

- Financial reports: complex tables, charts and footnotes.
- Technical documentation: diagrams, flowcharts and architecture.
- Machine manuals: exploded views, wiring diagrams and schematics.
- Scientific papers: figures, equations and data visualizations.
- Legal documents: formatted contracts and signature pages.
- Medical records: clinical charts and lab results, with appropriate
  privacy and accuracy safeguards.
- Scanned PDFs where text extraction is unreliable.

### When NOT to use Multimodal RAG

- Plain text documents, articles and novels.
- Simple structured data such as CSV files.
- Documents where text extraction works reliably.
- Latency-sensitive applications where text retrieval is sufficient.
- Cost-sensitive applications without meaningful visual content.

### Trade-offs and cost comparison (illustrative course estimates)

| Operation          | Text RAG     | Multimodal RAG |
|--------------------|--------------|----------------|
| Embedding per page | $0.0001      | $0.001         |
| Generation/query   | $0.01        | $0.10          |

Multimodal RAG can be significantly more expensive due to visual
embedding computation, image storage and vision model inference.

The course estimates approximately 10x higher costs, but actual
costs depend on models, hardware, image resolution and workload.

### Hybrid Approach — Text + Visual RAG

Do not process every document visually by default.

1. Extract and index text using the traditional RAG pipeline.
2. Identify pages containing meaningful visual information.
3. Index those pages with visual embeddings.
4. Route queries to text retrieval, visual retrieval or both.
5. Combine relevant text chunks and page images.
6. Generate an answer using an appropriate LLM.

Text questions → BM25 + vector search → Text LLM

Visual questions → ColPali → Vision LLM

Complex questions → Text + visual retrieval → Vision LLM

### Production considerations

- Generate visual embeddings once at indexing time.
- Batch image processing to improve ingestion throughput.
- Use GPUs for efficient ColPali inference.
- Balance image resolution against legibility, cost and latency.
- Store images separately from embeddings.
- Use a vector database compatible with multi-vector retrieval.
- Limit the number of images sent to the vision LLM.
- Maintain separate text and visual embedding indexes.
- Cache visual embeddings and repeated retrieval results.
- Reindex affected pages when documents change.
- Apply tenant isolation to both text and image retrieval.
- Preserve document and page-level citations.
- Evaluate visual retrieval and numerical answer accuracy.
- Use local visual embeddings and vision LLMs for sensitive data.
- Fall back to text RAG whenever visual analysis is unnecessary.

### Local multimodal RAG

ColPali / ColQwen2 runs separately through PyTorch for visual retrieval. Ollama runs the vision-capable generation model (e.g. Qwen3-VL), receiving only retrieved page images. A text model such as Qwen3 and Nomic Embed Text can support the ordinary text route.

- Local embedding and generation eliminate per-call external AI API fees, not total computation costs.
- Hardware, electricity, RAM/GPU, storage, concurrency, maintenance and availability remain trade-offs.
- Standard single-vector PGVector search is not a substitute for ColPali's native multi-vector MaxSim scoring.
- Fully private deployment also requires appropriate database, image storage and monitoring arrangements.

### Implementation checklist

- [ ] GPU or compatible inference infrastructure.
- [ ] PDF-to-image conversion.
- [ ] Visual embedding model.
- [ ] Multi-vector-compatible storage and retrieval.
- [ ] Original page image storage.
- [ ] Vision-capable LLM.
- [ ] Text RAG fallback.
- [ ] Text/visual query routing.
- [ ] Page-level metadata and clickable citations.
- [ ] Cost, latency and retrieval quality monitoring.

### Golden Rule

Do not reduce every document to text.

Text RAG is efficient for textual information.
Visual RAG preserves information that text extraction can lose.
Hybrid multimodal RAG combines both strategically.

Start with text-based hybrid search and activate visual retrieval
when tables, charts, diagrams or document layout matter.

## 12. Five RAG failure modes

### What goes wrong and how to prevent it

| Failure | Prevention |
|---|---|
| Bad chunking | Content-aware boundaries, test chunk sizes and overlap |
| Embedding mismatch | Compatible models, dimensions and versioned indexes |
| Retrieval noise | Hybrid search, filters, reranking, deduplication and compression |
| Context overflow | Token budgets, bounded top-k, context trimming and reserved output tokens |
| Hallucination | Evidence-based prompts, source citations, corrective retrieval and abstention |

### Golden Rule

Diagnose whether the failure occurs during ingestion, retrieval, context assembly or generation before changing the model.

## 13. Index tuning — HNSW (ChromaDB / pgvector)

HNSW trades search recall against memory, index-building time and query latency.

### How it works — parameters

- `M`: graph connections. Low (8–16) means smaller index and faster builds; high (32–62 in the course notes; 32–64 is a common range to test) means more memory and potentially better recall. Respect implementation limits.
- `ef_construction`: index-building search effort; higher values can improve index quality at the expense of build time.
- `ef_search`: query search effort. Low: 32–64; high: 200+. Test 64–128 for balance.
- Higher M → more connections → more RAM. Higher ef_search → more search work → usually slower, higher recall.

### When to use — starting profiles

| Profile | M | ef_search | Priority |
|---|---:|---:|---|
| Prototype | 16 | 40 | Speed |
| Production | 16 | 100 | Balanced |
| High accuracy | 32 | 200 | Recall |

These are benchmark starting points, not guarantees. Balance accuracy, speed and memory; measure recall@k, p95 latency and index size.

### Golden Rule

Tune M and ef independently using realistic recall and latency benchmarks.

## 14. Vector databases, hosting and scaling

### Tools and implementation options

- **ChromaDB:** simple, local/open-source option; useful for learning and prototypes.
- **pgvector:** PostgreSQL extension; control, SQL, metadata and relational data together; managed or self-hosted.
- **Pinecone:** fully managed cloud vector database; minimizes database infrastructure management and maintenance.

### When to use — course decision framework

| Scale | Suggested option | Reason |
|---|---|---|
| <100K vectors | Chroma / local | Free software, simple |
| 100K–1M | Pinecone serverless | Low operational effort |
| 1M–10M | Managed pgvector | Potentially cost-effective |
| 10M+ | Self-hosted pgvector | Potential infrastructure savings |

Alternative course rule: under 1M, a single pgvector instance is a reasonable option. Over 1M, choose managed/Pinecone if there is no DevOps team; with a DevOps team, consider self-hosted pgvector if cost is the priority, or Pinecone for convenience otherwise. Managed pgvector is also an option at any suitable scale.

### Scaling and operational trade-offs

- Managed: provider handles much of scaling and operations; less control, potentially higher usage costs.
- Self-hosted: greater control, significant operational responsibility (backups, upgrades, availability, monitoring, recovery).
- Vertical scaling: add RAM/CPU; course heuristic is under 5–10M vectors.
- Horizontal scaling: partition/shard if needed; course heuristic is over 10M vectors.
- Most applications never need sharding. Vector count alone does not determine capacity: dimensions, indexes, query load, filtering and hardware matter.
- Self-host when measured monthly savings outweigh operational costs. Zero ops capacity → managed.

### Cost trade-offs — illustrative monthly costs from the course slides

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

### Golden Rule

Prefer managed infrastructure when operational capacity is limited. Self-host only when control or measured total-cost savings justify the responsibility.

## 15. Cost and performance optimization

### Techniques and trade-offs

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

### When to use

Apply token budgets and usage tracking from the beginning. Introduce batching, dimension reduction and quantization when workload or memory measurements justify them. Cache repeated work only when authorization and freshness can be guaranteed.

### Golden Rule

Optimize total cost per correct answer, not token cost alone.

## 16. Security — Supabase and API

### When to use

Every production application, especially multi-tenant or confidential client data.

### Tools and production safeguards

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

### Golden Rule

Authorize evidence before retrieval and before returning it; never rely solely on the model or on RLS being enabled.

## 17. Reliability

### How it works and production considerations

- Primary model → bounded retries for transient errors with exponential backoff and jitter → fallback model → graceful error response.
- Circuit breaker and timeouts; do not retry permanent failures indefinitely.
- Keep fallback models within the same privacy policy.
- Health/readiness endpoint; check actual critical dependencies where appropriate.
- No stack traces or sensitive exception details returned to clients.
- Bound concurrency and avoid blocking async API endpoints with synchronous inference.

### Trade-offs

Retries and fallbacks improve availability but consume time and compute. Bound both; fail gracefully when evidence or dependencies are unavailable.

### Golden Rule

Retry transient failures, not permanent errors.

## 18. Observability — three pillars

### How it works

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

### When to use and trade-offs

Native hosting logs are the simplest starting point. Centralized Grafana Cloud / Loki is useful across applications; self-hosting adds control but requires maintenance. Datadog is an alternative if its capabilities justify the cost. Prometheus stores metrics, not general logs.

### Golden Rule

Measure what happened, how often and why, without exporting sensitive data unnecessarily.

## 19. Production API request flow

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

## 20. Production readiness checklist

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

## 21. Quick reference — tool stack and technique selection

### Tool stack

| Layer | Tools |
|---|---|
| Loading | PyMuPDFLoader, UnstructuredPDFLoader, WebBaseLoader |
| Page rendering | PyMuPDF, pdf2image, Pillow |
| Chunking | Recursive, semantic, content-aware splitters; Jina for late chunking |
| Embeddings | OpenAI text-embedding-3-small, Gemini, Ollama / Nomic Embed Text |
| Vector storage | ChromaDB, pgvector, Pinecone |
| Hosting | Supabase, Neon, AWS RDS |
| Retrieval | BM25, EnsembleRetriever / RRF, ParentDocumentRetriever, ContextualCompressionRetriever, MultiQueryRetriever, reranking |
| Orchestration | LangChain, LangGraph / StateGraph |
| Graph retrieval | NetworkX, Microsoft GraphRAG, Neo4j, LlamaIndex |
| Visual retrieval | ColPali / colpali-engine, ColQwen2, PyTorch, multi-vector MaxSim index |
| Generation | OpenAI, Claude, Ollama / Qwen3 and Qwen3-VL |
| API / security | Pydantic, SlowAPI, Supabase RLS, restricted roles |
| Caching | LRU, TTL, Redis, semantic cache |
| Monitoring | Python logging / JSONFormatter, hosting logs, Grafana Alloy, Loki, Prometheus, Grafana, LangSmith, Datadog |
| Deployment | Docker, Docker Compose, .env.example |

### Which technique solves which problem?

| Problem | Technique | Main trade-off |
|---|---|---|
| Exact codes and paraphrases | Hybrid BM25 + vector | Two indexes |
| Lost context in chunks | Contextual Retrieval | Extra ingestion LLM calls |
| Cross-chunk semantic context | Late Chunking | Specialized embeddings |
| Need larger evidence sections | ParentDocumentRetriever | More context tokens |
| Noisy context | Compression / reranking | Query latency, evidence loss risk |
| Ambiguous query | MultiQueryRetriever / Agentic RAG | Extra calls and retries |
| Whole-document analysis | Long Context | Prompt size and cost |
| Multi-hop relationships | GraphRAG | Graph indexing and maintenance |
| Diagrams and tables | Multimodal RAG | GPU, image storage and vision inference |
| Repeated queries | Caching | Freshness and permission isolation |

### Golden Rule

Retrieve relevant, authorized evidence, fit it within a controlled budget, generate grounded answers, measure the results and improve only where necessary.

---

*Source note: revised from the supplied production guide, course screenshots and personal notes. Course figures are retained as heuristics; the slide claim that 90% of projects fail is not treated as an established statistic. Checklists are targets, not certification. Added local-inference summary and tool/technique reference consolidate the preceding discussion; no current prices or software versions were independently verified.*
