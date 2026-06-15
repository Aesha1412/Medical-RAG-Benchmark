# Medical RAG Benchmark

A reproducible head-to-head comparison of **Vector RAG**, **GraphRAG**, and a **Hybrid** of the two — evaluated on 500 FDA drug labels across six question categories designed to stress different retrieval capabilities.

> 📖 **Full write-up on Medium:** [[link to article](https://medium.com/@aesha1412/the-real-tradeoff-between-graphrag-vector-rag-and-hybrid-rag-e18fe140fddc)]
> ⏱️ **Reproducing this end-to-end:** ~2 hours, under $2 in API costs.

---

## TL;DR

Two findings that surprised me:

1. **GraphRAG was cheaper per query than Vector RAG.** 1,356 tokens vs 2,905 — the opposite of what most blog posts suggest.
2. **20% of GraphRAG queries only succeeded because the system retried after watching itself fail.** The self-correction loop wasn't a nice-to-have; it was load-bearing.

| System    | Overall accuracy | Mean latency | Mean tokens | Cost/query |
|-----------|------------------|--------------|-------------|------------|
| Vector    | 28%              | 1.35s        | 2,905       | $0.0009    |
| GraphRAG  | 55%              | 4.64s        | **1,356**   | **$0.0004** |
| Hybrid    | **62%**          | 5.64s        | 3,792       | $0.0011    |

For category-level results, the open questions this study left me with, and what I'd tell anyone building a RAG system this month, see the [Medium article](#).

---

## Architecture

![Architecture diagram](architecture_diagram.png)

The notebook is organized into six sections that mirror the pipeline:

| Section | What it does |
|---|---|
| **0. Setup** | Mount Drive, configure paths, load secrets, test OpenAI + Neo4j connections |
| **1. Pull openFDA Drug Labels** | Fetch ~500 labels, compact them into key sections |
| **2. Build the Knowledge Graph** | LLM-extract entities → load into Neo4j |
| **3. Vector RAG** | Chunk + embed into ChromaDB + retrieve-and-synthesize |
| **4. GraphRAG** | Enriched schema + dynamic examples + retry loop |
| **5. Evaluation** | 30 questions × 3 systems, LLM-as-judge scoring |
| **6. Analysis** | Accuracy / cost / latency / retry tables and charts |

Every section is **resumable** — if `SKIP_IF_EXISTS = True` (the default), re-running skips work that's already on disk.

---

## What's in this repo

```
.
├── Medical_RAG_Benchmark_v2.ipynb   # The main Colab notebook
├── architecture_diagram.png         # High-res diagram (above)
├── architecture_diagram.svg         # Editable source for the diagram
├── results/
│   └── v2/                          # Output: tables, charts, raw results
│       ├── raw_results_v2.json
│       ├── scored_results_v2.json
│       ├── accuracy_table_v2.csv
│       ├── cost_latency_v2.csv
│       ├── retry_stats_v2.csv
│       └── *.png                    # Charts
└── README.md                        # You are here
```

---

## Reproducing the benchmark

### 1. Prerequisites

- **Google Colab** (free tier works; the notebook uses CPU only by default)
- **OpenAI API key** with credits (~$2 covers a full run with the default settings)
- **Neo4j AuraDB Free** account ([sign up here](https://neo4j.com/cloud/aura-free/))

### 2. Setup secrets

Open `Medical_RAG_Benchmark_v2.ipynb` in Colab. Click the **key icon** in the left sidebar and add four secrets:

| Name | Value |
|---|---|
| `OPENAI_API_KEY` | `sk-...` |
| `NEO4J_URI` | `neo4j+s://xxxxx.databases.neo4j.io` |
| `NEO4J_USERNAME` | `neo4j` |
| `NEO4J_PASSWORD` | Your AuraDB password |

The notebook creates a working directory at `/content/drive/MyDrive/medical_rag_benchmark/` on first run.

### 3. Run

The notebook is designed for **top-to-bottom execution**. Each section can also be re-run independently because of the resume logic.

Default configuration (section 0):

```python
TARGET_DRUG_COUNT = 500          # how many labels to pull from openFDA
EXTRACTION_MODEL = "gpt-4o-mini" # extracts entities for the graph
ANSWER_MODEL     = "gpt-4o-mini" # generates Cypher + answers
JUDGE_MODEL      = "gpt-4o"      # LLM-as-judge scoring
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"
CHUNK_SIZE       = 400           # words
CHUNK_OVERLAP    = 50
TOP_K            = 5             # chunks retrieved per vector query

# GraphRAG-specific
MAX_RETRIES          = 2         # max Cypher regeneration attempts
NUM_DYNAMIC_EXAMPLES = 3         # few-shot examples retrieved per query

SKIP_IF_EXISTS = True            # resume from cached results
```

Set `SKIP_IF_EXISTS = False` to force a clean run.

A full run takes roughly two hours end-to-end, dominated by:
- Entity extraction (~30 min for 500 labels)
- Embedding the corpus (~5 min)
- Evaluation (~6 min — 30 questions × 3 systems)
- Judge scoring (~1 min)

---

## Evaluation design

Thirty questions across six categories, each chosen to probe a specific retrieval capability:

| Category | Tests | My prediction (going in) |
|---|---|---|
| Single-hop | Direct fact lookup | Roughly tied |
| Multi-hop | Joining facts across documents | Graph wins |
| Aggregation | Counting, exhaustive listing | Graph wins decisively |
| Negation | "Things that do NOT have property X" | Hybrid wins; both base systems struggle |
| Path | Explaining how two entities relate | Graph wins on facts, vector on nuance |
| Long-tail | Entities at the edge of corpus coverage | Genuinely unsure |

Writing the hypotheses down before running the benchmark changed how I read the results. Four predictions survived. One failed informatively (single-hop — graph won on completeness, not just precision). One taught me more about evaluation design than about retrieval (negation broke everything).

Each answer is scored by **GPT-4o** on a 0/1/2 rubric (wrong / partial / correct) against hand-written gold answers. Every generation call in the pipeline runs at temperature 0, so the benchmark is deterministic and reproducible.

---

## The three things that made GraphRAG work

A naive text-to-Cypher pipeline fails in predictable ways. The version in this notebook includes three techniques, each addressing a specific failure mode:

### 1. Schema enrichment from the live graph (Section 4.1)

The Cypher generation prompt doesn't describe the schema in prose. It queries the live KG at runtime and embeds **real example values**:

```
Drug(name, dosage_form, brand_names)
    name examples:        "naproxen", "trametinib", "glimepiride", ...
    dosage_form examples: "oral", "topical", "ophthalmic", ...
```

This eliminated a whole class of false refusals where the model wasn't sure whether `dosage_form` held values like `"oral"` or full sentences like `"administered orally twice daily"`.

### 2. Dynamic few-shot example retrieval (Sections 4.2 – 4.4)

Instead of fixed examples in the prompt, a library of **32 curated (question → Cypher) pairs** is searched semantically per query. The top-3 most similar examples are injected.

The effect: aggregation questions see aggregation examples. Negation questions see `NOT EXISTS` patterns. The prompt adapts to whatever's being asked. In testing, *which* examples the model saw mattered more than *how many*.

A small detail I enjoy: this reuses the same embedding model as Vector RAG. The retrieval infrastructure retrieves examples for the graph system.

### 3. Self-correcting retry loop (Sections 4.5 – 4.6)

If a generated Cypher query returns empty results, an error, or an `OUT_OF_SCOPE` refusal, the system feeds the failed query *and its result* back to the model along with a checklist of common failure modes, and asks for a meaningfully different attempt. Up to two retries.

**20% of all GraphRAG queries needed at least one retry to succeed.** The retry rate by category is itself a diagnostic — concentrated on long-tail entities (60%) and multi-hop joins (40%), zero on the easy categories.

---

## Key results

### Accuracy by category

| Category    | Vector | GraphRAG | Hybrid  |
|-------------|--------|----------|---------|
| Single-hop  | 50%    | 80%      | **90%** |
| Multi-hop   | 40%    | 80%      | **90%** |
| Aggregation | 0%     | **40%**  | 30%     |
| Negation    | 0%     | 10%      | **30%** |
| Path        | 40%    | **80%**  | **80%** |
| Long-tail   | 40%    | 40%      | **50%** |
| **Overall** | **28%**| **55%**  | **62%** |

### Where the retry loop fires

| Category    | Queries needing ≥1 retry |
|-------------|--------------------------|
| Long-tail   | 60%                      |
| Multi-hop   | 40%                      |
| Path        | 20%                      |
| Single-hop  | 0%                       |
| Aggregation | 0%                       |
| Negation    | 0%                       |

Retries cluster where first-attempt query generation is hardest: rare entities and multi-constraint joins. The retry rate is a **free diagnostic signal** for where a deployed system is most fragile.

---

## Knowledge graph schema

```
Nodes:
  - Drug(name, dosage_form, brand_names)
  - Condition(name)
  - AdverseEvent(name)
  - Ingredient(name)
  - Warning(type, text)

Relationships:
  - (Drug)-[:TREATS]->(Condition)
  - (Drug)-[:CONTRAINDICATED_IN]->(Condition)
  - (Drug)-[:HAS_ADVERSE_EVENT]->(AdverseEvent)
  - (Drug)-[:CONTAINS]->(Ingredient)
  - (Drug)-[:INTERACTS_WITH]->(Drug)
  - (Drug)-[:HAS_WARNING]->(Warning)
```

All node names stored lowercase. Final graph: ~500 drugs, ~730 conditions, ~820 adverse events, ~600 warnings.

---

## Limitations

Stated upfront so you can calibrate accordingly:

- **Small N.** Five questions per category — single judgments swing a category score by 20 points. The cross-category *patterns* are robust; individual percentages should be read as rough estimates.
- **Judge bias.** LLM judges favor longer, more polished answers — likely inflates Hybrid's score. Manual spot-check showed reasonable agreement, but blinded human annotation would be more rigorous.
- **Gold-answer quality varies.** Some aggregation golds were under-specified ("count depends on corpus"), which injects noise into exactly the category where GraphRAG should shine.
- **Extraction ceiling unmeasured.** GraphRAG's recall is bounded by extraction quality, which I didn't benchmark separately.
- **One corpus, OTC-skewed.** openFDA's default ordering surfaces more over-the-counter products than specialty drugs. Whether these patterns hold on clinical notes, scientific literature, or legal text is an open empirical question.

I'm not a clinician — this is a benchmark of retrieval architectures that uses drug labels as a convenient public corpus. Nothing here is medical guidance.

---

## Stack

| Component | Choice |
|---|---|
| Compute | Google Colab (CPU) |
| Vector store | ChromaDB |
| Knowledge graph | Neo4j AuraDB Free |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers) |
| Extraction model | `gpt-4o-mini` (JSON mode, temp 0) |
| Answer model | `gpt-4o-mini` (temp 0) |
| Judge model | `gpt-4o` (temp 0) |
| Data source | [openFDA Drug Label API](https://open.fda.gov/apis/drug/label/) |

---

## Open questions I'd like to compare notes on

If any of these resonate with someone working in this space, I'd genuinely like to talk:

- **Negation as a retrieval problem.** Vector retrieval can't express absence; graph retrieval can, but conflates "no edge" with "extractor missed it." Closed-world vs open-world assumption hiding inside an everyday engineering task.
- **The extraction-quality ceiling.** Every GraphRAG benchmark entangles extraction with retrieval. A clean decomposition would tell teams whether to invest in better extraction or better query generation.
- **Principled fusion.** My hybrid used naive concatenation and won anyway, but sometimes anchored on the skeletal graph answer when richer prose was right there. Re-ranking across heterogeneous evidence types feels underexplored.
- **Retry dynamics.** The cap of two retries was set by intuition, not analysis. Could a system mine its own retry history to grow its example library automatically?

---

## License

MIT. Use this however you like — I'd love to hear about it if you do.

## Contact

Built by **Aesha Darji** — AI/ML engineer, currently preparing for doctoral study in retrieval-augmented NLP systems.

- 📝 [Medium article](https://medium.com/@aesha1412/the-real-tradeoff-between-graphrag-vector-rag-and-hybrid-rag-e18fe140fddc)
- 💼 [LinkedIn](https://www.linkedin.com/in/aesha-darji/)
- 🐙 [GitHub](https://github.com/Aesha1412)

If you run this benchmark on a different corpus and your numbers disagree with mine — that's not a problem, that's the point. Open an issue or send me the results; I'd genuinely like to see them.
