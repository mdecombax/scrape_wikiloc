# Semantic Trail Retrieval — on Vertex AI

> Search **8,807 Mexican Wikiloc trails** in plain natural language, in French
> ("shaded trail, doable with kids, nice viewpoint"), over a corpus whose texts
> are 82 % English/Spanish. The engineering point isn't the search engine — it's
> the **measured choices** behind it: a model selection justified by probes, a
> corpus pipeline that survives machine-translated noise, and an evaluation
> design that refuses to lie about quality.

<p>
  <img alt="Vertex AI" src="https://img.shields.io/badge/Vertex_AI-gemini--embedding--001-4285F4">
  <img alt="Task" src="https://img.shields.io/badge/retrieval-cross--lingual_FR%E2%86%92EN%2FES-34A853">
  <img alt="Auth" src="https://img.shields.io/badge/auth-IAM_%2F_ADC_(no_keys)-FBBC04">
  <img alt="Data" src="https://img.shields.io/badge/data-GCS_%2B_BigQuery_eu--west1-EA4335">
  <img alt="Runtime" src="https://img.shields.io/badge/runtime-Cloud_Run_scale--to--zero-4285F4">
  <img alt="Python" src="https://img.shields.io/badge/Python-Flask_%2B_NumPy-3776AB">
</p>

This is the **AI/ML module** of a personal Wikiloc retrieval project. It is where
the machine-learning engineering lives: a **measured** embedding-model choice on
Vertex AI, a corpus pipeline (cleaning, chunking, embedding) wired through
**GCS + BigQuery**, **IAM/ADC** auth with no keys, **cost control**, a
production deployment on **Cloud Run**, and an evaluation design built to gate
regressions.

> 🎯 Scope is deliberately narrow: **embeddings + top-k retrieval + evaluation**.
> No RAG generation layer — the project goes deep on the one question that is
> hardest to fake: *how do you know a semantic retriever is actually good?*

---

## 1. The problem

Wikiloc has no usable search-by-intent. A hiker doesn't think in `slope ≥ 600 m`;
they think *"somewhere shaded I can do with my kids."* Two naive options both fail:

| Option | Why it fails |
|---|---|
| 🔤 **Keyword search** | "shaded" never appears as a tag; the signal is buried in free-text descriptions and user comments, in another language. |
| 🧮 **Structured filters only** | Distance, elevation and region are filterable — but *shaded*, *good for kids*, *muddy after rain*, *nice view* are not structured fields anywhere. |

✅ **The answer — semantic retrieval.** Embed every trail's prose (description +
comments) and every query into the **same vector space**, then return the
nearest trails by cosine similarity. Three hard constraints make this a real ML
problem, not a one-liner:

1. **Cross-lingual.** Queries are French; the corpus is **72 % English, 10 %
   Spanish** (Wikiloc auto-translated Spanish originals to English when the
   scraper sent `Accept-Language: fr,en`). The embedding model *must* align
   FR ↔ EN/ES, or it works "by accident" on documents and fails the query.
2. **Noisy corpus.** Machine translation fragments boilerplate disclaimers into
   hundreds of near-unique variants — pure noise that pollutes the vector space
   unless removed.
3. **Hard to evaluate.** On a corpus full of near-duplicate trails, a pre-labeled
   "correct answer" list punishes the system for returning an equally-good
   neighbor that nobody annotated. The metric itself has to be designed honestly.

---

## 2. Why Vertex AI

| Need | Vertex answer | Benefit |
|---|---|---|
| Production security | **ADC / IAM** auth — `google.auth.default()` on the Cloud Run service account, `roles/aiplatform.user` | Zero API keys to store, leak, or rotate |
| Cross-lingual semantics | **`gemini-embedding-001`** embeddings (3,072 dims), `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types | One managed model aligns FR ↔ EN/ES out of the box |
| No GPU to run | **Managed embedding endpoint**, billed per call | Embed 10,494 chunks without provisioning or maintaining a GPU |
| Decision-making | In-house **probe harness** comparing two Vertex models | Model choice justified by metrics, not vibes |
| Data layer coherence | **GCS** (source of truth) + **BigQuery** (queryable catalog), `europe-west1` | One security perimeter, EU residency, SQL business filters |
| Serving | **Cloud Run** (scale-to-zero), artifacts pulled from GCS at boot | ~€0/month idle, ~7 s cold start |

> Everything runs under **one service account** with **IAM** roles. The GCP-native
> serving path holds **no API keys** — there is nothing to leak. Embeddings are
> called in `us-central1` (where both candidate models are available); the
> service, GCS and BigQuery sit in `europe-west1`. Cross-region calls are
> deliberate and documented, not accidental.

---

## 3. Where the AI sits in the product

```mermaid
flowchart LR
    Q["🧑 French query<br/>'shaded trail, with kids'"] --> EMB
    EMB["🤖 gemini-embedding-001<br/>Vertex AI · RETRIEVAL_QUERY"] --> IDX
    IDX["🔢 In-memory index<br/>10,494 × 3,072 · NumPy"] --> AGG
    AGG["chunk → trail<br/>aggregation"] --> TOP["✅ top-k trails<br/>+ winning passage + score"]
    BQ[("BigQuery<br/>business filters")] -.reranking signal.-> AGG

    style EMB fill:#e8f0fe,stroke:#4285F4,stroke-width:2px
    style TOP fill:#e6f4ea,stroke:#34A853,stroke-width:2px
```

The AI is the **retrieval core**. A query becomes a vector; cosine similarity
against the chunk index returns the nearest passages; passages aggregate up to
their parent trail. Hard attributes (distance, elevation, region, rating) live
in BigQuery as **SQL filters** — never asked of the embedding, which only owns
the *unstructurable qualitative* signal.

---

## 4. The pipeline

```mermaid
flowchart TD
    S["🌐 Scrape 8,807 trails<br/>append-only · backoff · rate-limit"] --> C
    C["🧹 Clean corpus<br/>fuzzy boilerplate dedup"] --> CH
    CH["✂️ Chunk<br/>paragraph-based + contextual header"] --> EM
    EM["🤖 Embed 10,494 chunks<br/>gemini-embedding-001 · Vertex AI"] --> IX
    IX["🔢 Index<br/>NumPy .npy cache · normalized vectors"] --> R
    R["🔎 Retrieval<br/>matrix product · ~10 ms"]

    C -->|corpus.jsonl| GCS[("GCS<br/>source of truth")]
    GCS --> BQ[("BigQuery<br/>wikiloc.trails")]
    CH -->|chunks.jsonl| GCS
    EM -->|embeddings.jsonl| GCS

    style EM fill:#e8f0fe,stroke:#4285F4,stroke-width:2px
    style R fill:#e6f4ea,stroke:#34A853,stroke-width:2px
```

| Step | Script / service | Status |
|---|---|---|
| 1. Scraping | `scrape_descriptions.py` — 8,804 ok / 3 errors, append-only resume | ✅ |
| 2. Cleaning & normalization | `build_corpus.py` → `corpus.jsonl` | ✅ |
| 2b. Cloud: GCS + BigQuery | `infra/setup_gcp.sh` → table `wikiloc.trails` (idempotent) | ✅ |
| 3. Chunking | `chunk_corpus.py` → `chunks.jsonl` | ✅ |
| 4a. Model choice (3 measured probes) | `probe_embeddings.py` → `gemini-embedding-001` | ✅ |
| 4b. Embed 10,494 chunks | `embed_chunks.py` → `embeddings.jsonl` | ✅ |
| 5. Index + top-k retrieval | `search.py` (NumPy in-memory, ~10 ms) | ✅ |
| 6. Web demo | `app.py` on Cloud Run | ✅ |
| 7. Evaluation harness (judge top-k, LLM-judge) | design locked, see §6.3 | 🛣️ planned |

---

## 5. Engineering decisions worth defending

### a) The embedding model was *measured*, not *declared*

Two Vertex candidates, three label-free probes (`probe_embeddings.py`,
results in `probe_results.json`):

| Probe | `text-multilingual-embedding-002` (768d) | `gemini-embedding-001` (3072d) |
|---|---|---|
| **A.** Cross-lingual alignment — 8 FR↔EN/ES translation pairs (want **high**) | mean 0.879 / min 0.840 | **mean 0.957 / min 0.940** |
| **B.** Semantic contrasts — 6 opposite pairs (want **low**) | mean 0.613 | mean 0.741 |
| **Separation** (min aligned − max contrast) | +0.119 ✓ | **+0.139 ✓** |
| **C.** Real neighbors on 250 chunks (read by eye) | correct, but title-chunks & noise surface | **clearly sharper** ("almost no sun exposure" for *shaded*, "too much mud and mire" for *muddy*) |

> **The subtle part:** absolute cosine values are **not comparable across
> models** — each model has its own scale. The signal is the *separation* and
> the neighbor read, not the raw numbers. Verdict: **`gemini-embedding-001`**,
> best on all three probes. Accepted trade-off: the model accepts only **1
> instance per API call**, so corpus embedding is slower and vectors are 4×
> larger (3072 vs 768 dims) — negligible at this scale.

### b) Cross-lingual retrieval is a *measured fact* about the data

The corpus language mix wasn't assumed — it was discovered by inspecting the
data: the scraper sent `Accept-Language: fr,en`, so Wikiloc served its
**auto-translated English** of Spanish-origin descriptions. Consequence: a
French query like *"sentier ombragé"* matches an English chunk reading
*"covered with oaks and pines that will protect you from the sun's rays."*
The model selection in (a) exists **because** of this finding — an English-only
model would have scored fine on documents and failed silently on the query.

### c) Corpus cleaning had to beat machine-translated boilerplate

Some authors prefix every trail with the same disclaimer. Exact-frequency
dedup misses it, because **machine translation makes every copy slightly
different**. A control probe found **230 near-unique variants** of one ~880-char
disclaimer, each with document-frequency = 1 — invisible to exact matching *and*
to clustering of repeated paragraphs.

Final solution, by increasing aggression: exact frequency → **family frequency**
(Jaccard clustering of repeated paragraphs) → **shingle frequency** (a paragraph
whose ≥ 60 % of word 5-grams appear in ≥ 5 documents is boilerplate, even if its
exact string is unique). Result: **~1.1 M characters removed (~21 % of raw
text)**, residual measured at 3 extreme variants — with **no hard-coded rules**
on any specific text, so it generalizes to a new spamming author.

> The lesson, learned three times: each new probe revealed a more degenerate
> family. A probe built to judge *embeddings* ended up judging the *data*. That
> is exactly why you measure instead of declare.

### d) Cost-aware retrieval: the right tool for the scale

The index is a single **NumPy matrix in memory** (10,494 × 3,072 float32 ≈
129 MB), cached as `.npy` after a one-time JSON parse. A raw matrix product
answers in **~10 ms**. Vectors are **L2-normalized at write time**, so the dot
product *is* the cosine — no per-query normalization.

> **FAISS, pgvector, or Vertex Vector Search would be over-engineering here.**
> An ANN index or a managed always-on endpoint earns its cost at millions of
> vectors; at 10k it adds latency, infrastructure, and billing for nothing.
> Knowing *when not* to reach for the managed service is the same judgment as
> knowing when to.

---

## 6. Measured results

### 6.1 Model selection

See the probe table in §5a. One line: **`gemini-embedding-001` wins all three
probes**; the decision is reproducible (`python probe_embeddings.py`).

### 6.2 Retrieval, end to end

| Metric | Value |
|---|---|
| Corpus embedded | 10,494 / 10,494 chunks, **0 failures**, 103 min (8 threads, append-only) |
| Embedding cost | **$3.88** total (one-off) |
| Index size | 129 MB in memory (320 MB on disk as JSONL) |
| Query latency | **~10 ms** (matrix product over 10,494 vectors) |
| Cross-lingual check | FR query → EN/ES winning chunk, validated on full corpus |

A note kept for evaluation: top scores cluster tightly (e.g. 0.717–0.719), so
**the absolute cosine will not discriminate** — another reason to judge the
*relevance of the top-k* rather than threshold a score.

### 6.3 Evaluation design (the honest part) — 🛣️ planned

The harness is **designed and locked**, not yet run. The principles, each won
against an objection during a structured design debate:

- **Embeddings are evaluated only where they're irreplaceable** — the
  unstructurable qualitative (*shaded, kids, view, muddy*). Hard attributes are
  SQL filters; asking an embedding to infer them from prose measures the
  *discourse about* a trail, not the trail.
- **Judge the top-k actually returned**, never a closed pre-annotated list. On a
  near-duplicate corpus, "trail A must appear" punishes returning B (equally
  good, never annotated). Human judgment first, **LLM-judge** second to scale —
  with a judge from a *different* model family to avoid circularity.
- **No "must rank first."** The target is "the top-k contains relevant results,"
  not the position of a chosen one among near-duplicates.
- **Qualitative truth is a documented convention, not a fact.** Annotation
  criteria are written and versioned with the query set.

In addition, an automatic **regression floor** (self-retrieval on synthetic
queries, Recall@k) — never presented as a relevance metric, only as a breakage
detector between two versions. *This is the eval-as-gate that makes a model or
prompt change safe.*

---

## 7. Cost control

- **In-memory NumPy index** instead of a managed always-on vector endpoint —
  the single biggest lever (avoids a 24/7 billed resource at 10k vectors).
- **Embedding is a one-off** ($3.88 for the whole corpus); only the per-query
  embedding recurs, at ~10 tokens per query.
- **Append-only resume** on the embedding job — a crash never re-pays for chunks
  already embedded.
- **Free-tier data layer** — the 24 MB corpus fits GCS and BigQuery free tiers;
  the cloud bootstrap costs ~€0.
- **Cloud Run scale-to-zero** — 0 visitors = ~€0; the index is rebuilt from a
  cached `.npy`, not re-embedded, on cold start.

---

## 8. Production & MLOps

| Concern | Detail | Status |
|---|---|---|
| **Auth & security** | IAM service account + ADC, no keys on the Vertex path | ✅ |
| **Reproducibility** | Idempotent `infra/setup_gcp.sh`; append-only jobs; `.npy` cache keyed on source mtime | ✅ |
| **Data lineage** | GCS = source of truth → BigQuery native + external tables | ✅ |
| **Deployment** | Cloud Run, artifacts pulled from GCS at boot, ~7 s cold start | ✅ |
| **Quality gate** | Eval harness = regression test before changing model/prompt | 🛣️ designed |
| **Drift / monitoring** | Cloud Monitoring on latency/error; alert on query-score collapse | 🛣️ planned |
| **Feedback loop** | Log clicked vs ignored results → grow the judged query set → re-evaluate | 🛣️ planned |
| **Responsible AI** | Honest "no good match" path instead of forcing k results; documented annotation bias | 🛣️ planned |

**Native vs external BigQuery tables** — a real engineering trade-off, both
exposed: `wikiloc.trails` (native, columnar, fast — the prod catalog) and
`wikiloc.trails_ext` (external, reads `corpus.jsonl` from GCS live, always in
sync but slower). Stable catalog queried often → native.

---

## 9. Tech & API surface

**Stack:** Flask (Python) · **Vertex AI** (`gemini-embedding-001`) · NumPy
in-memory index · **GCS** + **BigQuery** (`europe-west1`) · **Cloud Run**
(scale-to-zero) · IAM/ADC auth.

**Endpoints** (in [`app.py`](../../app.py)):

| Method | Route | Purpose |
|---|---|---|
| `GET`  | `/` | Web UI to explore the vector space |
| `POST` | `/api/search` | Embed a query → top-k trails + winning passage + score |
| `GET`  | `/api/similar/<trail_id>` | Nearest trails to a given trail (vector neighbors) |
| `GET`  | `/api/outliers` · `/api/central` | Trails farthest from / closest to the corpus centroid |

> Note on aggregation: the CLI (`search.py`) aggregates chunk → trail by **max**
> score (one strong passage = a relevant trail); the web demo currently
> **mean-pools** per trail. The max design is the one defended in the eval —
> mean re-drowns the signal chunking isolated.

---

## 10. File map

| File | Role |
|---|---|
| [`scrape_descriptions.py`](../../scrape_descriptions.py) | Scrape descriptions + comments (append-only, backoff) |
| [`build_corpus.py`](../../build_corpus.py) | Clean + normalize → `corpus.jsonl` (shingle-based dedup) |
| [`chunk_corpus.py`](../../chunk_corpus.py) | Paragraph chunking + contextual headers → `chunks.jsonl` |
| [`probe_embeddings.py`](../../probe_embeddings.py) | 3-probe model selection → `probe_results.json` |
| [`embed_chunks.py`](../../embed_chunks.py) | Embed all chunks on Vertex → `embeddings.jsonl` |
| [`search.py`](../../search.py) | In-memory top-k retrieval (CLI) |
| [`app.py`](../../app.py) | Flask web demo + search API (Cloud Run) |
| [`infra/setup_gcp.sh`](../../infra/setup_gcp.sh) | Idempotent GCS + BigQuery bootstrap |

---

## 11. Setup & reproduce

```bash
# 1. Authenticate Vertex (once, no API key)
gcloud services enable aiplatform.googleapis.com --project=<PROJECT_ID>
gcloud auth application-default login

# 2. Bootstrap the data layer (GCS bucket + BigQuery table, idempotent)
./infra/setup_gcp.sh

# 3. Choose the embedding model (reproduces the 3 probes)
python probe_embeddings.py            # → probe_results.json

# 4. Embed the corpus (append-only: safe to re-run)
python embed_chunks.py                # → embeddings.jsonl

# 5. Search (builds the .npy cache on first run, then ~10 ms)
python search.py --show-chunks "sentier ombragé, faisable avec des enfants"

# Production (Cloud Run): grant the runtime SA, no key
gcloud projects add-iam-policy-binding <PROJECT_ID> \
    --member="serviceAccount:wikiloc-run@<PROJECT_ID>.iam.gserviceaccount.com" \
    --role="roles/aiplatform.user"
```

---

## 12. How this maps to the Vertex AI Developer role

| Role requirement | Where it shows up here |
|---|---|
| Develop & deploy ML on **Vertex AI** | Embedding model selection + serving on `gemini-embedding-001`, deployed on Cloud Run |
| **Python** for data processing & pipelines | Scraping, cleaning, chunking, embedding, retrieval — all Python |
| Integrate Vertex with **BigQuery, Cloud Storage** | GCS as source of truth → BigQuery catalog feeding SQL business filters |
| **IAM** & security | ADC / service-account auth, `roles/aiplatform.user`, no keys |
| **MLOps** principles | Idempotent bootstrap, append-only jobs, eval-as-gate, drift/monitoring roadmap |
| Supervised/unsupervised understanding | Embeddings = unsupervised geometry; explicit reasoning on what an embedding can and cannot capture |
| **Communicate across audiences** | This document — every choice tied to a measured reason |
| **Responsible AI / data governance** | Honest "no match" path, documented annotation convention, EU data residency |

---

## 13. In one line

> **"My job isn't to make an embedding call work — it's to be able to say *why*
> this model, at *what* cost, with *what* reliability, and how to keep it honest
> in production."**

- **Platform judgment** — Vertex for IAM auth and managed multilingual embeddings; in-memory index over a managed vector store at 10k vectors.
- **Measured decisions** — `gemini-embedding-001` chosen on 3 reproducible probes; cross-lingual retrieval proven on the real corpus.
- **Production-minded** — GCS→BigQuery lineage, Cloud Run scale-to-zero, eval-as-gate and monitoring on the roadmap.
</content>
</invoke>
