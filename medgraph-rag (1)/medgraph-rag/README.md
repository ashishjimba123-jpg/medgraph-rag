# MedGraph-RAG: runnable demo

Working implementation of the *MedGraph-RAG: Eliminating Hallucinations in Clinical LLMs* pitch.
Python/FastAPI backend, single-file web frontend, **no database, API key, or GPU required**. All patient data is synthetic.

## Run it

```bash
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Open **http://localhost:8000** (the backend serves the frontend too). Run the tests with `pytest tests -q`.
The graph view loads Cytoscape from a CDN, so it needs internet access; everything else works offline.

## The dataset (100 patients)

All eight tables in `backend/data/` now have 100+ rows: **100 patients** (P001-P100), **100 drugs**, **100 contraindications**,
**100 interactions**, plus 405 conditions, 270 medication records, 113 allergies and 257 lab values. P001-P004 are the original
hand-written patients; P005-P100 come from `backend/scripts/generate_data.py` (seeded, so the output is reproducible; run
`python scripts/generate_data.py` to regenerate). Generated patients are never given a drug they are allergic to, that is
contraindicated for an active condition, or that has a *major* interaction with another of their drugs, so safety checks on them are meaningful.
In the UI, use the **Patients** tab (searchable directory of all 100) or the filter box next to the patient dropdown.
The Ask tab suggests questions tailored to the selected patient, and the Verify tab builds a sample LLM summary with seeded errors for any of them.

## How it maps to the slides

| Slide idea | Where it lives |
|---|---|
| Patient-specific knowledge graph from EHR tables (slide 6) | `app/graph.py` ingests `data/*.csv` (patients, conditions, medications, allergies, labs) plus a drug ontology (classes, contraindications, interactions) |
| Self-correcting Cypher engine (slide 6) | `app/cypher.py` is a read-only Cypher parser, schema validator and executor. `run_cypher()` in `app/pipeline.py` validates each query, repairs unknown labels/relationships/properties and wrong directions, then retries (up to 5 attempts) or refuses |
| Path-level evidence lineage (slide 6) | Every result row returns the exact nodes/edges that matched. Each answer sentence has a `[n]` citation; click it to highlight the path in the graph |
| Temporal edge tracking (slide 7) | `TAKES{start,end}`: discontinued drugs are excluded from "current" and interaction checks; resolved conditions are excluded from contraindication checks; "on date X" queries work |
| Negation handling (slide 5) | `RULED_OUT` edges: "Does she have asthma?" gives *"No: ruled out on 2025-03-02"* instead of retrieving a similar-looking sentence |
| Deterministic constraint decoding (slide 7) | Answers are composed only from returned graph rows. With no supported plan or valid query, the system **abstains** |
| Hallucination verification (slide 2) | **Verify** tab: paste LLM text, each claim (meds, dose, allergies, conditions, negations) is checked with Cypher as supported / contradicted / unsupported |
| Baselines (slides 4-5) | `baseline()` is a naive TF-IDF chunk retriever with no negation/temporal logic. Shown next to every answer |
| Metrics (slide 9) | **Benchmark** tab runs an 18-question gold set against the graph and two baselines |

## API

`GET /api/patients` · `GET /api/suggest/{pid}` · `GET /api/schema` · `GET /api/graph/{pid}` · `POST /api/ask {patient_id, question, inject_fault}` ·
`POST /api/verify {patient_id, text}` · `GET /api/sample/{pid}` · `GET /api/benchmark` · `POST /api/cypher {query}`
(raw read-only Cypher sandbox through the same repair loop). Interactive docs at `/docs`.

Example questions: "Can she take amoxicillin?", "Is ibuprofen safe?", "What was she taking on 2024-06-01?",
"Is she still taking Metformin?", "What is her latest HbA1c?". Tick **Inject a faulty draft query** to watch the repair loop fix a corrupted query.

## Honest limitations

* **The question planner is rule-based** (`plan()` in `pipeline.py`: keyword intents plus entity matching), not an LLM. It covers medications, history, allergies, conditions, labs and drug-safety checks. Anything else is refused.
* The 100 patients are synthetic and randomly generated, so clinical coherence is only approximate (for example, some patients have no current medications).
* **The slide's targets (95%+ precision, <2% fabrication, 3B SLM) are not reproduced here.** The benchmark is 18 questions on 4 synthetic patients, written alongside the planner, so 18/18 is a smoke test, not evidence. The baseline comparison is illustrative.
* The Cypher engine supports a useful subset (no variable-length paths, no `WITH`, no writes). It is meant for this schema, not as a Neo4j replacement.
* The safety checks come from a small hand-written ontology, **not a clinical reference**. Do not use any output for real care.

## Extending toward the full proposal

* **LLM planner:** replace `plan()` with an LLM that writes Cypher given `GET /api/schema`. `run_cypher()` already validates and repairs untrusted queries, so the rest of the pipeline is unchanged.
* **Real graph DB:** swap the executor for Neo4j (the query strings are standard Cypher) and keep `validate`/`repair`.
* **Real data:** map MIMIC-IV/Synthea tables in `graph.py` and extend the ontology (RxNorm, SNOMED).
* **Fine-tuned SLM:** train a 3B model on (question, schema, Cypher) pairs, using this repo's verified queries as training data.
