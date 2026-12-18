# BNBC 2020 — RAG Ingestion Pipeline

A modular, local-first PDF ingestion project using:

- **Docling** — layout-aware PDF parsing and table extraction
- **Docling HybridChunker** — structure-aware, tokenizer-aware chunking
- **BAAI/bge-small-en-v1.5** — local 384-dimensional text embeddings
- **ChromaDB** — persistent vector storage with cosine distance
- **Pydantic** — chunk schema validation

No Docker or external vector database server is required. ChromaDB runs in embedded persistent mode.

## 1. Project structure

```text
bnbc-ingestion/
├── data/
│   └── BNBC_2020.pdf          # add this yourself
├── storage/
│   └── chroma_db/             # created automatically
├── ingestion/
│   ├── __init__.py
│   ├── config.py
│   ├── schemas.py
│   ├── parser.py
│   ├── normalizer.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── vector_store.py
│   └── pipeline.py
├── main.py
├── verify.py
├── requirements.txt
├── .env.example
└── .gitignore
```

## 2. Requirements

Recommended: Python 3.11 or 3.12, 64-bit.

Create and activate a virtual environment (Windows PowerShell):

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use:

```powershell
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
```

Docling downloads its required model artifacts the first time it runs. The embedding model is also downloaded from Hugging Face on first use. Allow time and disk space for these downloads.

## 3. Add the BNBC PDF

Place the PDF at:

```text
data/BNBC_2020.pdf
```

Or copy `.env.example` to `.env` and change `PDF_PATH`.

PowerShell:

```powershell
Copy-Item .env.example .env
```

Do not commit the PDF or `.env` to Git.

## 4. Configuration

The defaults are intentionally conservative for a CPU-based teaching machine:

| Setting | Default |
|---|---|
| Parser | Docling PDF pipeline |
| OCR | Enabled |
| Table structure | Enabled, accurate mode |
| Chunker | HybridChunker |
| Tokenizer | BGE-small tokenizer |
| Maximum chunk size | 450 tokens |
| Table headers | Repeated across table chunks |
| Embedding model | `BAAI/bge-small-en-v1.5` |
| Device | CPU |
| Embedding batch | 16 |
| Vector DB | ChromaDB PersistentClient |
| Distance | Cosine |
| Chroma upsert batch | 100 |

For a text-native PDF, set `DO_OCR=false` in `.env` to reduce processing time. For scanned pages, keep OCR enabled. OCR engine availability and accuracy should be checked on representative pages before processing the entire book.

The 450-token chunk ceiling is an initial setting, not a proven optimum. Evaluate it against real BNBC questions.

## 5. Run ingestion

```powershell
python main.py
```

The pipeline:

1. Converts the PDF into a structured DoclingDocument.
2. Chunks it with HybridChunker.
3. Contextualizes chunks with document headings.
4. Extracts available page and heading provenance.
5. Validates each chunk with Pydantic.
6. Generates normalized BGE embeddings.
7. Upserts records into persistent ChromaDB.

The database is created under `storage/chroma_db/`.
Progress messages report PDF conversion and page count, chunking, embedding
generation (including batch progress), and vector-store upserts.

## 6. Verify retrieval

```powershell
python verify.py
```

This checks that the collection is non-empty and runs a few sample semantic queries. The sample questions are generic; replace or supplement them with questions whose answers you have manually located in BNBC.

A successful insertion does **not** prove retrieval quality. Review whether the expected passage appears in the top 3–5 results and whether its page/section metadata is correct.

## 7. Important implementation notes

- **Page numbers:** The pipeline stores page numbers from Docling provenance when available. It does not guess page numbers from chunk order. PDF page indices may differ from printed page labels.
- **Tables:** HybridChunker repeats table headers when a table is split. Inspect extracted table values and units manually.
- **Figures:** This first version preserves figure-related text/provenance where Docling emits it. It does not create image embeddings or perform visual figure retrieval.
- **Stable IDs:** IDs are deterministic for a given source version, chunk order, and chunk content. A changed PDF receives a new versioned document identity.
- **Re-ingestion:** `upsert` prevents duplicate IDs for the same source identity. Changed source versions are retained separately; this starter does not automatically delete older versions.
- **Query embedding:** BGE's retrieval instruction is prepended to queries. Document chunks are embedded without that query instruction.
- **CPU performance:** Docling layout/table processing is likely to take longer than embedding. Test a small subset before processing the full PDF.
- **No Docker:** ChromaDB uses `PersistentClient`; no separate Chroma server is needed.

## 8. Suggested manual quality checks

Before using the collection in a RAG application, inspect:

- A normal paragraph.
- A multi-level heading and its paragraph.
- A table with multiple columns.
- A table split across chunks.
- A scanned/image-based page.
- A page containing formulas, symbols, units, or numbered clauses.

Do not trust numerical or regulatory content until it has been checked against the original PDF.

## 9. Ask questions (class 14: retrieval pipeline)

Add your OpenRouter key to `.env` as `OPENROUTER_API_KEY` (see `.env.example`), install the two new packages, then:

```powershell
pip install -r requirements.txt
python ask.py "What is a high rise building?"   # one question
python ask.py                                    # interactive mode
python ask.py --retrieve-only "..."              # retrieval only, no LLM call
python ask.py --show-context "..."               # print the exact context sent to the LLM
```

Flow: `process_query` → `Retriever.retrieve` (embed query with the same BGE model → Chroma search → score filter + dedupe) → `build_context` (numbered chunks within a token budget) → `Generator.generate` (a free OpenRouter model, `google/gemma-4-31b-it:free` by default, answers only from context, with citations).

Tune `TOP_K`, `MIN_SCORE` and `MAX_CONTEXT_TOKENS` in `.env`. If no chunk passes `MIN_SCORE`, the LLM is not called.
