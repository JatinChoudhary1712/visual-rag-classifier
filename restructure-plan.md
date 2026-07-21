# Restructure visual-rag-classifier into a layered FastAPI service

## Context
The project is currently two flat CLI scripts: [main.py](main.py) builds the knowledge base (embeds images from `input/empty` and `input/filled` with DINOv2, saves `embeddings.npy` + `metadata.json`), and [search.py](search.py) re-loads that KB and classifies query images/PDFs from a fixed `query/` folder via top-3 cosine-similarity scoring. There's no API, no reuse between the two scripts (model loading and embedding logic are duplicated), and no tests.

Per the user's handwritten notes, the target is a modular, layered production structure (routers → services → repositories, config, DI). Confirmed scope for this pass (v0):
- **FastAPI service**, not a batch script — endpoints for ingest and classify.
- **No database yet** — `knowledge_base/embeddings.npy` + `metadata.json` stay as the storage format, just wrapped behind a repository interface so a DB can slot in later without touching services/routers.
- Focus is the classification logic being clean, testable, and correctly separated from I/O and model loading — not infra completeness (no Postgres, no Airflow, no static UI in this pass).

## Target structure

```
visual-rag-classifier/
├── src/
│   ├── main.py                        # FastAPI() app, lifespan loads DINOv2 once, includes routers
│   ├── config.py                      # pydantic-settings: MODEL_NAME, DEVICE, TOP_N, MARGIN, folder paths
│   ├── dependencies.py                # DI providers (singleton embedding service, repository, config)
│   ├── routers/
│   │   ├── ingest.py                  # POST /ingest
│   │   └── classify.py                # POST /classify, GET /kb/stats
│   ├── schemas/
│   │   └── classification.py          # Pydantic request/response models
│   ├── services/
│   │   ├── embedding_service.py       # DINOv2 load + embed(image) -> np.ndarray
│   │   ├── ingestion_service.py       # scan input/ folders, embed, persist
│   │   └── classification_service.py # top-k cosine similarity scoring + decision
│   ├── repositories/
│   │   └── kb_repository.py           # load/save/filter-by-label over embeddings.npy + metadata.json
│   ├── models/                        # placeholder, empty in v0 (no DB)
│   └── db/                            # placeholder, empty in v0 (no DB)
├── tests/
│   └── test_classification_service.py # unit test top-k scoring against synthetic embeddings
├── input/                             # unchanged
├── knowledge_base/                    # unchanged (embeddings.npy, metadata.json)
├── query/                             # becomes dev-only sample data; real queries go through POST /classify uploads
├── main.py, search.py                 # deleted once ported
└── pyproject.toml                     # + fastapi, uvicorn[standard], pydantic-settings, python-multipart
```

## Component responsibilities & code mapping

- **`services/embedding_service.py`** — pulls out the duplicated model-loading + embed logic from [main.py:28-43](main.py#L28-L43) and [search.py:30-45](search.py#L30-L45), and the per-image embed step ([main.py:87-96](main.py#L87-L96), [search.py:117-124](search.py#L117-L124)) into one `EmbeddingService` with `embed(image: PIL.Image) -> np.ndarray`. Loaded **once** as a singleton at app startup (via FastAPI `lifespan`, stored on `app.state`) — not per-request, since DINOv2 load is expensive.

- **`repositories/kb_repository.py`** — wraps `knowledge_base/embeddings.npy` + `metadata.json` I/O: `load()`, `save(embeddings, metadata)`, `get_by_label(label)` (replaces the `empty_mask`/`filled_mask` filtering in [search.py:58-64](search.py#L58-L64)). This is the seam where a future DB swap happens — routers/services never touch the files directly.

- **`services/ingestion_service.py`** — the scan-and-embed loop from [main.py:53-107](main.py#L53-L107): walk `input/empty` + `input/filled`, embed each image via `EmbeddingService`, build metadata, call `kb_repository.save(...)`. Returns counts per label.

- **`services/classification_service.py`** — the scoring/decision logic from [search.py:130-148](search.py#L130-L148): given a query embedding + empty/filled reference arrays + `TOP_N`/`MARGIN` (from config), compute top-k averaged cosine similarity per class and decide. Pure function of arrays in, `PredictionResult` out — no model, no filesystem, so it's directly unit-testable.

- **query/page loading** — the image+PDF page extraction helper `load_query_images()` ([search.py:77-97](search.py#L77-L97)) gets adapted to work on uploaded bytes instead of a folder path (`fitz.open(stream=...)` for PDFs), used inside the `/classify` router.

- **`routers/ingest.py`** — `POST /ingest`: triggers `IngestionService.run()` over the existing `input/empty` + `input/filled` folders, returns `IngestResponse{total, empty_count, filled_count}`.

- **`routers/classify.py`** — `POST /classify`: accepts one or more uploaded files (image or PDF), extracts pages, embeds each, runs `ClassificationService`, returns `ClassifyResponse{results: [...], summary}`. `GET /kb/stats`: returns current KB counts via the repository, without re-ingesting.

- **`config.py`** — `pydantic-settings` `BaseSettings` replacing the hardcoded constants in both scripts (`MODEL_NAME`, `DEVICE` auto-detect, `TOP_N=3`, `MARGIN=0.0`, `INPUT_EMPTY_DIR`, `INPUT_FILLED_DIR`, `KB_DIR`, `EMBEDDINGS_FILE`, `METADATA_FILE`), overridable via `.env`.

- **`dependencies.py`** — FastAPI `Depends()` providers: `get_embedding_service()` (returns the app-startup singleton), `get_kb_repository()`, wiring services together for the routers.

- **`main.py`** (new, under `src/`) — `FastAPI()` app with a `lifespan` context that loads the `EmbeddingService` once at startup, includes the `ingest` and `classify` routers. Run via `uvicorn src.main:app`.

- **`models/` and `db/`** — left empty/placeholder this pass since there's no DB yet; they exist so the DB can be added later without a restructure.

## Dependencies to add
`fastapi`, `uvicorn[standard]`, `pydantic-settings`, `python-multipart` (required by FastAPI for `UploadFile` parsing) — added to [pyproject.toml](pyproject.toml).

## Migration order
1. `config.py` (centralize constants) → 2. `services/embedding_service.py` → 3. `repositories/kb_repository.py` → 4. `services/ingestion_service.py` + `services/classification_service.py` → 5. `schemas/` → 6. `routers/` + `dependencies.py` + `main.py` → 7. delete old `main.py`/`search.py` once parity is confirmed → 8. `tests/test_classification_service.py`.

## Verification
- `uv run uvicorn src.main:app --reload`, confirm DINOv2 loads once at startup (not per-request) via log line and startup timing.
- Hit `POST /ingest` (empty body) via Swagger UI (`/docs`) or `curl`, confirm `knowledge_base/embeddings.npy` + `metadata.json` are written identically in shape/content to the current script's output.
- Hit `POST /classify` with a sample PDF/image from `query/`, confirm predictions match what `search.py` currently prints for the same file (same `TOP_N=3`, `MARGIN=0.0` decision logic — no behavior change, just relocated).
- `GET /kb/stats` returns correct empty/filled counts.
- `uv run pytest tests/` — unit test feeds synthetic empty/filled embedding arrays into `ClassificationService` and asserts the top-k averaging + margin decision matches hand-computed expected output, plus a tie-goes-to-filled edge case (mirrors [search.py:143](search.py#L143)'s `>=`).
