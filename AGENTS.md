# Repository Guidelines

## Project Overview

`foot-moment` is a CS336 project for finding still images of football moments from Vietnamese descriptions. The coursework compares cross-modal, attribute-based, and scene-graph retrieval on 50 images and 10 queries. It does not localize segments in video. The SigLIP 2 API is implemented; the other methods are planned.

## Architecture & Data Flow

- **Offline indexing:** Assign stable image IDs, record source and license, and prepare reusable image embeddings and annotations. Cross-modal search reads image embeddings; attribute search reads per-entity properties; scene-graph search adds directed relations to those same entities.
- **Online retrieval:** Pass the same query to each method and rank the same image corpus. Share the query parser between attribute and scene-graph search. Keep ranking independent of the demo UI and of evaluation labels.
- **Evaluation:** Compare each method's top five IDs against independently labeled relevance judgments. For a same-caption control, compare keyword and semantic search over identical descriptions.

## Key Directories

- `data/` — 50 JPEGs, source and license manifest, and generated SigLIP 2 index.
- `backend/` — FastAPI routes, encoder, offline index builder, and ranking tests. Keep ranking independent of the API and UI.
- `frontend/` — React and TypeScript search UI; Vite proxies `/api` and `/images` to FastAPI.

## Development Commands

From the repository root, install `backend/requirements.txt`, build the index with `python -m backend.build_index`, and run `python -m uvicorn backend.main:app`. See `README.md` for environment setup and an API example. No lint command is defined.
Run `npm ci`, `npm run dev`, and `npm run build` from `frontend/`. The UI discovers enabled pipelines through `/api/methods`.

## Code Conventions & Common Patterns

Follow these patterns when extending retrieval:

- Keep ranking and metric functions deterministic. Pass corpus data and model dependencies explicitly; load models and indexes once at the entry point rather than on each query.
- Break score ties by image ID (e.g. `F001`). Keep attributes bound to their entity; preserve relation direction (e.g. `left_of(p1, p2)`). Do not silently treat unknown or unsupported query conditions as matches.
- Keep IDs stable across images, annotations, and evaluation. Never use test relevance labels as ranking input.

## Important Files

- `backend/main.py` — `POST /api/search`, model and index startup, and local image responses.
- `backend/siglip2_model.py` — pinned multilingual SigLIP 2 checkpoint and image/text encoding.
- `data/manifest.jsonl` — stable IDs, local image paths, hashes, and attribution; not a source of relevance labels.
- [Course retrieval baseline](https://github.com/Hungquan5/retrievalBaseline) — external reference, not a vendored dependency.

## Runtime/Tooling Preferences

Use Python 3.13 and pip for the backend; Node.js 22.12+ and npm for the frontend. SigLIP 2 uses PyTorch on CUDA when available, otherwise CPU. No vector database or external retrieval service is needed for 50 images.

## Testing & QA

Run `python -m unittest discover -s backend/tests`. Use small deterministic cases for ranking and metrics: tied scores, swapped relation directions, attributes on the wrong entity, and a correct result at rank 5 versus rank 6.

For coursework evaluation, freeze the 10 queries and all relevant image IDs **before** inspecting rankings. Save five ranked results per query and method. Report **Hit@5** as the number of queries with at least one relevant result in the top five, divided by 10. It measures retrieval quality, not code coverage.
