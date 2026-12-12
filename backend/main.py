import json
from contextlib import asynccontextmanager
from typing import Annotated, TypedDict

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

from .benchmark import QUERIES_PATH, StaleBenchmarkError, load_benchmark_report
from .config import load_config
from .index import DATA_DIR, load_images
from .keyword import load_captions
from .retrieval import METHODS, Method, Retrieval


class SearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    method: Method = "cross_modal"
    top_k: int = Field(default=5, ge=1, le=50)


class GalleryImage(TypedDict):
    image_id: str
    image_url: str
    title: str
    caption_en: str
    source_url: str
    author: str
    license: str
    license_url: str | None


class SearchResult(GalleryImage):
    rank: int
    score: float


class SearchResponse(BaseModel):
    method: Method
    results: list[SearchResult]


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    images = load_images()
    images_by_id = {image.image_id: image for image in images}
    captions = load_captions(DATA_DIR / "captions.jsonl", images_by_id.keys())
    app.state.images_by_id = images_by_id
    app.state.captions = captions
    app.state.gallery_by_id = {
        image.image_id: GalleryImage(
            image_id=image.image_id,
            image_url=str(app.url_path_for("image", image_id=image.image_id)),
            title=image.title,
            caption_en=captions[image.image_id],
            source_url=image.source_url,
            author=image.author,
            license=image.license,
            license_url=image.license_url,
        )
        for image in images
    }
    app.state.retrieval = Retrieval.load(images, captions, config)
    yield


app = FastAPI(title="Foot Moment", lifespan=lifespan)


@app.get("/api/health")
def health(request: Request):
    state = request.app.state
    return {"status": "ok", "model": state.retrieval.config.siglip2.repo_id, "images": len(state.images_by_id)}


@app.get("/api/methods")
def methods() -> dict[str, tuple[Method, ...]]:
    return {"methods": METHODS}


@app.get("/api/benchmark")
def benchmark(request: Request):
    state = request.app.state
    try:
        report = load_benchmark_report(state.retrieval.visual.images, state.captions, state.retrieval.config)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Benchmark has not been generated") from error
    except StaleBenchmarkError as error:
        raise HTTPException(status_code=409, detail="Benchmark no longer matches the dataset") from error
    observations = json.loads((DATA_DIR / "benchmark" / "observations.json").read_text(encoding="utf-8"))
    return {**report, "captions": state.captions, "observations": observations}


@app.get("/api/benchmark/queries")
def benchmark_queries() -> list[dict[str, str]]:
    rows = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    return [{"id": row["id"], "query": row["query"]} for row in rows]


@app.get("/api/gallery")
def gallery(request: Request) -> list[GalleryImage]:
    return list(request.app.state.gallery_by_id.values())


@app.post("/api/search")
def search(body: SearchRequest, request: Request) -> SearchResponse:
    state = request.app.state
    ranked = state.retrieval.rank(body.query, body.method, body.top_k)
    return SearchResponse(
        method=body.method,
        results=[
            SearchResult(**state.gallery_by_id[image_id], rank=rank, score=score)
            for rank, (image_id, score) in enumerate(ranked, start=1)
        ],
    )


@app.get("/images/{image_id}.jpg", name="image", response_class=FileResponse)
def image(image_id: str, request: Request):
    record = request.app.state.images_by_id.get(image_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(record.path, media_type="image/jpeg")
