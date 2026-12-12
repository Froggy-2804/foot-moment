"""Run the frozen retrieval benchmark offline with python -m backend.benchmark."""

import json
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import fmean, median
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any, TypedDict

from .config import AppConfig, load_config
from .dense_model import CAPTION_MODEL_ID
from .index import DATA_DIR, ImageRecord, load_images
from .keyword import _terms, load_captions
from .retrieval import METHODS, Retrieval

QUERIES_PATH = DATA_DIR / "benchmark" / "queries.json"
REPORT_PATH = DATA_DIR / "benchmark" / "report.json"
TOP_K = 5
TRIALS = 3
_BENCHMARK_SOURCES = (
    "benchmark.py", "retrieval.py", "keyword.py", "fusion.py", "index.py", "siglip2_model.py", "dense_model.py",
)


class StaleBenchmarkError(ValueError):
    """The published benchmark does not match the current inputs."""


class _Judgment(TypedDict):
    id: str
    query: str
    criteria: str
    relevant_ids: list[str]


def _load_judgments(source: str, image_ids: set[str]) -> list[_Judgment]:
    rows = json.loads(source)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty array of benchmark judgments")

    judgments: list[_Judgment] = []
    seen_ids: set[str] = set()
    seen_queries: set[str] = set()
    for position, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Invalid benchmark judgment at position {position}")
        query_id, query, criteria = (row.get(key) for key in ("id", "query", "criteria"))
        if not all(isinstance(value, str) and value.strip() for value in (query_id, query, criteria)):
            raise ValueError(f"Missing ID, query or criteria in judgment at position {position}")
        if query_id in seen_ids or query in seen_queries:
            raise ValueError(f"Duplicate benchmark query: {query_id}")

        relevant_ids = row.get("relevant_ids")
        if not isinstance(relevant_ids, list) or not relevant_ids:
            raise ValueError(f"Missing relevant IDs for {query_id}")
        for image_id in relevant_ids:
            if not isinstance(image_id, str) or image_id not in image_ids:
                raise ValueError(f"Unknown relevant ID for {query_id}: {image_id!r}")
        if len(set(relevant_ids)) != len(relevant_ids):
            raise ValueError(f"Duplicate relevant IDs for {query_id}")

        seen_ids.add(query_id)
        seen_queries.add(query)
        judgments.append({
            "id": query_id, "query": query, "criteria": criteria, "relevant_ids": relevant_ids,
        })
    return judgments


class _QueryMetrics(TypedDict):
    hit_at_5: int
    precision_at_5: float
    recall_at_5: float
    reciprocal_rank: float


def _evaluate_ranking(
    relevant_ids: Sequence[str],
    full_results: Sequence[tuple[str, float]],
) -> tuple[_QueryMetrics, dict[str, int | None]]:
    positions: dict[str, int | None] = dict.fromkeys(relevant_ids)
    top_hits = 0
    first_rank = None
    for rank, (image_id, _) in enumerate(full_results, start=1):
        if image_id in positions:
            positions[image_id] = rank
            top_hits += rank <= TOP_K
            if first_rank is None:
                first_rank = rank
    return {
        "hit_at_5": int(top_hits > 0),
        "precision_at_5": top_hits / TOP_K,
        "recall_at_5": top_hits / len(relevant_ids),
        "reciprocal_rank": 1 / first_rank if first_rank is not None else 0.0,
    }, positions


def _latency_stats(samples: Sequence[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "mean_ms": fmean(ordered),
        "median_ms": median(ordered),
        "p95_ms": ordered[ceil(0.95 * len(ordered)) - 1],
    }


def _input_signature(
    images: tuple[ImageRecord, ...], captions: dict[str, str],
    judgments_source: str, config: AppConfig,
) -> str:
    inputs = {
        "images": sorted((image.image_id, image.sha256) for image in images),
        "captions": captions,
        "judgments_sha256": sha256(judgments_source.encode("utf-8")).hexdigest(),
        "benchmark_sources_sha256": {
            name: sha256(Path(__file__).with_name(name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            for name in _BENCHMARK_SOURCES
        },
        "config": config.model_dump(mode="json", exclude={"siglip2": {"batch_size"}}),
        "methods": METHODS,
        "top_k": TOP_K,
        "trials": TRIALS,
    }
    encoded = json.dumps(inputs, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def load_benchmark_report(
    images: tuple[ImageRecord, ...], captions: dict[str, str], config: AppConfig
) -> dict[str, Any]:
    stale = "Benchmark report is stale. Run python -m backend.benchmark"
    try:
        with REPORT_PATH.open(encoding="utf-8") as file:
            report = json.load(file)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise StaleBenchmarkError(stale) from error
    try:
        judgments_source = QUERIES_PATH.read_text(encoding="utf-8")
    except (FileNotFoundError, UnicodeDecodeError) as error:
        raise StaleBenchmarkError(stale) from error
    if not isinstance(report, dict) or report.get("input_sha256") != _input_signature(
        images, captions, judgments_source, config
    ):
        raise StaleBenchmarkError(stale)
    return report


def _run_queries(
    retrieval: Retrieval,
    judgments: list[_Judgment],
    captions: dict[str, str],
    image_count: int,
) -> list[dict[str, Any]]:
    queries = []
    for judgment in judgments:
        query, relevant_ids = judgment["query"], judgment["relevant_ids"]
        runs = []
        for method in METHODS:
            retrieval.rank(query, method, TOP_K)  # Warm-up is not timed.
            timings = []
            for _ in range(TRIALS):
                start = perf_counter()
                retrieval.rank(query, method, TOP_K)
                timings.append((perf_counter() - start) * 1000)
            full_results = retrieval.rank(query, method, image_count)
            top_results = full_results[:TOP_K]
            metrics, positions = _evaluate_ranking(relevant_ids, full_results)
            run = {
                "method": method,
                **metrics,
                "latency_ms": median(timings),
                "latency_samples_ms": timings,
                "results": [{"image_id": image_id, "score": score} for image_id, score in top_results],
                "relevant_ranks": positions,
            }
            if method == "keyword" and not metrics["hit_at_5"]:
                diagnostic_ids = [top_results[0][0], *relevant_ids] if top_results else relevant_ids
                query_terms = set(_terms(query))
                run["keyword_overlap"] = {
                    image_id: sorted(query_terms.intersection(_terms(captions[image_id])))
                    for image_id in diagnostic_ids
                }
            runs.append(run)
        queries.append({**judgment, "runs": runs})
    return queries


def _summarize_queries(queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_method = {method: [] for method in METHODS}
    for query in queries:
        for run in query["runs"]:
            by_method[run["method"]].append(run)
    return [
        {
            "method": method,
            "hits": sum(run["hit_at_5"] for run in runs),
            "hit_at_5": fmean(run["hit_at_5"] for run in runs),
            "precision_at_5": fmean(run["precision_at_5"] for run in runs),
            "recall_at_5": fmean(run["recall_at_5"] for run in runs),
            "mrr": fmean(run["reciprocal_rank"] for run in runs),
            **_latency_stats([sample for run in runs for sample in run["latency_samples_ms"]]),
        }
        for method, runs in by_method.items()
    ]


def _publish_report(path: Path, report: dict[str, Any]) -> None:
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    pending = Path(temporary.name)
    try:
        with temporary as file:
            json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def main() -> None:
    config = load_config()
    images = load_images()
    image_ids = {image.image_id for image in images}
    captions = load_captions(DATA_DIR / "captions.jsonl", image_ids)
    judgments_source = QUERIES_PATH.read_text(encoding="utf-8")
    judgments = _load_judgments(judgments_source, image_ids)
    retrieval = Retrieval.load(images, captions, config)
    queries = _run_queries(retrieval, judgments, captions, len(images))
    report = {
        "input_sha256": _input_signature(images, captions, judgments_source, config),
        "generated_at": datetime.now(UTC).isoformat(),
        "device": retrieval.device,
        "model": config.siglip2.repo_id,
        "dense_model": CAPTION_MODEL_ID,
        "top_k": TOP_K,
        "trials": TRIALS,
        "image_count": len(images),
        "summary": _summarize_queries(queries),
        "queries": queries,
    }
    _publish_report(REPORT_PATH, report)
    print(f"Benchmarked {len(queries)} queries on {retrieval.device}: {REPORT_PATH}")


if __name__ == "__main__":
    main()
