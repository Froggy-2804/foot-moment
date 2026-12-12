import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from backend import benchmark
from backend.config import BM25Config, load_config
from backend.index import ImageRecord


class RankingMetricsTests(TestCase):
    def test_rank_five_counts_for_top_k_metrics_but_rank_six_only_for_rr(self):
        ranking = [(f"F{rank:03}", 1 / rank) for rank in range(1, 7)]

        self.assertEqual(
            benchmark._evaluate_ranking(["F005", "F006"], ranking),
            ({"hit_at_5": 1, "precision_at_5": 0.2, "recall_at_5": 0.5, "reciprocal_rank": 0.2},
             {"F005": 5, "F006": 6}),
        )
        self.assertEqual(
            benchmark._evaluate_ranking(["F006", "F007"], ranking),
            ({"hit_at_5": 0, "precision_at_5": 0.0, "recall_at_5": 0.0, "reciprocal_rank": 1 / 6},
             {"F006": 6, "F007": None}),
        )

    def test_multiple_relevant_results_use_distinct_denominators(self):
        ranking = [(f"F{rank:03}", 1 / rank) for rank in range(1, 7)]
        self.assertEqual(
            benchmark._evaluate_ranking(["F002", "F004", "F007"], ranking),
            ({"hit_at_5": 1, "precision_at_5": 0.4, "recall_at_5": 2 / 3, "reciprocal_rank": 0.5},
             {"F002": 2, "F004": 4, "F007": None}),
        )

    def test_short_rankings_use_the_fixed_precision_cutoff(self):
        metrics, _ = benchmark._evaluate_ranking(["F001"], [("F001", 1.0)])
        self.assertEqual(
            metrics, {"hit_at_5": 1, "precision_at_5": 0.2, "recall_at_5": 1.0, "reciprocal_rank": 1.0},
        )

    def test_empty_rankings_have_zero_quality_metrics(self):
        self.assertEqual(
            benchmark._evaluate_ranking(["F001"], []),
            ({"hit_at_5": 0, "precision_at_5": 0.0, "recall_at_5": 0.0, "reciprocal_rank": 0.0}, {"F001": None}),
        )

    def test_p95_is_nearest_rank_not_interpolated_or_maximum(self):
        samples = [1000, *range(29, 0, -1)]
        stats = benchmark._latency_stats(samples)

        self.assertAlmostEqual(stats["mean_ms"], 1435 / 30)
        self.assertEqual(stats["median_ms"], 15.5)
        self.assertEqual(stats["p95_ms"], 29)


class JudgmentTests(TestCase):
    def setUp(self):
        self.judgment = {
            "id": "Q01", "query": "Red card", "criteria": "Có thẻ đỏ", "relevant_ids": ["F001"],
        }

    def test_rejects_missing_duplicate_and_unknown_relevant_ids(self):
        for ids, error in (
            ([], "Missing relevant IDs"),
            (["F001", "F001"], "Duplicate relevant IDs"),
            (["F002"], "Unknown relevant ID"),
        ):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, error):
                benchmark._load_judgments(json.dumps([{**self.judgment, "relevant_ids": ids}]), {"F001"})

    def test_rejects_repeated_query_text_under_another_id(self):
        rows = [self.judgment, {**self.judgment, "id": "Q02"}]
        with self.assertRaisesRegex(ValueError, "Duplicate benchmark query"):
            benchmark._load_judgments(json.dumps(rows), {"F001"})


class SnapshotTests(TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.queries_path = directory / "queries.json"
        self.report_path = directory / "report.json"
        self.enterContext(patch.object(benchmark, "QUERIES_PATH", self.queries_path))
        self.enterContext(patch.object(benchmark, "REPORT_PATH", self.report_path))
        self.source = json.dumps([
            {"id": "Q01", "query": "Red card", "criteria": "Có thẻ đỏ", "relevant_ids": ["F001"]},
        ], ensure_ascii=False, indent=2) + "\n"
        self.queries_path.write_bytes(self.source.encode("utf-8"))
        self.images = (ImageRecord("F001", directory / "image.jpg", "image-hash", "", "", "", "", None),)
        self.captions = {"F001": "Trọng tài giơ thẻ đỏ"}
        self.config = load_config()

    def _publish_current_snapshot(self):
        benchmark._publish_report(self.report_path, {
            "input_sha256": benchmark._input_signature(self.images, self.captions, self.source, self.config),
        })

    def test_report_is_missing_until_published(self):
        with self.assertRaises(FileNotFoundError):
            benchmark.load_benchmark_report(self.images, self.captions, self.config)

    def test_snapshot_survives_checkout_line_endings_but_rejects_changed_judgments(self):
        self._publish_current_snapshot()
        self.queries_path.write_bytes(self.source.replace("\n", "\r\n").encode("utf-8"))
        benchmark.load_benchmark_report(self.images, self.captions, self.config)

        self.queries_path.write_text(self.source.replace("đỏ", "vàng"), encoding="utf-8")
        with self.assertRaises(benchmark.StaleBenchmarkError):
            benchmark.load_benchmark_report(self.images, self.captions, self.config)

    def test_snapshot_rejects_changed_corpus_hash_or_caption(self):
        self._publish_current_snapshot()
        for images, captions in (
            ((replace(self.images[0], sha256="new-hash"),), self.captions),
            (self.images, {"F001": "Trọng tài giơ thẻ vàng"}),
        ):
            with self.subTest(images=images, captions=captions):
                with self.assertRaises(benchmark.StaleBenchmarkError):
                    benchmark.load_benchmark_report(images, captions, self.config)

    def test_snapshot_rejects_changed_bm25_but_not_index_batch_size(self):
        self._publish_current_snapshot()
        batch_size = self.config.siglip2.batch_size + 1
        siglip2 = self.config.siglip2.model_copy(update={"batch_size": batch_size})
        benchmark.load_benchmark_report(self.images, self.captions, self.config.model_copy(update={"siglip2": siglip2}))

        b = 1 if self.config.bm25.b == 0 else 0
        changed = self.config.model_copy(update={"bm25": BM25Config(k1=self.config.bm25.k1, b=b)})
        with self.assertRaises(benchmark.StaleBenchmarkError):
            benchmark.load_benchmark_report(self.images, self.captions, changed)

    def test_failed_publication_keeps_the_previous_snapshot(self):
        self._publish_current_snapshot()
        previous = self.report_path.read_bytes()

        with self.assertRaises(ValueError):
            benchmark._publish_report(self.report_path, {"median_ms": float("nan")})

        self.assertEqual(self.report_path.read_bytes(), previous)
