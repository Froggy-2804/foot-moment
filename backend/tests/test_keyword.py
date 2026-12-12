from pathlib import Path
from tempfile import TemporaryDirectory
from unicodedata import normalize
from unittest import TestCase

from backend.config import BM25Config
from backend.keyword import BM25Index, load_captions


class BM25IndexTests(TestCase):
    config = BM25Config(k1=1.2, b=0.75)

    def test_matches_decomposed_vietnamese_case_insensitively_without_dropping_accents(self):
        index = BM25Index({"F001": "Bóng", "F002": "Bong", "F003": "Bóngđá"}, self.config)

        results = index.rank(normalize("NFD", "BÓNG!?"), top_k=5)

        self.assertEqual([image_id for image_id, _ in results], ["F001"])

    def test_rare_terms_outweigh_common_terms(self):
        index = BM25Index({"F001": "thẻ đỏ", "F002": "thẻ vàng", "F003": "áo đỏ"}, self.config)

        results = index.rank("thẻ vàng", top_k=5)

        self.assertEqual([image_id for image_id, _ in results], ["F002", "F001"])

    def test_adjacent_terms_distinguish_card_color_from_shirt_color(self):
        index = BM25Index({
            "F001": "Trọng tài áo vàng giơ thẻ đỏ.",
            "F002": "Trọng tài áo đỏ giơ thẻ vàng.",
        }, self.config)

        results = index.rank("trọng tài giơ thẻ vàng", top_k=5)

        self.assertEqual([image_id for image_id, _ in results], ["F002", "F001"])

    def test_repeated_document_terms_help_and_longer_captions_are_penalized(self):
        index = BM25Index({"F001": "cúp trên sân", "F002": "cúp vàng", "F003": "cúp cúp"}, self.config)

        self.assertEqual([image_id for image_id, _ in index.rank("cúp", 5)], ["F003", "F002", "F001"])

    def test_equal_scores_break_by_image_id_before_top_five(self):
        index = BM25Index({f"F{i:03}": "phạt góc" for i in range(6, 0, -1)}, self.config)

        results = index.rank("phạt góc", top_k=5)

        self.assertEqual([image_id for image_id, _ in results], [f"F{i:03}" for i in range(1, 6)])

    def test_does_not_fill_results_with_non_matching_images(self):
        index = BM25Index({"F001": "ném biên"}, self.config)

        for query in ("khởi động", "?!"):
            with self.subTest(query=query):
                self.assertEqual(index.rank(query, top_k=5), [])


class CaptionLoadingTests(TestCase):
    def test_rejects_duplicate_caption_instead_of_overwriting(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "captions.jsonl"
            path.write_text(
                '{"image_id":"F001","caption_en":"saves the ball"}\n'
                '{"image_id":"F001","caption_en":"takes a throw-in"}\n',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Duplicate caption for F001"):
                load_captions(path, {"F001"})

    def test_rejects_captions_for_a_different_active_corpus(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "captions.jsonl"
            path.write_text('{"image_id":"F003","caption_en":"shoots the ball"}\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, r"missing=\['F001'\], unknown=\['F003'\]"):
                load_captions(path, {"F001"})
