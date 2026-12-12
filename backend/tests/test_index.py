from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from backend.index import ImageRecord, SearchIndex, save_index


def make_record(number: int) -> ImageRecord:
    image_id = f"F{number:03d}"
    return ImageRecord(image_id, Path(f"{image_id}.jpg"), "hash", image_id, "", "", "", "")


class SearchIndexTests(TestCase):
    def test_rank_orders_by_score_then_id_before_cutting_to_five(self):
        images = tuple(make_record(i) for i in range(1, 7))
        vectors = np.array([[0, 1]] * 5 + [[1, 0]], dtype=np.float32)
        query = np.array([1, 0], dtype=np.float32)

        results = SearchIndex(images, vectors).rank(query, top_k=5)

        self.assertEqual([image.image_id for image, _ in results], ["F006", "F001", "F002", "F003", "F004"])

    def test_changed_image_at_same_id_requires_rebuilding(self):
        images = (make_record(1),)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "index.npz"
            save_index(path, images, np.array([[1, 0]], dtype=np.float32), "model-revision")
            changed = (replace(images[0], sha256="new image bytes"),)

            with self.assertRaisesRegex(ValueError, "index is stale"):
                SearchIndex.load(path, changed, "model-revision")

    def test_index_from_another_checkpoint_requires_rebuilding(self):
        images = (make_record(1),)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "index.npz"
            save_index(path, images, np.array([[1, 0]], dtype=np.float32), "org/original@revision")

            for checkpoint in ("org/replacement@revision", "org/original@other-revision"):
                with self.subTest(checkpoint=checkpoint), self.assertRaisesRegex(ValueError, "index is stale"):
                    SearchIndex.load(path, images, checkpoint)
