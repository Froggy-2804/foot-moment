from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from backend.config import load_config
from backend.fusion import reciprocal_rank_fusion
from backend.keyword import BM25Index


_CONFIG = """\
siglip2:
  repo_id: org/checkpoint
  revision: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
  device: cpu
  batch_size: 3
bm25:
  k1: 0
  b: 0
fusion:
  rank_offset: 0
"""


class ConfigTests(TestCase):
    def test_alternate_file_changes_scores_and_checkpoint_identity(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "custom.yaml"
            path.write_text(_CONFIG, encoding="utf-8")
            with patch.dict("os.environ", {"FOOT_MOMENT_CONFIG": str(path)}):
                config = load_config()

        self.assertEqual(config.siglip2.checkpoint, "org/checkpoint@" + "a" * 40)
        bm25 = BM25Index({"F001": "bóng", "F002": "bóng bóng bóng"}, config.bm25)
        results = bm25.rank("bóng", 2)
        self.assertEqual([image_id for image_id, _ in results], ["F001", "F002"])
        self.assertAlmostEqual(results[0][1], results[1][1])
        rankings = (["F001", "F002", "F003"], ["F002", "F003", "F001"])
        self.assertEqual(
            reciprocal_rank_fusion(rankings, 2, rank_offset=config.fusion.rank_offset),
            [("F002", 1.5), ("F001", 1 + 1 / 3)],
        )

    def test_invalid_yaml_unknown_keys_and_invalid_values_fail_validation(self):
        cases = (
            (_CONFIG.replace("batch_size: 3", "batch_size: ["), "Invalid configuration"),
            (_CONFIG.replace("batch_size: 3", "batch_sizes: 3"), "batch_sizes"),
            (_CONFIG.replace("batch_size: 3", "batch_size: 0"), "batch_size"),
            (_CONFIG.replace("b: 0", "b: 2"), "bm25.b"),
            (_CONFIG.replace("rank_offset: 0", "rank_offset: -1"), "fusion.rank_offset"),
            (_CONFIG.replace("a" * 40, "main"), "siglip2.revision"),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.yaml"
            for text, message in cases:
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    path.write_text(text, encoding="utf-8")
                    load_config(path)
