from unittest import TestCase

from backend.fusion import reciprocal_rank_fusion


class ReciprocalRankFusionTests(TestCase):
    def test_shared_candidate_below_both_cutoffs_can_rank_first(self):
        visual = ["F001", "F003", "F004", "F002"]
        dense = ["F002", "F003", "F004", "F001"]
        rankings = (iter(visual), iter(dense))
        self.assertEqual(reciprocal_rank_fusion(rankings, 1, rank_offset=10), [("F003", 2 / 12)])

    def test_equal_scores_break_by_image_id_and_return_each_id_once(self):
        rankings = (["F002", "F001", "F003"], ["F001", "F002", "F003"])
        results = reciprocal_rank_fusion(rankings, 5, rank_offset=10)

        self.assertEqual([image_id for image_id, _ in results], ["F001", "F002", "F003"])
        self.assertAlmostEqual(results[0][1], 1 / 11 + 1 / 12)
        self.assertAlmostEqual(results[2][1], 2 / 13)
