"""The corrected common action encoder must retain ordered edit identity."""
import importlib.util
from pathlib import Path
import unittest

import torch


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/recode_factor_consequence_cache.py'
spec = importlib.util.spec_from_file_location('recode_factor_consequence_cache', SCRIPT)
recode = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recode)


class DecoderActionFeatureTests(unittest.TestCase):
    def checkpoint(self):
        generator = torch.Generator().manual_seed(19)
        state = {}
        for head, class_name in recode.SLOT_HEADS:
            state[f'{head}.weight'] = torch.randn((3, 400), generator=generator)
            state[f'{head}.bias'] = torch.randn((3,), generator=generator)
        return {'model_state': state, 'model_cfg': {
            'entity_class_ids': [0, 1, 2], 'predicate_class_ids': [0, 3, 4]}}

    def test_ordered_distinct_candidates_produce_distinct_finite_vectors(self):
        encoder = recode.DecoderActionFeatures(self.checkpoint())
        actions = torch.tensor([[0, 0, 0, 0, 0, 0], [1, 3, 2, 0, 0, 0],
                                [0, 0, 0, 1, 3, 2], [2, 3, 1, 0, 0, 0]])
        features = encoder(actions)
        self.assertEqual(tuple(features.shape), (4, recode.FEATURE_DIM))
        self.assertTrue(torch.isfinite(features).all())
        self.assertEqual(len(torch.unique(features, dim=0)), 4)
        self.assertTrue(torch.equal(features, recode.DecoderActionFeatures(self.checkpoint())(actions)))

    def test_slot_vocabulary_is_checked(self):
        encoder = recode.DecoderActionFeatures(self.checkpoint())
        with self.assertRaisesRegex(ValueError, 'invalid for slot'):
            encoder(torch.tensor([[0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]]))


if __name__ == '__main__':
    unittest.main()
