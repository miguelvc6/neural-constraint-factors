"""Test stopped verification, exact random/tie laws and paired audit boundaries."""
import importlib.util
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('verification_efficiency_test',
    os.environ.get('VERIFICATION_ANALYSIS_SOURCE', ROOT / 'scripts/evaluate_grouped_verification_efficiency.py'))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
spec = importlib.util.spec_from_file_location('verification_benchmark_test',
    os.environ.get('VERIFICATION_BENCHMARK_SOURCE', ROOT / 'scripts/benchmark_grouped_verification_efficiency.py'))
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class VerificationEfficiencyTest(unittest.TestCase):
    def exhaustive_expected(self, orders, labels, budget):
        hits, calls = [], []
        for order in orders:
            hit, used = False, 0
            for index in order[:budget]:
                used += 1
                if labels[index]:
                    hit = True
                    break
            hits.append(float(hit))
            calls.append(used)
        return sum(hits) / len(hits), sum(calls) / len(calls)

    def test_uniform_random_matches_all_permutations(self):
        for labels in ([False]*4, [True]*4, [False, True, False, True], [False, False, False, True]):
            expected = analysis.expectations([list(range(4))], labels)
            orders = list(itertools.permutations(range(4)))
            for i, budget in enumerate(analysis.BUDGETS):
                hit, calls = self.exhaustive_expected(orders, labels, budget)
                self.assertAlmostEqual(expected['success'][i], hit)
                self.assertAlmostEqual(expected['validations'][i], calls)

    def test_ties_after_failed_high_score_stop_at_first_success(self):
        labels = [False, True, False, True, False]
        blocks = [[0], [1, 2, 3], [4]]
        orders = [(0, *middle, 4) for middle in itertools.permutations([1, 2, 3])]
        actual = analysis.expectations(blocks, labels)
        for i, budget in enumerate(analysis.BUDGETS):
            hit, calls = self.exhaustive_expected(orders, labels, budget)
            self.assertAlmostEqual(actual['success'][i], hit)
            self.assertAlmostEqual(actual['validations'][i], calls)

    def test_unsupported_and_empty_eligible_pools_abstain_with_clipped_cost(self):
        unsupported = analysis.expectations([[0], [2]], [False]*3)
        self.assertEqual(unsupported['success'], [0, 0, 0, 0])
        self.assertEqual(unsupported['validations'], [1, 2, 2, 2])
        self.assertEqual(analysis.expectations([], [False, False])['validations'], [0, 0, 0, 0])

    def test_every_eligible_method_reaches_same_full_pool_ceiling(self):
        row = {'source_key': 'row', 'candidates': [[i]*6 for i in range(5)],
               'base_preserved': [True, False, True, True, False],
               'scores': {method: [1, 100, 0, 0, 200] for method in
                          ('a1', 'b0', 'a1_off', 'b0_historical')},
               'candidate_safe_labels': [False, False, True, False, False]}
        for method in analysis.METHODS:
            result = analysis.expectations(analysis.method_blocks(method, row), row['candidate_safe_labels'])
            self.assertAlmostEqual(result['success'][-1], 1)
            self.assertLessEqual(result['validations'][-1], 3)

    def test_rankers_and_tie_realisation_do_not_read_acceptance_labels(self):
        row = {'source_key': 'same', 'candidates': [[i]*6 for i in range(4)],
               'base_preserved': [True]*4,
               'scores': {method: [0, .5, .5, 0] for method in
                          ('a1', 'b0', 'a1_off', 'b0_historical')}}
        before = {m: benchmark.realised_order(analysis, m, row) for m in analysis.METHODS}
        row['candidate_safe_labels'] = [True, False, False, False]
        after = {m: benchmark.realised_order(analysis, m, row) for m in analysis.METHODS}
        self.assertEqual(before, after)
        self.assertEqual(after['a1'], after['b0'])

    def test_invalid_order_and_nonfinite_scores_rejected(self):
        with self.assertRaises(ValueError):
            analysis.expectations([[0], [0]], [True])
        with self.assertRaises(ValueError):
            analysis.score_blocks([float('nan')], [True])
        with self.assertRaises(ValueError):
            analysis.score_blocks([1], [1])

    def test_receipt_corruption_stops_before_analysis(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'provenance.json').write_text(json.dumps({'source_commit': analysis.SOURCE_COMMIT}))
            (root / 'scores.jsonl').write_text('first\n')
            status = {'status': 'complete', 'provenance.json_sha256': analysis.sha256(root/'provenance.json'),
                      'scores.jsonl_sha256': analysis.sha256(root/'scores.jsonl')}
            (root / 'status.json').write_text(json.dumps(status))
            analysis.checked_evaluation(root, {})
            (root / 'scores.jsonl').write_text('corrupt\n')
            with self.assertRaisesRegex(ValueError, 'receipt differs'):
                analysis.checked_evaluation(root, {})

    def test_live_verifier_does_not_silently_strengthen_acceptance(self):
        record = {'pre_outcome': [0, 1], 'candidate_outcome': [[1, 0]],
            'factor_ids': [7, 8], 'primary_factor_index': 0,
            'base_preserved': [True], 'candidate_safe_labels': [True]}
        detail = {'pre_checkable': [True, True], 'pre_satisfied': [0, 1],
            'post_checkable': [True, True], 'post_satisfied': [1, 0],
            'local_constraint_ids': [7, 8], 'primary_factor_index': 0, 'post_focus_present': True}
        self.assertTrue(benchmark.verify_detail(record, 0, detail))
        detail['post_checkable'][1] = False
        with self.assertRaisesRegex(ValueError, 'differs from cached'):
            benchmark.verify_detail(record, 0, detail)

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'NumPy supplied by the VM environment')
    def test_bootstrap_resamples_subjects_instead_of_duplicate_rows(self):
        records = [{'subject': 'a'}]*3 + [{'subject': 'b'}]
        outcomes = []
        for i in range(4):
            item = {method: {'success': [0.0]*4, 'validations': [0.0]*4} for method in analysis.METHODS}
            item['a1']['success'] = [float(i < 3)]*4
            outcomes.append(item)
        result = analysis.bootstrap(records, outcomes, 42, 'selection_event')
        self.assertEqual(result['canonical_subject_groups'], 2)
        primary = result['a1_minus']['b0']['2']
        self.assertAlmostEqual(primary['yield_difference'], .75)
        self.assertEqual(primary['yield_difference_paired_subject_ci95'], [0.0, 1.0])


if __name__ == '__main__':
    unittest.main()
