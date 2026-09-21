"""Spawned CPU validator workers; preserves candidate order and validator semantics."""
from concurrent.futures import Future, ProcessPoolExecutor
import multiprocessing
from types import SimpleNamespace

_evaluator = None


def _initialize(registry_path, encoder_path, identity_contract):
    global _evaluator
    import torch
    from modules.identity_encoding import load_pipeline_encoder
    from modules.reranker_eval import CandidateConstraintEvaluator
    torch.set_num_threads(1)
    encoder = load_pipeline_encoder(encoder_path)
    encoder.freeze()
    _evaluator = CandidateConstraintEvaluator(registry_path, encoder=encoder,
        identity_contract=identity_contract, assume_complete=True, constraint_scope='local',
        use_encoded_ids=True, require_hierarchy=True)


def _evaluate(payload):
    row, candidates, primary = payload
    return _evaluator.evaluate_candidate_metrics(SimpleNamespace(**row), candidates=candidates,
                                                  primary_factor_index=primary)


class CandidateMetricPool:
    def __init__(self, *, workers, registry_path, encoder_path, identity_contract):
        self.executor = ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'), initializer=_initialize,
            initargs=(str(registry_path), str(encoder_path), identity_contract))

    def submit(self, row, candidates, primary):
        # DataFrame-generated namedtuple classes are not portable across spawn.
        payload = row._asdict() if hasattr(row, '_asdict') else vars(row)
        return self.executor.submit(_evaluate, (dict(payload), candidates, primary))

    def close(self):
        self.executor.shutdown(wait=True)


def submit_candidate_metrics(evaluator, pool, row, candidates, primary):
    if pool is not None:
        return pool.submit(row, candidates, primary)
    future = Future()
    future.set_result(evaluator.evaluate_candidate_metrics(row, candidates=candidates,
                                                            primary_factor_index=primary))
    return future
