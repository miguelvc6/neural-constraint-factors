#!/usr/bin/env python3
"""Compare spawned CPU validator results against serial results on fixed real candidates."""
import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from modules.config import ModelConfig
from modules.data_encoders import dataset_variant_name
from modules.evaluation_artifacts import atomic_write_json,sha256_file
from modules.parallel_candidate_metrics import CandidateMetricPool
from modules.semantics_provenance import load_dataset_identity_contract


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-directory',required=True)
    p.add_argument('--diagnostic-directory',required=True)
    p.add_argument('--workers',type=int,required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    output=Path(args.output)
    assert not output.exists()
    cfg=ModelConfig.from_mapping(json.loads((Path(args.run_directory)/'config.json').read_text())['model_config'])
    spec=importlib.util.spec_from_file_location('worker_benchmark_eval',ROOT/'src/09_eval.py')
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    support=mod._maybe_prepare_global_support(cfg.dataset_variant,cfg.min_occurrence,split='val',none_class=0,strict=True,registry_dataset='full')
    diagnostic=Path(args.diagnostic_directory)
    records=[json.loads(line) for line in (diagnostic/'rows.jsonl').read_text().splitlines()]
    summary=json.loads((diagnostic/'summary.json').read_text())
    assert sha256_file(diagnostic/'rows.jsonl')==summary['rows_sha256']
    assert sha256_file(support.dataset_path)==summary['sampling']['parquet_sha256']
    inputs=[(support.rows[r['split_row_index']],r['candidate_slots']) for r in records]
    start=time.monotonic()
    expected=[support.evaluator.evaluate_candidate_metrics(row,candidates=candidates,primary_factor_index=None) for row,candidates in inputs]
    serial=time.monotonic()-start
    interim=ROOT/'data/interim'/dataset_variant_name(cfg.dataset_variant,cfg.min_occurrence)
    pool=CandidateMetricPool(workers=args.workers,registry_path=support.evaluator.registry_path,
        encoder_path=interim/'globalintencoder.txt',identity_contract=load_dataset_identity_contract(interim))
    try:
        start=time.monotonic()
        futures=[pool.submit(row,candidates,None) for row,candidates in inputs]
        actual=[future.result() for future in futures]
        startup=time.monotonic()-start
        assert [[asdict(m) for m in group] for group in actual]==[[asdict(m) for m in group] for group in expected]
        start=time.monotonic()
        futures=[pool.submit(row,candidates,None) for _ in range(4) for row,candidates in inputs]
        actual=[future.result() for future in futures]
        steady=time.monotonic()-start
        assert [[asdict(m) for m in group] for group in actual]==[[asdict(m) for m in group] for group in expected]*4
    finally:
        pool.close()
    result=dict(status='passed',workers=args.workers,rows=len(records),candidates=sum(len(c) for _,c in inputs),
        serial_seconds=serial,startup_parallel_seconds=startup,steady_parallel_seconds=steady,
        steady_rows=4*len(records),steady_speedup_vs_serial=4*serial/steady,
        all_metric_fields_exactly_equal=True,input_rows_sha256=summary['rows_sha256'])
    atomic_write_json(output,result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
