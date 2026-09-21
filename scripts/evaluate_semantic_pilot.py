#!/usr/bin/env python3
"""Label-blind, matched-decoder validation and candidate headroom for pilot selection."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from torch_geometric.data import Batch
from modules.candidates import CandidateConfig, CandidateCoverage, build_candidates, batch_topk_candidate_triples, score_candidates_from_logits
from modules.config import ModelConfig
from modules.evaluation_artifacts import atomic_write_json, sha256_file
from modules.identity_metrics import semantic_fidelity
from modules.inference_policy import InferencePolicy
from modules.repair_eval import evaluate_paper_metric_instance
from modules.study_sample import sample_split


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def safe_preserving(detail):
    events = detail['events']
    lost = sum(a and not b for a, b in zip(detail['pre_checkable'], detail['post_checkable']))
    return bool(events['eppf']['numerator'] and not events['srr']['numerator'] and lost == 0)


def summarize(records, population):
    """Inverse-inclusion-weighted counts; per-family rows remain directly auditable."""
    support = Counter(r['constraint_type'] for r in records)
    result = {}
    for mode in ('argmax', 'candidates'):
        events = defaultdict(lambda: [0.0, 0.0])
        fidelity = Counter()
        extras = Counter()
        for row in records:
            weight = population[row['constraint_type']] / support[row['constraint_type']]
            r = row[mode]
            for key, event in r['events'].items():
                events[key][0] += weight * event['numerator']
                events[key][1] += weight * event['denominator']
            for action in r['fidelity']['actions'].values():
                for key in ('tp', 'fp', 'fn'):
                    fidelity[key] += weight * action[key]
            extras['malformed_operations'] += weight * r['fidelity']['malformed_operations']
            extras['ungrounded_operations'] += weight * r['fidelity']['ungrounded_operations']
            extras['lost_checkable'] += weight * r['lost_checkable']
            extras['pre_checkable'] += weight * r['pre_checkable_count']
            extras['alternative_primary_fixes'] += weight * bool(r['events']['pfr']['numerator'] and not r['fidelity']['exact_semantic_action'])
        tp, fp, fn = (fidelity[k] for k in ('tp', 'fp', 'fn'))
        result[mode] = dict(micro_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
            fidelity_counts=dict(fidelity), estimated_counts=dict(extras),
            checkability_loss_rate=extras['lost_checkable']/extras['pre_checkable'] if extras['pre_checkable'] else 0,
            paper_metrics={k: dict(value=n/d if d else None, numerator=n, denominator=d) for k,(n,d) in events.items()})
    return result


def run(args):
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    policy = InferencePolicy('bf16', True)
    policy.prepare_environment()
    torch.set_num_threads(2)
    device = torch.device('cuda')
    policy.configure(device)
    evaluator = load('semantic_pilot_eval', ROOT / 'src/09_eval.py')
    run_dir = Path(args.run_directory).resolve()
    cfg = ModelConfig.from_mapping(json.loads((run_dir/'config.json').read_text())['model_config'])
    graphs, identities, sampling = sample_split(ROOT, cfg, 'val', args.per_family, args.seed)
    family_positions = defaultdict(int)
    ordering = []
    for i, identity in enumerate(identities):
        family = identity['constraint_type']
        ordering.append((family_positions[family], family, i))
        family_positions[family] += 1
    order = [i for _, _, i in sorted(ordering)]
    graphs = [graphs[i] for i in order]
    identities = [identities[i] for i in order]
    sampling['batch_order'] = 'deterministic family round robin, original order within family'
    model = evaluator.load_trained_model_for_eval(run_directory=run_dir, model_cfg=cfg, device=device).eval()
    repair = evaluator._maybe_prepare_repair_support(cfg.dataset_variant, cfg.min_occurrence, split='val', none_class=0)
    symbolic = evaluator._maybe_prepare_global_support(cfg.dataset_variant, cfg.min_occurrence, split='val', none_class=0, strict=True, registry_dataset='full')
    candidate_cfg = CandidateConfig(include_gold=False)
    coverage = CandidateCoverage()
    records, gradient_probes = [], []
    training_metric_seconds = 0.0
    training_metric_rows = 0
    start = time.monotonic()
    with (output/'rows.jsonl').open('x') as handle:
        for offset in range(0, len(graphs), 32):
            selected = graphs[offset:offset+32]
            batch = Batch.from_data_list(selected).to(device)
            # Keep the first forward graph for a real parameter-gradient check.
            with torch.set_grad_enabled(args.oracle and offset == 0), policy.autocast(device):
                out = model.forward_for_evaluation(batch)
                logits = out['edit_logits'] if isinstance(out, dict) else out
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite inference logits')
            add_top, del_top = batch_topk_candidate_triples(logits.detach(), topk_triples=20, topk_per_slot=5)
            cpu_logits = logits.detach().float().cpu()
            gradient_losses = []
            for j, graph in enumerate(selected):
                identity = identities[offset+j]
                index = identity['split_row_index']
                row = symbolic.rows[index]
                family = identity['constraint_type']
                candidates, gold_index = build_candidates(context=repair.contexts[index],
                    heuristics=repair.heuristics, proposal_logits=cpu_logits[j], cfg=candidate_cfg,
                    placeholder_ids=set(repair.heuristics.placeholder_ids.values()), num_target_ids=model.num_target_ids,
                    precomputed_add_topk=add_top[j], precomputed_del_topk=del_top[j])
                assert gold_index is None and candidates
                coverage.update(candidates, graph.y)
                candidate_tensor = torch.tensor(candidates, device=device, dtype=torch.long)
                # FP32 score accumulation, identical for both models and objectives.
                scores = score_candidates_from_logits(logits[j].float(), candidate_tensor)
                chosen = int(scores.detach().argmax())
                argmax = logits[j].detach().argmax(-1).cpu().tolist()
                to_evaluate = candidates + [argmax] if args.oracle else [candidates[chosen], argmax]
                raw = symbolic.evaluator.evaluate_candidates(row, candidates=to_evaluate, primary_factor_index=None)
                details = [evaluate_paper_metric_instance(row=row, evaluator=symbolic.evaluator,
                    candidate_slots=slots, constraint_type=family, row_index=index, none_class=0, details=d)
                    for slots,d in zip(to_evaluate,raw)]
                item = {**identity, 'candidate_count':len(candidates), 'candidate_slots':candidates if args.oracle else None}
                chosen_detail = details[chosen if args.oracle else 0]
                for mode, slots, detail in [('argmax',argmax,details[-1]), ('candidates',candidates[chosen],chosen_detail)]:
                    item[mode] = dict(slots=list(slots), events=detail['events'],
                        fidelity=semantic_fidelity(row,slots,symbolic.evaluator.output_vocabulary),
                        historical_stratum=detail['historical_stratum'],
                        pre_checkable_count=sum(detail['pre_checkable']),
                        lost_checkable=sum(a and not b for a,b in zip(detail['pre_checkable'],detail['post_checkable'])))
                if args.oracle:
                    pool = details[:-1]
                    item['oracle'] = dict(primary_available=any(d['events']['pfr']['numerator'] for d in pool),
                        preserving_available=any(d['events']['eppf']['numerator'] for d in pool),
                        safe_preserving_available=any(safe_preserving(d) for d in pool),
                        selected_safe_preserving=safe_preserving(chosen_detail),
                        candidate_events=[dict(events=d['events'], pre_checkable=d['pre_checkable'],post_checkable=d['post_checkable']) for d in pool])
                    if offset == 0:
                        before_metrics = time.monotonic()
                        # Exercise the actual training metric path and supplied graph primary index.
                        training_metrics = symbolic.evaluator.evaluate_candidate_metrics(row, candidates=candidates,
                            primary_factor_index=int(getattr(graph, 'primary_factor_index', 0)))
                        training_metric_seconds += time.monotonic() - before_metrics
                        training_metric_rows += 1
                        for metric, d in zip(training_metrics, pool):
                            assert int(metric.primary_pre_violated and metric.primary_checkable and metric.primary_satisfied) == d['events']['pfr']['numerator']
                            assert metric.secondary_regressions == d['events']['srr']['numerator']
                            assert metric.secondary_regressions_denom == d['events']['srr']['denominator']
                        probabilities = torch.softmax(scores/6.0,0)
                        risk = torch.tensor([1-d['events']['pfr']['numerator'] + (not d['post_base_present']) for d in pool], device=device, dtype=torch.float32)
                        secondary = torch.tensor([d['events']['srr']['numerator']/max(1,d['events']['srr']['denominator']) for d in pool],device=device)
                        eligible = torch.tensor([d['events']['srr']['denominator'] > 0 for d in pool],device=device)
                        loss = (probabilities*risk).sum()
                        if eligible.any():
                            loss = loss + .5*(torch.softmax((scores/6.0)[eligible],0)*secondary[eligible]).sum()
                        gradient_losses.append(loss)
                        gradient_probes.append(dict(row=index, loss=float(loss.detach()),max_probability=float(probabilities.detach().max()),
                            entropy=float(-(probabilities.detach()*probabilities.detach().clamp_min(1e-30).log()).sum())))
                handle.write(json.dumps(item,allow_nan=False)+'\n')
                records.append(item)
            handle.flush()
            if gradient_losses:
                torch.stack(gradient_losses).mean().backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                assert grads and all(torch.isfinite(g).all() for g in grads)
                gradient_norm = float(torch.sqrt(sum(g.float().square().sum() for g in grads)))
                assert gradient_norm > 0, 'No validator gradient reached model parameters'
                model.zero_grad(set_to_none=True)
            print(json.dumps({'rows':len(records),'total':len(graphs),'elapsed_seconds':time.monotonic()-start}),flush=True)
            del logits, out, batch, gradient_losses
    summary = dict(status='complete',completed_at=datetime.now(timezone.utc).isoformat(),
        split='val',checkpoint_sha256=sha256_file(run_dir/'checkpoint.pth'),config_sha256=sha256_file(run_dir/'config.json'),
        sampling=sampling,candidate_config=asdict(candidate_cfg),inference=policy.provenance(device,32),
        candidate_score_precision='fp32',rows=len(records),rows_sha256=sha256_file(output/'rows.jsonl'),
        candidate_coverage=coverage.as_dict(),population_weighted=summarize(records,sampling['population_family_counts']),
        per_family={family:summarize([r for r in records if r['constraint_type']==family],{family:count})
                    for family,count in sampling['population_family_counts'].items()},
        elapsed_seconds=time.monotonic()-start,
        limitation='Fixed stratified validation sample; weighted population estimates, not full-cohort metrics.')
    if args.oracle:
        keys=('primary_available','preserving_available','safe_preserving_available','selected_safe_preserving')
        summary['oracle_counts']={k:sum(r['oracle'][k] for r in records) for k in keys}
        summary['gradient_probe']=dict(parameter_gradient_norm=gradient_norm,rows=gradient_probes)
        summary['training_metric_profile']=dict(rows=training_metric_rows,seconds=training_metric_seconds,
            seconds_per_row=training_metric_seconds/max(1,training_metric_rows))
    atomic_write_json(output/'summary.json',summary)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-directory',required=True)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--per-family',type=int,default=128)
    parser.add_argument('--seed',type=int,default=91427)
    parser.add_argument('--oracle',action='store_true')
    args=parser.parse_args()
    if args.per_family < 1:
        parser.error('--per-family must be positive')
    run(args)
