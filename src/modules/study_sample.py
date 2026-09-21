"""Fixed per-family samples for validation-only semantic pilot diagnostics."""
import json
import pickle
from collections import Counter
from modules.evaluation_artifacts import sha256_file

def scalar(value):
    return value.item() if hasattr(value, "numel") and value.numel() == 1 else value

def sample_split(root, model_cfg, split, per_family, seed):
    import numpy as np
    import pyarrow.parquet as pq
    from modules.data_encoders import (
        _torch_load_trusted, dataset_variant_name, discover_graph_artifacts,
        graph_dataset_filename,
    )

    variant = dataset_variant_name(model_cfg.dataset_variant, model_cfg.min_occurrence)
    parquet = root / 'data/interim' / variant / f'df_{split}.parquet'
    columns = ['constraint_type', 'source_index', 'source_key']
    table = pq.read_table(parquet, columns=columns)
    families = table['constraint_type'].to_numpy()
    rng = np.random.default_rng(seed)
    chosen, population = [], {}
    for family in sorted(set(families)):
        eligible = np.flatnonzero(families == family)
        population[str(family)] = int(len(eligible))
        chosen.extend(int(i) for i in rng.choice(eligible, min(per_family, len(eligible)), replace=False))
    chosen.sort()
    identities = {i: table.slice(i, 1).to_pylist()[0] for i in chosen}
    del table
    graph_path = root / 'data/processed' / variant / graph_dataset_filename(
        split, model_cfg.encoding, constraint_representation=model_cfg.constraint_representation)
    manifest_path = graph_path.with_suffix(graph_path.suffix + '.manifest.json')
    manifest = json.loads(manifest_path.read_text())
    artifacts = discover_graph_artifacts(graph_path)
    ordered = manifest['ordered_shards']
    if len(artifacts) != len(ordered) or manifest['graph_count'] != len(families):
        raise ValueError('Graph/row manifest count mismatch')
    selected, start, loaded, checksums = {}, 0, 0, []
    wanted = np.array(chosen)
    for artifact, entry in zip(artifacts, ordered):
        count = int(entry['graph_count'])
        indices = wanted[(wanted >= start) & (wanted < start + count)]
        if len(indices):
            if artifact.path.suffix == '.pt' or artifact.path.name.endswith('.pt.gz'):
                graphs = _torch_load_trusted(artifact.path)
            else:
                with artifact.path.open('rb') as stream:
                    graphs = pickle.load(stream)
            if not isinstance(graphs, list) or len(graphs) != count:
                raise ValueError(f'Unexpected shard structure/count: {artifact.path}')
            for index in indices:
                index = int(index)
                graph = graphs[index - start]
                expected = identities[index]
                for field in columns:
                    actual = scalar(getattr(graph, field))
                    if actual != expected[field]:
                        raise ValueError(f'Graph/parquet {field} mismatch at {split}:{index}: {actual!r} != {expected[field]!r}')
                graph.context_index = index
                selected[index] = graph
            loaded += 1
            digest = sha256_file(artifact.path)
            if digest != entry['sha256']:
                raise ValueError(f'Shard checksum mismatch: {artifact.path}')
            checksums.append({'path': str(artifact.path.relative_to(root)), 'sha256': digest})
            del graphs
            if loaded % 25 == 0:
                print(json.dumps({'stage': 'load_sample', 'split': split, 'loaded_shards': loaded,
                                  'selected_graphs_loaded': len(selected)}), flush=True)
        start += count
    if start != len(families) or set(selected) != set(chosen):
        raise ValueError('Incomplete graph sample')
    rows = [{'split': split, 'split_row_index': i, **identities[i],
             'gold_edit_slots': selected[i].y.reshape(-1).tolist()} for i in chosen]
    return [selected[i] for i in chosen], rows, {
        'split': split, 'source_parquet': str(parquet.relative_to(root)),
        'parquet_sha256': sha256_file(parquet), 'graph_manifest_sha256': sha256_file(manifest_path),
        'population_rows': len(families), 'population_family_counts': population,
        'sample_rows': len(chosen), 'sample_family_counts': dict(Counter(row['constraint_type'] for row in rows)),
        'loaded_shards': checksums,
    }

