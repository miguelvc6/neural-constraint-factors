"""Check graph identity against row evidence without using the graph builder.

Every endpoint identity has one term node. Every predicate occurrence and
constraint factor has its own node, even when their features are equal.
"""
from __future__ import annotations

from collections import Counter


def audit_identity_graph(row, graph, encoder, registry, representation):
    triples = [(row["subject"], row["predicate"], row["object"])]
    witness = tuple(row[name] for name in ("other_subject", "other_predicate", "other_object"))
    if any(witness):
        assert all(witness), "Partial raw witness"
        triples.append(witness)
    a, _, b = witness
    owner = b if a and a == row["subject"] else a if b and b == row["object"] else a or b
    descriptions = [(row["subject"], "subject"), (row["object"], "object")]
    if owner:
        descriptions.append((owner, "other_entity"))
    seen = {}
    for subject, prefix in descriptions:
        predicates, objects = row[prefix + "_predicates"], row[prefix + "_objects"]
        assert len(predicates) == len(objects)
        pairs = list(zip(predicates, objects))
        if subject in seen:
            assert pairs == seen[subject]
        else:
            seen[subject] = pairs
            triples.extend((subject, predicate, value) for predicate, value in pairs)

    edges = graph.edge_index.t().tolist()
    types = graph.edge_type.tolist()
    features = graph.x.tolist()
    by_type = {kind: [edge for edge, tag in zip(edges, types) if tag == kind] for kind in range(10)}
    assert len(edges) == len(types) and set(types) <= set(range(10))
    terms, node_terms, occurrences = {}, {}, set()

    def term(semantic, node):
        assert semantic and node not in occurrences
        assert terms.setdefault(semantic, node) == node, "One term became several endpoint nodes"
        assert node_terms.setdefault(node, semantic) == semantic, "Distinct terms merged structurally"
        assert features[node] == encoder.feature_id(semantic)

    def occurrence(semantic, node):
        assert semantic and node not in node_terms and node not in occurrences
        occurrences.add(node)
        assert features[node] == encoder.feature_id(semantic)

    assert len(by_type[0]) == len(by_type[1]) == len(triples)
    for (s, p, o), (sn, pn), (pn_again, on) in zip(triples, by_type[0], by_type[1]):
        assert pn == pn_again
        term(s, sn)
        occurrence(p, pn)
        term(o, on)
    fact_predicates = set(occurrences)
    factors = row["factor_constraint_ids"] if representation == "factorized" else [row["constraint_id"]]
    assert graph.factor_constraint_ids.tolist() == factors
    assert factors[int(graph.primary_factor_index)] == row["constraint_id"]
    factor_nodes = graph.factor_node_index.tolist()
    assert len(factor_nodes) == len(set(factor_nodes)) == len(factors)
    parameter_triples = []
    for constraint, node in zip(factors, factor_nodes):
        key = encoder.decode(constraint)
        occurrence(encoder.encode("constraint_factor::" + key, add_new=False), node)
        definition = registry[key]
        ps, os = definition["param_predicates"], definition["param_objects"]
        assert len(ps) == len(os)
        parameter_triples.extend((node, encoder.encode(p, add_new=False), encoder.encode(o, add_new=False))
                                 for p, o in zip(ps, os))
    assert len(by_type[2]) == len(by_type[3]) == len(parameter_triples)
    for (factor, p, o), (fn, pn), (pn_again, on) in zip(parameter_triples, by_type[2], by_type[3]):
        assert factor == fn and pn == pn_again
        occurrence(p, pn)
        term(o, on)
    assert set(node_terms).isdisjoint(occurrences)
    assert set(node_terms) | occurrences == set(range(graph.num_nodes)), "Unaccounted or missing nodes"
    factor_set = set(factor_nodes)
    for forward, reverse, allowed in ((4, 7, fact_predicates), (5, 8, set(node_terms)), (6, 9, set(node_terms))):
        assert all(a in factor_set and b in allowed for a, b in by_type[forward])
        assert Counter(map(tuple, by_type[forward])) == Counter((b, a) for a, b in by_type[reverse])
        if representation == "eswc_passive":
            assert not by_type[forward]
    assert graph.y.tolist() == [[row[f"{action}_{role}"] for action in ("add", "del")
                                 for role in ("subject", "predicate", "object")]]
    paired_edges = list(zip(by_type[0], by_type[1])) + list(zip(by_type[2], by_type[3]))
    assert graph.edge_index_non_flattened.t().tolist() == [[left[0], right[1]] for left, right in paired_edges]
    assert graph.edge_attr_non_flattened.tolist() == [left[1] for left, right in paired_edges]
    assert graph.source_key == row["source_key"] and int(graph.source_index) == row["source_index"]
    return {"term_nodes": len(terms), "predicate_occurrences": len(occurrences) - len(factors),
            "factors": len(factors), "fact_triples": len(triples)}
