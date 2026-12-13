"""Offline tests for src/scoring.py and src/build_reference.classify.  Run: python -m pytest -q"""
from src.build_reference import classify
from src.scoring import aggregate, from_json, score, to_json

A, B, C = ("http://dbpedia.org/resource/A",), ("http://dbpedia.org/resource/B",), ("http://dbpedia.org/resource/C",)


def test_perfect_and_partial():
    assert score({A, B}, {A, B}) == (1.0, 1.0, 1.0)
    p, r, f1 = score({A, B}, {A, C})
    assert (p, r) == (0.5, 0.5) and abs(f1 - 0.5) < 1e-9


def test_failures_score_zero():
    assert score({A}, None) == (0.0, 0.0, 0.0)       # missing prediction / query error
    assert score({A}, set()) == (0.0, 0.0, 0.0)      # empty result
    assert score({A}, True) == (0.0, 0.0, 0.0)       # type mismatch
    assert score(True, {A}) == (0.0, 0.0, 0.0)


def test_ask():
    assert score(True, True) == (1.0, 1.0, 1.0)
    assert score(False, True) == (0.0, 0.0, 0.0)


def test_extra_columns_not_penalised():
    pred = {(A[0], "label A"), (B[0], "label B")}
    assert score({A, B}, pred) == (1.0, 1.0, 1.0)


def test_aggregate_qald_f1():
    agg = aggregate([(1.0, 1.0, 1.0), (0.0, 0.0, 0.0)])
    assert agg["precision"] == 0.5 and agg["qald_f1"] == 0.5 and agg["exact"] == 0.5


def test_json_roundtrip():
    assert from_json(to_json({A, B})) == {A, B}
    assert from_json(to_json(False)) is False


def test_classify():
    select = "SELECT ?x WHERE { ?x a ?y }"
    count = "SELECT (COUNT(?x) AS ?c) WHERE { ?x a ?y }"
    assert classify({A}, {A}, select) == ("usable", "")
    assert classify(set(), {A}, select) == ("broken", "empty")
    assert classify(None, {A}, select) == ("broken", "error")
    assert classify({("0",)}, {("12",)}, count) == ("broken", "count_zero")
    assert classify(False, True, "ASK { ?x a ?y }") == ("needs_review", "ask_flipped")
    assert classify(True, True, "ASK { ?x a ?y }") == ("usable", "")


def test_repair_syntax():
    from src.build_reference import repair_syntax
    q = 'SELECT DISTINCT ?uri WHERE { ?uri a <http://x/Film> { ?uri <http://x/p> "a"@en } UNION { ?uri dbo:q ?y } }'
    assert repair_syntax(q) == ('SELECT DISTINCT ?uri WHERE { ?uri a <http://x/Film> . { ?uri <http://x/p> "a"@en } '
                                'UNION { ?uri dbo:q ?y } }')
    ok = "SELECT ?x WHERE { ?x a dbo:Film . { ?x dbo:p ?y } UNION { ?x dbo:q ?y } }"
    assert repair_syntax(ok) == ok
