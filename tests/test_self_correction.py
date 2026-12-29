"""Offline tests of the self-correction loop (fake endpoint and fake model)."""
import pytest

from src.endpoint import EndpointError
from src.self_correction import find_problem, finished, self_correct


def select(*values):
    return {"head": {"vars": ["x"]}, "results": {"bindings": [{"x": {"type": "literal", "value": v}} for v in values]}}


class FakeClient:
    """Answers each query from a dict; an exception is raised instead of returned."""

    def __init__(self, answers):
        self.answers = answers

    def query(self, q):
        out = self.answers[q]
        if isinstance(out, Exception):
            raise out
        return out


def run(answers, replies, question="Who developed Skype?", first="SELECT 0", retries=3):
    replies, seen = iter(replies), []

    def generate(messages):
        seen.append(messages[-1]["content"])
        return next(replies)

    row = self_correct(question, [{"role": "user", "content": "Q"}], {"query": first, "raw_output": first},
                       generate, FakeClient(answers), retries)
    return row, seen


def test_plausible_answer_is_not_retried():
    row, seen = run({"SELECT 0": select("a")}, [])
    assert row["query"] == "SELECT 0" and not seen and row["model_calls"] == 1 and not row["fixed"]


def test_empty_result_is_fixed():
    row, seen = run({"SELECT 0": select(), "SELECT 1": select("a")}, ["SELECT 1"])
    assert row["query"] == "SELECT 1" and row["fixed"] and row["trigger"] == "empty" and "no results" in seen[0]


def test_first_query_is_kept_when_nothing_works():
    row, _ = run({"SELECT 0": select(), "SELECT 1": select(), "SELECT 2": select()}, ["SELECT 1", "SELECT 2"], retries=2)
    assert row["query"] == "SELECT 0" and not row["fixed"] and row["model_calls"] == 3


def test_rejected_query_shows_the_error():
    error = EndpointError("HTTP 400: Virtuoso 37000 syntax error SPARQL query: SELECT 0", permanent=True)
    row, seen = run({"SELECT 0": error, "SELECT 1": select("a")}, ["SELECT 1"])
    assert row["trigger"] == "rejected" and "syntax error" in seen[0] and "SELECT 0" not in seen[0]


def test_server_failure_is_not_a_reason_to_retry_or_accept():
    row, seen = run({"SELECT 0": EndpointError("timeout")}, [])
    assert not seen and row["query"] == "SELECT 0"
    row, _ = run({"SELECT 0": select(), "SELECT 1": EndpointError("timeout")}, ["SELECT 1"])
    assert row["query"] == "SELECT 0" and not row["fixed"]
    assert finished({1: row}) == {}  # done again on the next run


@pytest.mark.parametrize("question, answers, kind", [
    ("Is Berlin a city?", True, None),
    ("Is Berlin a city?", {("a",)}, "wrong_form"),
    ("Who wrote Dracula?", False, "wrong_form"),
    ("How many moons does Mars have?", {("0",)}, "count_zero"),
    ("How many moons does Mars have?", {("2",)}, None),
    ("How many moons does Mars have?", {("http://dbpedia.org/resource/Phobos",)}, "wrong_form"),
])
def test_form_checks(question, answers, kind):
    problem = find_problem(question, answers, "", False)
    assert (problem and problem[0]) == kind
