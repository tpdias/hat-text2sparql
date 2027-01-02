"""The SPARQL grammar accepts what the model must be able to write (skipped without llguidance)."""
import pytest

llguidance = pytest.importorskip("llguidance")

from src.baseline.grammar import SPARQL_GRAMMAR  # noqa: E402


@pytest.fixture(scope="module")
def accepts():
    # one token per byte: tests the grammar without loading a model
    tokenizer = llguidance.LLTokenizer("byte")
    grammar = llguidance.LLMatcher.grammar_from_lark(SPARQL_GRAMMAR)

    def check(query: str) -> bool:
        tokens = list(query.encode())
        matcher = llguidance.LLMatcher(tokenizer, grammar)
        return matcher.validate_tokens(tokens) == len(tokens)
    return check


@pytest.mark.parametrize("name", ["dbr:Skype", "dbr:John_F._Kennedy", "dbr:J._K._Rowling", "dbr:Will.i.am"])
def test_names(accepts, name):
    assert accepts(f"SELECT ?x WHERE {{ {name} dbo:birthPlace ?x }}")


@pytest.mark.parametrize("body", ["?x a dbo:Film. ?x dbo:director dbr:Tim_Burton.", "?x a dbo:Film . ?x dbo:budget ?b ."])
def test_period_still_ends_a_triple(accepts, body):
    assert accepts(f"SELECT ?x WHERE {{ {body} }}")


def test_rejects_prose(accepts):
    assert not accepts("Sure! Here is the query")
