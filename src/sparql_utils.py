"""Lightweight SPARQL analysis: triple patterns, vocabulary, question category.

Not a full SPARQL parser; a tokenizer + statement splitter that is accurate on
the (simple) QALD-style queries used here.
"""
from __future__ import annotations

import re
from collections import Counter

PREFIXES = {
    "http://dbpedia.org/ontology/": "dbo:", "http://dbpedia.org/resource/": "dbr:",
    "http://dbpedia.org/property/": "dbp:", "http://www.w3.org/1999/02/22-rdf-syntax-ns#": "rdf:",
    "http://www.w3.org/2000/01/rdf-schema#": "rdfs:", "http://purl.org/dc/terms/": "dct:",
    "http://xmlns.com/foaf/0.1/": "foaf:", "http://www.w3.org/2002/07/owl#": "owl:",
    "http://dbpedia.org/class/yago/": "yago:", "http://www.w3.org/2004/02/skos/core#": "skos:",
    "http://www.w3.org/2003/01/geo/wgs84_pos#": "geo:", "http://dbpedia.org/resource/Category:": "dbc:",
}
ALIASES = {"res:": "dbr:", "onto:": "dbo:", "prop:": "dbp:", "dbpedia2:": "dbp:", "db:": "dbr:"}

_PREFIX_DECL = re.compile(r"(?im)^\s*PREFIX\s+(\w*:)\s*<([^>]*)>")
_TOKEN = re.compile(r"""
    <[^>\s]*> |
    "(?:[^"\\]|\\.)*"(?:@[A-Za-z-]+|\^\^(?:<[^>]*>|[\w-]*:[\w-]+))? |
    '(?:[^'\\]|\\.)*'(?:@[A-Za-z-]+)? |
    [?$]\w+ |
    [\w-]*:(?:[^\s{}<>;,"]|,(?=\S))* |
    [{}().;,] |
    [^\s{}().;,<>"'?$]+
""", re.X)


def _strip(query: str) -> tuple[str, dict[str, str]]:
    """Remove comments and PREFIX declarations; return (body, declared prefixes)."""
    decl = {m.group(1): m.group(2) for m in _PREFIX_DECL.finditer(query)}
    body = _PREFIX_DECL.sub(" ", re.sub(r"(?m)^\s*#.*$", "", query))
    body = re.sub(r"(?i)\bPREFIX\s+\w*:\s*<[^>]*>", " ", body)  # one-line queries
    return body, decl


def normalise_term(term: str, decl: dict[str, str]) -> str:
    """Map IRIs / prefixed names to canonical prefixes (res: -> dbr:, <http://dbpedia.org/ontology/x> -> dbo:x)."""
    if term.startswith("<") and term.endswith(">"):
        iri = term[1:-1]
        for ns in sorted(PREFIXES, key=len, reverse=True):
            if iri.startswith(ns):
                return PREFIXES[ns] + iri[len(ns):]
        return term
    if ":" in term and not term.startswith(('"', "'", "?", "$")):
        pfx, local = term.split(":", 1)
        pfx += ":"
        if pfx in ALIASES:
            pfx = ALIASES[pfx]
        elif pfx in decl and pfx not in PREFIXES.values():
            return normalise_term(f"<{decl[pfx]}{local}>", decl)
        return pfx + local
    return term


def _skip_balanced(tokens: list[str], i: int) -> int:
    """tokens[i] == '(' -> index after matching ')'."""
    depth = 0
    while i < len(tokens):
        depth += tokens[i] == "("
        depth -= tokens[i] == ")"
        i += 1
        if depth == 0:
            break
    return i


def parse_triples(query: str) -> list[tuple[str, str, str]]:
    """Extract (s, p, o) triple patterns from the WHERE clause (normalised terms)."""
    body, decl = _strip(query)
    m = re.search(r"(?i)\bWHERE\b|\{", body)
    body = body[m.start():] if m else body
    tokens: list[str] = []
    for t in _TOKEN.findall(body):
        if t.endswith(".") and len(t) > 1 and not t.startswith(('"', "'", "<")):
            tokens += [t[:-1], "."]  # 'res:Foo.' -> 'res:Foo' '.'
        else:
            tokens.append(t)
    triples: list[tuple[str, str, str]] = []
    stmt: list[str] = []

    def flush() -> None:
        terms = [normalise_term(t, decl) for t in stmt]
        stmt.clear()
        if len(terms) < 3:
            return
        subj, rest = terms[0], terms[1:]
        pred = None
        j = 0
        while j < len(rest):
            if pred is None:
                pred = "rdf:type" if rest[j] == "a" else rest[j]
                j += 1
                continue
            triples.append((subj, pred, rest[j]))
            j += 1
            if j < len(rest):
                if rest[j] == ";":
                    pred = None
                    j += 1
                elif rest[j] == ",":
                    j += 1

    i = 0
    while i < len(tokens):
        t = tokens[i]
        up = t.upper()
        if up in {"FILTER", "BIND", "HAVING", "VALUES"}:
            j = i + 1
            while j < len(tokens) and j < i + 4 and tokens[j] not in ("(", "{", "}"):
                j += 1  # FILTER regex(...) / FILTER NOT EXISTS {...}
            if j < len(tokens) and tokens[j] == "(":
                i = _skip_balanced(tokens, j)
            else:
                i += 1
        elif up in {"OPTIONAL", "UNION", "MINUS", "WHERE", "SELECT", "DISTINCT", "GRAPH", "SERVICE", "NOT", "EXISTS"} or t in "{}":
            flush()
            i += 1
        elif t == "." :
            flush()
            i += 1
        elif up in {"GROUP", "ORDER", "LIMIT", "OFFSET"}:
            flush()
            break
        else:
            stmt.append(t)
            i += 1
    flush()
    return triples


def is_var(term: str) -> bool:
    return term[:1] in "?$"


def vocabulary(query: str) -> dict[str, list[str]]:
    """Properties, classes and entities used in a query (normalised prefixes)."""
    props, classes, entities = [], [], []
    for s, p, o in parse_triples(query):
        if not is_var(p):
            props.append(p)
        if p == "rdf:type" and not is_var(o):
            classes.append(o)
        for t in (s, o):
            if t.startswith("dbr:"):
                entities.append(t)
        if p != "rdf:type" and o.startswith(("dbo:", "yago:")):  # class-valued objects, rare
            classes.append(o)
    return {"properties": props, "classes": classes, "entities": entities}


FEATURES = {
    "ask": r"(?i)^\s*(PREFIX[^\n]*\n\s*)*ASK\b|\bASK\s*(WHERE)?\s*\{",
    "count": r"(?i)\bCOUNT\s*\(",
    "aggregate_fn": r"(?i)\b(SUM|AVG|MIN|MAX)\s*\(",
    "group_by": r"(?i)\bGROUP\s+BY\b",
    "having": r"(?i)\bHAVING\b",
    "order_by": r"(?i)\bORDER\s+BY\b",
    "limit": r"(?i)\bLIMIT\b",
    "filter": r"(?i)\bFILTER\b",
    "filter_compare": r"(?i)\bFILTER\s*\([^{}]*?(?<![-=!<])[<>]",
    "union": r"(?i)\bUNION\b",
    "optional": r"(?i)\bOPTIONAL\b",
    "regex": r"(?i)\b(REGEX|CONTAINS)\s*\(",
    "not_exists": r"(?i)\bNOT\s+EXISTS\b|\bMINUS\b",
}
CATEGORIES = ["simple_fact", "multi_hop", "count", "superlative_comparison", "ask", "aggregation", "other"]


def features(query: str) -> dict[str, bool]:
    body, _ = _strip(query)
    body = re.sub(r"<[^>\s]*>", "<iri>", body)  # IRIs must not look like comparison operators
    return {k: bool(re.search(p, body)) for k, p in FEATURES.items()}


def is_chain(triples: list[tuple[str, str, str]]) -> bool:
    """True if some variable is the object of one non-typing triple and the subject of another."""
    core = [t for t in triples if t[1] != "rdf:type"]
    objs = {o for _, _, o in core if is_var(o)}
    return any(s in objs for s, _, _ in core)


def categorise(query: str) -> str:
    """Single label by priority:
    ask > superlative/comparison (ORDER BY/LIMIT/MIN/MAX) > aggregation (GROUP BY/HAVING/SUM/AVG)
    > count > superlative/comparison (FILTER <,>) > other (UNION/OPTIONAL/REGEX/NOT EXISTS)
    > multi_hop (>=2 non-typing triple patterns) > simple_fact.
    `multi_hop` means a multi-pattern join (chain *or* star); use `is_chain` to separate them.
    """
    f = features(query)
    triples = parse_triples(query)
    core = [t for t in triples if t[1] != "rdf:type"]
    if f["ask"]:
        return "ask"
    if re.search(r"(?i)\b(MIN|MAX)\s*\(", query) or f["order_by"] or f["limit"]:
        return "superlative_comparison"
    if f["group_by"] or f["having"] or re.search(r"(?i)\b(SUM|AVG)\s*\(", query):
        return "aggregation"
    if f["count"]:
        return "count"
    if f["filter_compare"]:
        return "superlative_comparison"
    if f["union"] or f["optional"] or f["regex"] or f["not_exists"] or not triples:
        return "other"
    return "multi_hop" if len(core) >= 2 else "simple_fact"


def n_triples(query: str) -> int:
    return len(parse_triples(query))


def top(counter_items: list[str], n: int = 20) -> list[tuple[str, int]]:
    return Counter(counter_items).most_common(n)
