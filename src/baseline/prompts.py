"""Prompt templates, few-shot selection, leak-free category routing, and SPARQL post-processing."""
from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Any

from ..build_reference import repair_syntax

STANDARD_PREFIXES: dict[str, str] = {
    "dbo": "http://dbpedia.org/ontology/",
    "dbr": "http://dbpedia.org/resource/",
    "dbp": "http://dbpedia.org/property/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "dct": "http://purl.org/dc/terms/",
    "dbc": "http://dbpedia.org/resource/Category:",
    "foaf": "http://xmlns.com/foaf/0.1/",
    "yago": "http://dbpedia.org/class/yago/",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "geo": "http://www.w3.org/2003/01/geo/wgs84_pos#",
}

ALIAS_MAP: dict[str, str] = {
    "res:": "dbr:",
    "onto:": "dbo:",
    "prop:": "dbp:",
    "dbpedia2:": "dbp:",
    "db:": "dbr:",
}

PROMPT_PREFIX_LIST = (
    "dbo: <http://dbpedia.org/ontology/>, "
    "dbr: <http://dbpedia.org/resource/>, "
    "dbp: <http://dbpedia.org/property/>, "
    "rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>, "
    "rdfs: <http://www.w3.org/2000/01/rdf-schema#>, "
    "dct: <http://purl.org/dc/terms/>, "
    "dbc: <http://dbpedia.org/resource/Category:>, "
    "foaf: <http://xmlns.com/foaf/0.1/>, "
    "xsd: <http://www.w3.org/2001/XMLSchema#>"
)

SYSTEM_PROMPT = (
    "You are a Text-to-SPARQL translator for DBpedia.\n"
    "Translate the given English question into a single valid Virtuoso SPARQL 1.1 query.\n"
    f"Assume these standard prefixes are already declared: {PROMPT_PREFIX_LIST}.\n"
    "Rules:\n"
    "- Output ONLY the SPARQL query starting with SELECT or ASK (no PREFIX lines, no markdown, no explanation).\n"
    "- Entities/resources ALWAYS use dbr: with underscores (e.g., dbr:Denmark, dbr:William_Shatner, dbr:Apollo_14), never dbo: and never plain string literals when a DBpedia resource exists.\n"
    "- Ontology classes and properties use dbo: (e.g., dbo:Film, dbo:birthPlace) or dbp: for raw infobox properties; categories use dct:subject dbc:... .\n"
    "- Always put a dot '.' before any '{ ... } UNION { ... }' or 'OPTIONAL { ... }' group.\n"
    "- For yes/no questions use ASK WHERE { ... }; for 'how many' questions use SELECT (COUNT(DISTINCT ?uri) AS ?c) WHERE { ... }."
)

_PREFIX_LINE_RE = re.compile(r"(?i)\bPREFIX\s+\w*:\s*<[^>]*>\s*")
_IRI_RE = re.compile(r"<(https?://[^>\s]+)>")
_LEGACY_PFX_RE = re.compile(r"\b(res|onto|prop|dbpedia2|db):([^\s{}();,\.\"\']+)")
_USED_PFX_RE = re.compile(r"\b([a-zA-Z][\w-]*):(?![/\\])")


def normalize_demo_query(query: str) -> str:
    """Strip PREFIX declarations and normalize IRIs/aliases to canonical prefixes for concise demos."""
    q = _PREFIX_LINE_RE.sub("", query).strip()
    q = " ".join(q.split())

    # Replace full DBpedia IRIs with canonical prefixed names when local name is safe
    ns_sorted = sorted(STANDARD_PREFIXES.items(), key=lambda kv: len(kv[1]), reverse=True)

    def _replace_iri(m: re.Match[str]) -> str:
        iri = m.group(1)
        for pfx, ns in ns_sorted:
            if iri.startswith(ns):
                local = iri[len(ns):]
                # Keep full IRI if local name contains characters unsafe in prefixed names
                if local and re.fullmatch(r"[A-Za-z0-9_.\-]+", local) and not local.endswith("."):
                    return f"{pfx}:{local}"
        return m.group(0)

    q = _IRI_RE.sub(_replace_iri, q)
    q = _LEGACY_PFX_RE.sub(lambda m: ALIAS_MAP[m.group(1) + ":"] + m.group(2), q)
    return repair_syntax(q)


def predict_category(question: str) -> str:
    """Lightweight leak-free heuristic classifier predicting QALD-9 question category from English text."""
    q = question.strip().lower()
    if re.match(r"^(is|are|was|were|did|do|does|has|have|had|can|could|will|would)\b", q):
        return "ask"
    if re.match(r"^how many\b", q) or "number of" in q or "total number" in q:
        return "count"
    if re.search(
        r"\b(most|least|highest|lowest|tallest|shortest|longest|largest|smallest|biggest|"
        r"oldest|youngest|newest|latest|first|last|earliest|richest|poorest|deepest|widest|"
        r"heaviest|fastest|slowest|best|worst|top \d+|more than|less than|fewer than|"
        r"greater than|older than|younger than|higher than|lower than|longer than|shorter than|"
        r"at least|at most|over \d+|under \d+|before \d{4}|after \d{4})\b",
        q,
    ):
        return "superlative_comparison"
    if re.search(r"\b(average|sum of|total|combined)\b", q):
        return "aggregation"
    # Multi-hop cues: nested possessive or relative clause with multiple entity/relation hops
    if re.search(r"\b(whose|who was the .+ of|of the .+ of|in which .+ was)\b", q):
        return "multi_hop"
    return "simple_fact"


def split_train_dev(
    usable_train: list[dict[str, Any]], dev_size: int = 60, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified split of usable train records into (train_pool, dev) for leak-free tuning."""
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in usable_train:
        by_cat[r["category"]].append(r)

    total = len(usable_train)
    dev: list[dict[str, Any]] = []
    pool: list[dict[str, Any]] = []
    for cat in sorted(by_cat):
        items = list(by_cat[cat])
        rng.shuffle(items)
        # Keep at least 1 in train_pool if possible
        n_dev = round(len(items) * dev_size / total)
        n_dev = min(n_dev, max(0, len(items) - 1))
        dev.extend(items[:n_dev])
        pool.extend(items[n_dev:])
    dev.sort(key=lambda r: r["id"])
    pool.sort(key=lambda r: r["id"])
    return pool, dev


def select_examples(
    pool: list[dict[str, Any]],
    question: str,
    mode: str,
    k: int = 5,
    seed: int = 42,
    exclude_id: int | None = None,
) -> list[dict[str, Any]]:
    """Select k few-shot demonstrations from usable train pool."""
    if mode == "zeroshot" or k <= 0:
        return []
    candidates = [r for r in pool if r["id"] != exclude_id]
    rng = random.Random(seed)

    if mode == "fewshot_random":
        return rng.sample(candidates, min(k, len(candidates)))

    if mode == "fewshot_category":
        cat = predict_category(question)
        same_cat = [r for r in candidates if r["category"] == cat]
        chosen = rng.sample(same_cat, min(k, len(same_cat)))
        if len(chosen) < k:
            chosen_ids = {r["id"] for r in chosen}
            rest = [r for r in candidates if r["id"] not in chosen_ids]
            chosen.extend(rng.sample(rest, min(k - len(chosen), len(rest))))
        return chosen

    raise ValueError(f"Unknown mode: {mode!r}")


def build_messages(question: str, examples: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Format system prompt, few-shot demonstrations (using ref_query), and target question."""
    parts = []
    if examples:
        parts.append("Examples:")
        for ex in examples:
            demo_q = normalize_demo_query(ex["ref_query"])
            parts.append(f"Question: {ex['question']}\nSPARQL: {demo_q}")
        parts.append("")
    parts.append(f"Question: {question}\nSPARQL:")
    user_content = "\n".join(parts)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def ensure_prefixes(query: str) -> str:
    """Prepend missing PREFIX declarations for any standard prefix used in `query`."""
    declared = {m.group(1).rstrip(":").lower() for m in re.finditer(r"(?i)\bPREFIX\s+(\w+):", query)}
    # Remove string literals and <IRIs> before scanning for prefixes
    scrubbed = re.sub(r"<[^>]*>|\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'", " ", query)
    used = {m.group(1) for m in _USED_PFX_RE.finditer(scrubbed)}
    missing = [
        f"PREFIX {pfx}: <{STANDARD_PREFIXES[pfx]}>"
        for pfx in STANDARD_PREFIXES
        if pfx in used and pfx.lower() not in declared
    ]
    if not missing:
        return query
    return "\n".join(missing) + "\n" + query


def extract_sparql(raw_output: str) -> str:
    """Extract a clean, executable SPARQL query from raw LLM output."""
    text = raw_output.strip()
    if not text:
        return ""

    # 1. Strip Qwen3 <think>...</think> blocks if present
    text = re.sub(r"(?s)<think>.*?</think>", "", text).strip()

    # 2. Extract fenced code block if present
    fence = re.search(r"```(?:sparql)?\s*\n?(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    # 3. Strip leading "SPARQL:" label if echoed
    text = re.sub(r"(?i)^sparql\s*:\s*", "", text).strip()

    # 4. Find start of SPARQL query (PREFIX / SELECT / ASK)
    m = re.search(r"(?i)\b(PREFIX|SELECT|ASK)\b", text)
    if m:
        text = text[m.start():].strip()

    # 5. Cut off any trailing explanation after the query (e.g., blank line + prose)
    lines = text.splitlines()
    kept = []
    for line in lines:
        s = line.strip()
        if not s:
            if kept:
                break
            continue
        if kept and re.match(r"^(Note:|Explanation:|Question:|Answer:)", s, re.IGNORECASE):
            break
        kept.append(s)
    query = " ".join(kept).strip()
    if not query:
        return ""

    # 6. Normalize legacy aliases, repair Virtuoso missing dot, and prepend missing PREFIXes
    query = _LEGACY_PFX_RE.sub(lambda m: ALIAS_MAP[m.group(1) + ":"] + m.group(2), query)
    query = repair_syntax(query)
    query = ensure_prefixes(query)
    return query
