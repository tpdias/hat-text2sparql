"""Lark CFG grammar (v2) for QALD-style DBpedia SPARQL 1.1 queries (used with Outlines + llguidance)."""
from __future__ import annotations

# v2 fixes discovered via dev error analysis:
# 1. Support aggregate_expr (including COUNT(DISTINCT ?x)) inside primary_expr / HAVING.
# 2. Support LIMIT and OFFSET in either order (e.g., OFFSET 0 LIMIT 1).
# 3. Support ^^datatype on both single-quoted and double-quoted string literals.
# 4. Separate CAST_FN (xsd:integer/double/float/decimal/date/dateTime) from PREFIXED_NAME
#    to eliminate lexer conflicts on xsd:* casts.
# 5. Bound NUMBER / INT digit lengths to prevent runaway digit loops.
# 6. Allow periods inside names (dbr:John_F._Kennedy). This is a grammar rule and not part of the PREFIXED_NAME regex:
#    the lexer never backtracks, so in the regex it would forbid a period right after a name ("a dbo:Film. ?x ...").
SPARQL_GRAMMAR = r"""
start: select_query | ask_query

select_query: "SELECT" WS ("DISTINCT" WS)? select_clause WS "WHERE" WS group_graph_pattern solution_modifier
ask_query: "ASK" WS ("WHERE" WS)? group_graph_pattern

select_clause: "*"
             | select_item (WS select_item)*

select_item: VAR
           | "(" WS? aggregate_expr WS "AS" WS VAR WS? ")"
           | "(" WS? expr WS "AS" WS VAR WS? ")"
           | aggregate_expr

aggregate_expr: AGG_FN "(" WS? ("DISTINCT" WS)? (VAR | "*" | expr) WS? ")"

group_graph_pattern: "{" WS? graph_pattern_body? WS? "}"

graph_pattern_body: pattern_element (WS? "."? WS? pattern_element)* (WS? ".")?

pattern_element: triples_block
               | optional_pattern
               | union_pattern
               | filter_clause
               | minus_pattern
               | values_clause

triples_block: subj_term WS prop_list

subj_term: VAR | prefixed_name | IRI_REF
prop_list: pred_obj (WS? ";" WS? pred_obj)* (WS? ";")?
pred_obj: verb WS obj_list
verb: "a" | prefixed_name | IRI_REF | VAR
obj_list: term (WS? "," WS? term)*

optional_pattern: "OPTIONAL" WS? group_graph_pattern
minus_pattern: "MINUS" WS? group_graph_pattern
union_pattern: group_graph_pattern (WS? "UNION" WS? group_graph_pattern)+
values_clause: "VALUES" WS VAR WS? "{" WS? term (WS term)* WS? "}"

filter_clause: "FILTER" WS? ("(" WS? expr WS? ")" | "NOT" WS "EXISTS" WS? group_graph_pattern | "EXISTS" WS? group_graph_pattern)

expr: or_expr
or_expr: and_expr (WS? "||" WS? and_expr)*
and_expr: rel_expr (WS? "&&" WS? rel_expr)*
rel_expr: add_expr (WS? (COMP_OP WS? add_expr | ("NOT" WS)? "IN" WS? "(" WS? expr (WS? "," WS? expr)* WS? ")"))?
add_expr: mul_expr (WS? ("+" | "-") WS? mul_expr)*
mul_expr: unary_expr (WS? ("*" | "/") WS? unary_expr)*
unary_expr: "!" WS? primary_expr | primary_expr

primary_expr: "(" WS? expr WS? ")"
            | aggregate_expr
            | func_call
            | term

func_call: (FUNC_NAME | CAST_FN) "(" WS? (expr (WS? "," WS? expr)*)? WS? ")"

solution_modifier: (WS group_clause)? (WS having_clause)? (WS order_clause)? limit_offset_clause?

group_clause: "GROUP BY" WS VAR (WS VAR)*
having_clause: "HAVING" WS? "(" WS? expr WS? ")"
order_clause: "ORDER BY" WS order_cond (WS order_cond)*
order_cond: ("ASC" | "DESC") WS? "(" WS? expr WS? ")" | VAR

limit_offset_clause: WS limit_clause (WS offset_clause)?
                   | WS offset_clause (WS limit_clause)?
limit_clause: "LIMIT" WS INT
offset_clause: "OFFSET" WS INT

term: VAR | prefixed_name | IRI_REF | STRING_LITERAL | NUMBER | BOOL

prefixed_name: PREFIXED_NAME ("." NAME_PART)*

VAR: /\?[A-Za-z_][A-Za-z0-9_]*/
PREFIXED_NAME: /(dbo|dbr|dbp|rdf|rdfs|dct|dbc|foaf|yago|owl|skos|geo):[A-Za-z0-9_'\-\(\),]+/
NAME_PART: /[A-Za-z0-9_'\-\(\),]+/
IRI_REF: /<https?:\/\/[^>\s]+>/
STRING_LITERAL: /"([^"\\]|\\.)*"(@[a-zA-Z]+(-[a-zA-Z0-9]+)?|\^\^(xsd:[A-Za-z0-9_]+|<[^>]+>))?/
              | /'([^'\\]|\\.)*'(@[a-zA-Z]+(-[a-zA-Z0-9]+)?|\^\^(xsd:[A-Za-z0-9_]+|<[^>]+>))?/
NUMBER: /-?[0-9]{1,12}(\.[0-9]{1,6})?/
INT: /[0-9]{1,6}/
BOOL: "true" | "false"
COMP_OP: "!=" | "<=" | ">=" | "=" | "<" | ">"
AGG_FN: "COUNT" | "SUM" | "AVG" | "MIN" | "MAX"
CAST_FN: /xsd:(integer|double|float|decimal|date|dateTime|string)/
FUNC_NAME: "LANG" | "lang" | "LANGMATCHES" | "langMatches"
         | "STR" | "str" | "LCASE" | "lcase" | "UCASE" | "ucase"
         | "REGEX" | "regex" | "CONTAINS" | "contains" | "STRSTARTS" | "strstarts"
         | "YEAR" | "year" | "MONTH" | "month" | "DAY" | "day" | "NOW" | "now"
         | "STRLEN" | "strlen" | "SUBSTR" | "substr" | "BOUND" | "bound"
WS: /[ \t\n]+/
"""
