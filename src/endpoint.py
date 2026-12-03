"""Polite, cached SPARQL client for the public DBpedia endpoint.

* disk cache keyed on (endpoint, query) -> each distinct query hits the server once
* minimum interval between live requests (rate limiting)
* retries with exponential backoff on timeouts / 429 / 5xx
* persistent errors (e.g. HTTP 400 bad query) are cached as well, so they are
  not re-sent; transient failures (timeouts, 5xx after retries) are NOT cached.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import requests

DBPEDIA = "https://dbpedia.org/sparql"
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "results" / "cache" / "endpoint"
USER_AGENT = "sparky-text2sparql/0.1 (university course project)"


class EndpointError(RuntimeError):
    """Raised when the endpoint cannot return a result for a query."""

    def __init__(self, message: str, permanent: bool = False):
        super().__init__(message)
        self.permanent = permanent


class SparqlClient:
    def __init__(self, endpoint: str = DBPEDIA, cache_dir: Path = DEFAULT_CACHE,
                 timeout: float = 60.0, max_retries: int = 4,
                 min_interval: float = 1.0, backoff: float = 3.0) -> None:
        self.endpoint, self.timeout = endpoint, timeout
        self.max_retries, self.min_interval, self.backoff = max_retries, min_interval, backoff
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last = 0.0
        self._session = requests.Session()
        self._session.headers.update({"Accept": "application/sparql-results+json",
                                      "User-Agent": USER_AGENT})
        self.live_requests = 0
        self.cache_hits = 0

    # -- cache -----------------------------------------------------------
    def _path(self, query: str) -> Path:
        h = hashlib.sha256(f"{self.endpoint}\n{query.strip()}".encode()).hexdigest()
        return self.cache_dir / f"{h}.json"

    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    # -- public API ------------------------------------------------------
    def query(self, query: str) -> dict[str, Any]:
        """Run `query`; return SPARQL-JSON (`results.bindings` or `boolean`).

        Raises EndpointError on failure (permanent failures are cached).
        """
        path = self._path(query)
        if path.exists():
            self.cache_hits += 1
            cached = json.loads(path.read_text(encoding="utf-8"))
            if "error" in cached:
                raise EndpointError(cached["error"], permanent=True)
            return cached["response"]

        last_err = "unknown"
        for attempt in range(self.max_retries + 1):
            self._throttle()
            self.live_requests += 1
            try:
                r = self._session.get(self.endpoint, params={"query": query},
                                      timeout=self.timeout)
            except requests.RequestException as e:  # timeout, connection reset...
                last_err = f"{type(e).__name__}: {e}"
            else:
                if r.status_code == 200:
                    try:
                        resp = r.json()
                    except ValueError:
                        last_err = "invalid JSON in 200 response"
                    else:
                        self._write(path, {"query": query, "response": resp})
                        return resp
                elif r.status_code in (400, 404):  # malformed query: will never succeed
                    msg = f"HTTP {r.status_code}: {r.text[:300]}"
                    self._write(path, {"query": query, "error": msg})
                    raise EndpointError(msg, permanent=True)
                else:
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    if r.status_code == 429 and "Retry-After" in r.headers:
                        time.sleep(min(float(r.headers["Retry-After"]), 60))
            time.sleep(self.backoff * (2 ** attempt))
        raise EndpointError(f"gave up after {self.max_retries + 1} attempts: {last_err}")

    @staticmethod
    def _write(path: Path, obj: dict[str, Any]) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


def normalise_result(resp: dict[str, Any]) -> set[tuple[str, ...]] | bool:
    """SPARQL-JSON response -> bool (ASK) or set of value tuples (SELECT)."""
    from .data import gold_answer_set
    out = gold_answer_set(resp)
    return out if out is not None else set()
