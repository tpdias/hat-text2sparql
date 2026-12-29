"""Qwen3-4B-Instruct on an Apple-silicon Mac (4-bit, MLX), with optional grammar-constrained decoding.

Same interface as `llm.QwenBaselineLLM`. The constrained mode uses llguidance directly with the same grammar:
it is the engine behind Outlines in `llm.py`, and Outlines itself does not support Python 3.14.

Convert the model once (downloads about 8 GB, writes 2.3 GB):
    python -m mlx_lm convert --hf-path Qwen/Qwen3-4B-Instruct-2507 --mlx-path results/cache/models/qwen3-4b-4bit -q --q-bits 4
"""
from __future__ import annotations

import os
from pathlib import Path

from ..data import ROOT

DEFAULT_MLX_MODEL = Path(os.environ.get("HAT_MLX_MODEL", ROOT / "results" / "cache" / "models" / "qwen3-4b-4bit"))


class GrammarProcessor:
    """Logits processor that only allows tokens keeping the output inside the SPARQL grammar."""

    def __init__(self, ll_tokenizer, grammar: str) -> None:
        from llguidance import LLMatcher
        from llguidance.numpy import allocate_token_bitmask

        self.matcher = LLMatcher(ll_tokenizer, grammar)
        if self.matcher.is_error():
            raise ValueError(f"invalid grammar: {self.matcher.get_error()}")
        self.mask = allocate_token_bitmask(1, ll_tokenizer.vocab_size)
        self.started = False

    def __call__(self, tokens, logits):
        from llguidance.mlx import apply_token_bitmask
        from llguidance.numpy import fill_next_token_bitmask

        if self.started:  # on the first call `tokens` is still the prompt
            self.matcher.consume_token(tokens[-1].item())
        self.started = True
        fill_next_token_bitmask(self.matcher, self.mask, 0)
        if self.matcher.is_error():
            raise RuntimeError(f"constrained decoding failed: {self.matcher.get_error()}")
        return apply_token_bitmask(logits, self.mask)


class QwenMLXLLM:
    def __init__(self, model_path: Path | str = DEFAULT_MLX_MODEL, constrained: bool = False,
                 max_new_tokens: int = 256) -> None:
        from mlx_lm import load

        if not Path(model_path).exists():
            raise SystemExit(f"MLX model not found: {model_path}\nConvert it first, see src/baseline/llm_mlx.py")
        self.constrained, self.max_new_tokens = constrained, max_new_tokens
        self.model, self.tokenizer = load(str(model_path))
        self._ll_tokenizer = self._grammar = None
        if constrained:
            from llguidance import LLMatcher
            from llguidance.hf import from_tokenizer
            from .grammar import SPARQL_GRAMMAR

            # the model's output layer is larger than the tokenizer's vocabulary
            n_vocab = self.model.args.vocab_size
            self._ll_tokenizer = from_tokenizer(self.tokenizer._tokenizer, n_vocab=n_vocab)
            self._grammar = LLMatcher.grammar_from_lark(SPARQL_GRAMMAR)

    def generate(self, messages: list[dict[str, str]]) -> str:
        """Greedy answer to one chat prompt."""
        from mlx_lm import generate

        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        processors = [GrammarProcessor(self._ll_tokenizer, self._grammar)] if self.constrained else None
        return generate(self.model, self.tokenizer, prompt, max_tokens=self.max_new_tokens,
                        logits_processors=processors)
