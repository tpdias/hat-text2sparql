"""Pick the model backend: `cuda` (NVIDIA GPU / Colab, `llm.py`) or `mlx` (Apple-silicon Mac, `llm_mlx.py`).

The two backends quantize the same model differently (NF4 vs MLX 4-bit), so their outputs can differ.
Only compare runs made with the same backend.
"""
from __future__ import annotations

import platform

BACKENDS = ("cuda", "mlx")


def default_backend() -> str:
    return "mlx" if (platform.system(), platform.machine()) == ("Darwin", "arm64") else "cuda"


def load_llm(backend: str, constrained: bool = False, max_new_tokens: int = 256, model_name: str | None = None):
    """Return an object with `generate(messages) -> str`."""
    kwargs = {"constrained": constrained, "max_new_tokens": max_new_tokens}
    if backend == "mlx":
        from .llm_mlx import DEFAULT_MLX_MODEL, QwenMLXLLM
        return QwenMLXLLM(model_name or DEFAULT_MLX_MODEL, **kwargs)
    from .llm import DEFAULT_MODEL, QwenBaselineLLM
    return QwenBaselineLLM(model_name or DEFAULT_MODEL, **kwargs)
