"""Local 4-bit Qwen3-4B-Instruct wrapper with optional Outlines CFG constrained decoding."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


class QwenBaselineLLM:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        constrained: bool = False,
        max_new_tokens: int = 256,
    ) -> None:
        self.model_name = model_name
        self.constrained = constrained
        self.max_new_tokens = max_new_tokens

        quantization_config = BitsAndBytesConfig(
            load_in_8bit=False,
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_quant_type="nf4",
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.tokenizer.use_default_system_prompt = False
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.llm = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map={"": 0},
        )
        self.llm.eval()

        self._outlines_model = None
        self._cfg_type = None
        if constrained:
            import outlines
            from outlines.types import CFG
            from .grammar import SPARQL_GRAMMAR

            self._outlines_model = outlines.from_transformers(self.llm, self.tokenizer)
            self._cfg_type = CFG(SPARQL_GRAMMAR)

    def format_prompt(self, messages: list[dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    @torch.no_grad()
    def generate(self, messages: list[dict[str, str]]) -> str:
        formatted = self.format_prompt(messages)
        if self.constrained:
            assert self._outlines_model is not None and self._cfg_type is not None
            return str(
                self._outlines_model(
                    formatted,
                    output_type=self._cfg_type,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )
            )

        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.llm.device)
        output_ids = self.llm.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        gen_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True)
