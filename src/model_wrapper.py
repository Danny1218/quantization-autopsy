from __future__ import annotations

from pathlib import Path

import numpy as np

from src import config


class QuantModel:
    def __init__(
        self,
        gguf_path: str | Path,
        ctx_size: int = config.CTX_SIZE,
        n_gpu_layers: int = config.DEFAULT_N_GPU_LAYERS,
        logits_all: bool = True,
    ) -> None:
        from llama_cpp import Llama

        self.gguf_path = Path(gguf_path)
        self.llm = Llama(
            model_path=str(self.gguf_path),
            n_ctx=ctx_size,
            n_gpu_layers=n_gpu_layers,
            seed=config.SEED,
            logits_all=logits_all,
            verbose=False,
        )

    def generate(self, prompt: str, max_tokens: int) -> str:
        out = self.llm.create_completion(
            prompt,
            max_tokens=max_tokens,
            temperature=0.0,
            seed=config.SEED,
        )
        return str(out["choices"][0]["text"])

    def choice_loglik(self, stem: str, continuation: str) -> tuple[float, int]:
        full = stem + continuation
        n_stem = len(self.llm.tokenize(stem.encode("utf-8"), add_bos=True))
        tokens = self.llm.tokenize(full.encode("utf-8"), add_bos=True)
        if len(tokens) <= n_stem:
            return 0.0, 1
        if len(tokens) > self.llm.n_ctx():
            raise ValueError(
                f"loglik item has {len(tokens)} tokens, exceeding n_ctx={self.llm.n_ctx()}"
            )

        self.llm.reset()
        self.llm.eval(tokens[:-1])
        token_logprobs = []
        for token_index in range(n_stem, len(tokens)):
            logits = self.llm.scores[token_index - 1]
            target = tokens[token_index]
            max_logit = float(np.max(logits))
            log_denom = max_logit + float(np.log(np.exp(logits - max_logit).sum()))
            token_logprobs.append(float(logits[target]) - log_denom)
        return sum(token_logprobs), max(len(token_logprobs), 1)

    def score_choices(self, stem: str, choices: list[str]) -> int:
        scores = []
        for choice in choices:
            total, n_tokens = self.choice_loglik(stem, choice)
            scores.append(total / n_tokens)
        return max(range(len(scores)), key=scores.__getitem__)
