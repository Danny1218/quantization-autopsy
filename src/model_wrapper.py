from __future__ import annotations

from pathlib import Path

from src import config


class QuantModel:
    def __init__(
        self,
        gguf_path: str | Path,
        ctx_size: int = config.CTX_SIZE,
        n_gpu_layers: int = config.DEFAULT_N_GPU_LAYERS,
    ) -> None:
        from llama_cpp import Llama

        self.gguf_path = Path(gguf_path)
        self.llm = Llama(
            model_path=str(self.gguf_path),
            n_ctx=ctx_size,
            n_gpu_layers=n_gpu_layers,
            seed=config.SEED,
            logits_all=True,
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
        out = self.llm.create_completion(
            full,
            max_tokens=0,
            echo=True,
            logprobs=1,
            temperature=0.0,
        )
        lp = out["choices"][0]["logprobs"]["token_logprobs"]
        cont_lps = [x for x in lp[n_stem:] if x is not None]
        return sum(cont_lps), max(len(cont_lps), 1)

    def score_choices(self, stem: str, choices: list[str]) -> int:
        scores = []
        for choice in choices:
            total, n_tokens = self.choice_loglik(stem, choice)
            scores.append(total / n_tokens)
        return max(range(len(scores)), key=scores.__getitem__)
