from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config


LOCAL_REGISTRY_PATH = config.MODELS_DIR / "model_registry.local.json"


@dataclass(frozen=True)
class ModelConfig:
    model_key: str
    display_name: str
    family: str
    size_label: str
    gguf_prefix: str
    models_dir: Path
    quant_levels: tuple[str, ...]
    notes: str


BUILTIN_MODELS: dict[str, ModelConfig] = {
    "qwen2_5_3b": ModelConfig(
        model_key="qwen2_5_3b",
        display_name="Qwen2.5 3B Instruct",
        family="Qwen2.5",
        size_label="3B",
        gguf_prefix="qwen2.5-3b-instruct",
        models_dir=config.MODELS_DIR,
        quant_levels=tuple(config.QUANT_LEVELS),
        notes="Primary v2 run model. Treat results_v2 as frozen evidence.",
    )
}


EXAMPLE_LOCAL_REGISTRY = {
    "your_second_model": {
        "display_name": "Your second small instruct model",
        "family": "ExampleFamily",
        "size_label": "3B",
        "gguf_prefix": "your-second-model-instruct",
        "models_dir": "models",
        "quant_levels": ["fp16", "q4_k_m", "q3_k_m", "q2_k"],
        "notes": "Example only. Replace fields with local GGUF filenames without the -{quant}.gguf suffix.",
    }
}


def _coerce_model_config(model_key: str, payload: dict[str, Any]) -> ModelConfig:
    required = {
        "display_name",
        "family",
        "size_label",
        "gguf_prefix",
        "models_dir",
        "quant_levels",
        "notes",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"model registry entry {model_key!r} is missing fields: {', '.join(missing)}")
    models_dir = Path(str(payload["models_dir"]))
    if not models_dir.is_absolute():
        models_dir = config.ROOT_DIR / models_dir
    quant_levels = tuple(str(q) for q in payload["quant_levels"])
    unknown = [q for q in quant_levels if q not in config.QUANT_LEVELS]
    if unknown:
        raise ValueError(f"model registry entry {model_key!r} has unknown quant levels: {', '.join(unknown)}")
    return ModelConfig(
        model_key=model_key,
        display_name=str(payload["display_name"]),
        family=str(payload["family"]),
        size_label=str(payload["size_label"]),
        gguf_prefix=str(payload["gguf_prefix"]),
        models_dir=models_dir,
        quant_levels=quant_levels,
        notes=str(payload["notes"]),
    )


def _load_local_models(path: Path = LOCAL_REGISTRY_PATH) -> dict[str, ModelConfig]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object keyed by model_key")
    return {
        str(model_key): _coerce_model_config(str(model_key), entry)
        for model_key, entry in payload.items()
    }


def _registry() -> dict[str, ModelConfig]:
    models = dict(BUILTIN_MODELS)
    models.update(_load_local_models())
    return models


def list_models() -> list[ModelConfig]:
    return [cfg for _, cfg in sorted(_registry().items())]


def get_model_config(model_key: str) -> ModelConfig:
    models = _registry()
    if model_key not in models:
        known = ", ".join(sorted(models)) or "<none>"
        raise KeyError(
            f"unknown model_key {model_key!r}. Known keys: {known}. "
            f"Add local entries in {LOCAL_REGISTRY_PATH}."
        )
    return models[model_key]


def expected_gguf_path(model_key: str, quant: str) -> Path:
    cfg = get_model_config(model_key)
    if quant not in cfg.quant_levels:
        raise ValueError(f"{model_key!r} does not declare quant {quant!r}; declared: {', '.join(cfg.quant_levels)}")
    return cfg.models_dir / f"{cfg.gguf_prefix}-{quant}.gguf"


def local_registry_template() -> str:
    return json.dumps(EXAMPLE_LOCAL_REGISTRY, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key")
    parser.add_argument("--show-template", action="store_true")
    args = parser.parse_args()

    if args.show_template:
        print(local_registry_template())
        return

    if args.model_key:
        cfg = get_model_config(args.model_key)
        print(f"{cfg.model_key}: {cfg.display_name} ({cfg.family}, {cfg.size_label})")
        print(f"models_dir: {cfg.models_dir}")
        print(f"gguf_prefix: {cfg.gguf_prefix}")
        print(f"quant_levels: {', '.join(cfg.quant_levels)}")
        for quant in cfg.quant_levels:
            path = expected_gguf_path(cfg.model_key, quant)
            status = "present" if path.exists() else "missing"
            print(f"  {quant:7s} {status:7s} {path}")
        if cfg.notes:
            print(f"notes: {cfg.notes}")
        return

    for cfg in list_models():
        print(f"{cfg.model_key:16s} {cfg.display_name} [{cfg.family} {cfg.size_label}]")


if __name__ == "__main__":
    main()
