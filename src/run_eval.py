from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from collections import defaultdict

from tqdm import tqdm

from src import config
from src.model_wrapper import QuantModel
from src.scorers import SCORERS


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def complete_result_file(path: Path, expected_lines: int = config.N_ITEMS_PER_PROBE) -> bool:
    if not path.exists():
        return False
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip()) == expected_lines


def result_path(probe_path: Path, quant: str, raw_dir: Path) -> Path:
    return raw_dir / f"{probe_path.stem}__{quant}.jsonl"


def probe_complete(probe_path: Path, quant: str, raw_dir: Path) -> bool:
    out_path = result_path(probe_path, quant, raw_dir)
    if not out_path.exists():
        return False
    return complete_result_file(out_path, len(load_jsonl(probe_path)))


def probe_needs_loglik(probe_path: Path) -> bool:
    return any(item["type"] == "loglik" for item in load_jsonl(probe_path))


def model_settings_for_probe(probe_path: Path, ctx_size: int, loglik_ctx_size: int) -> tuple[int, bool]:
    if probe_needs_loglik(probe_path):
        return min(ctx_size, loglik_ctx_size), True
    return ctx_size, False


def run_probe(model: QuantModel, probe_path: Path, quant: str, raw_dir: Path = config.RAW_RESULTS_DIR) -> None:
    items = load_jsonl(probe_path)
    out_path = result_path(probe_path, quant, raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if complete_result_file(out_path, len(items)):
        print(f"skip complete {out_path}")
        return

    mode = "a" if out_path.exists() else "w"
    done_ids = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    done_ids.add(json.loads(line)["id"])

    with out_path.open(mode, encoding="utf-8") as handle:
        for item in tqdm(items, desc=f"{probe_path.stem}/{quant}"):
            if item["id"] in done_ids:
                continue
            if item["type"] == "generate":
                response = model.generate(item["prompt"], int(item["max_tokens"]))
                correct = SCORERS[item["scorer"]](response, item)
            elif item["type"] == "code":
                response = model.generate(item["prompt"], int(item["max_tokens"]))
                correct = SCORERS["humaneval_pass1"](response, item)
            elif item["type"] == "loglik":
                pred = model.score_choices(item["prompt"], item["choices"])
                response = str(pred)
                correct = pred == int(item["answer"])
            else:
                raise ValueError(f"unknown item type {item['type']!r}")

            record = {
                "id": item["id"],
                "probe": item["probe"],
                "quant": quant,
                "correct": bool(correct),
                "response": response,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()


def iter_probe_paths(probe: str | None, probes_dir: Path = config.PROBES_DIR, probe_names: list[str] | None = None) -> list[Path]:
    if probe:
        path = probes_dir / f"{probe}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        return [path]
    names = probe_names or [path.stem for path in sorted(probes_dir.glob("*.jsonl"))]
    return [probes_dir / f"{name}.jsonl" for name in names]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["v1", "v2"], default="v1")
    parser.add_argument("--quant", choices=config.QUANT_LEVELS, required=True)
    parser.add_argument("--probe")
    parser.add_argument("--model-name", default=config.MODEL_NAME)
    parser.add_argument("--ctx-size", type=int, default=config.CTX_SIZE)
    parser.add_argument("--loglik-ctx-size", type=int, default=config.LOGLIK_CTX_SIZE)
    parser.add_argument("--ngl", type=int, default=config.DEFAULT_N_GPU_LAYERS)
    parser.add_argument("--probes-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--raw-dir", type=Path)
    args = parser.parse_args()
    experiment_paths = config.experiment_paths(
        args.experiment,
        probes_dir=args.probes_dir,
        results_dir=args.results_dir,
        raw_dir=args.raw_dir,
    )

    gguf_path = config.model_path(args.quant, args.model_name)
    if not gguf_path.exists():
        raise FileNotFoundError(f"model file not found: {gguf_path}")

    probe_paths = iter_probe_paths(args.probe, experiment_paths["probes_dir"], experiment_paths["probe_names"])
    pending = [path for path in probe_paths if not probe_complete(path, args.quant, experiment_paths["raw_dir"])]
    for path in probe_paths:
        if path not in pending:
            print(f"skip complete {result_path(path, args.quant, experiment_paths['raw_dir'])}")
    if not pending:
        return

    grouped: dict[tuple[int, bool], list[Path]] = defaultdict(list)
    for probe_path in pending:
        grouped[model_settings_for_probe(probe_path, args.ctx_size, args.loglik_ctx_size)].append(probe_path)

    for (ctx_size, logits_all), grouped_paths in grouped.items():
        model = QuantModel(gguf_path, ctx_size=ctx_size, n_gpu_layers=args.ngl, logits_all=logits_all)
        try:
            for probe_path in grouped_paths:
                run_probe(model, probe_path, args.quant, raw_dir=experiment_paths["raw_dir"])
        finally:
            del model
            gc.collect()


if __name__ == "__main__":
    main()
