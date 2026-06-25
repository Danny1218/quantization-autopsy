from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.analyze import bootstrap_ci
from src.model_wrapper import QuantModel
from src.run_eval import iter_probe_paths, model_settings_for_probe, probe_complete, run_probe


def baseline_class(accuracy: float) -> str:
    if accuracy < 0.10:
        return "floor"
    if accuracy < 0.25:
        return "weak_baseline"
    if accuracy < 0.50:
        return "usable_low"
    if accuracy <= 0.90:
        return "target"
    if accuracy <= 0.95:
        return "usable_high"
    return "ceiling"


def recommendation(label: str) -> str:
    if label == "target":
        return "keep"
    if label in {"usable_low", "usable_high"}:
        return "keep"
    if label == "ceiling":
        return "keep_as_catastrophic_failure_probe"
    if label == "weak_baseline":
        return "revise_before_sweep"
    return "drop"


def write_fp16_calibration(raw_dir: Path, results_dir: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for path in sorted(raw_dir.glob("*__fp16.jsonl")):
        probe = path.name.split("__", 1)[0]
        values = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    import json

                    values.append(bool(json.loads(line)["correct"]))
        if not values:
            continue
        acc, ci_low, ci_high = bootstrap_ci(np.array(values, dtype=bool))
        label = baseline_class(acc)
        rows.append(
            {
                "probe": probe,
                "n": len(values),
                "fp16_accuracy": acc,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "baseline_class": label,
                "recommendation": recommendation(label),
            }
        )
    out = pd.DataFrame(rows).sort_values("probe")
    results_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(results_dir / "calibration_fp16.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quant", choices=config.QUANT_LEVELS, default="fp16")
    parser.add_argument("--probe")
    parser.add_argument("--model-name", default=config.MODEL_NAME)
    parser.add_argument("--probes-dir", type=Path, default=config.V2_PROBES_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_V2_DIR)
    parser.add_argument("--ngl", type=int, default=config.DEFAULT_N_GPU_LAYERS)
    parser.add_argument("--ctx-size", type=int, default=config.CTX_SIZE)
    parser.add_argument("--loglik-ctx-size", type=int, default=config.LOGLIK_CTX_SIZE)
    args = parser.parse_args()

    raw_dir = args.results_dir / "raw"
    probe_names = [args.probe] if args.probe else config.V2_PROBE_NAMES
    probe_paths = iter_probe_paths(args.probe, args.probes_dir, probe_names)
    pending = [path for path in probe_paths if not probe_complete(path, args.quant, raw_dir)]
    if pending:
        gguf_path = config.model_path(args.quant, args.model_name)
        if not gguf_path.exists():
            raise FileNotFoundError(f"model file not found: {gguf_path}")
        grouped: dict[tuple[int, bool], list[Path]] = {}
        for path in pending:
            grouped.setdefault(model_settings_for_probe(path, args.ctx_size, args.loglik_ctx_size), []).append(path)
        for (ctx_size, logits_all), paths in grouped.items():
            model = QuantModel(gguf_path, ctx_size=ctx_size, n_gpu_layers=args.ngl, logits_all=logits_all)
            try:
                for path in paths:
                    run_probe(model, path, args.quant, raw_dir=raw_dir)
            finally:
                del model
                gc.collect()
    else:
        print("all requested FP16 calibration raw files already complete")

    if args.quant == "fp16":
        report = write_fp16_calibration(raw_dir, args.results_dir)
        print(report.to_string(index=False))


if __name__ == "__main__":
    main()
