from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.analyze import bootstrap_ci
from src.calibrate_v2 import baseline_class
from src.model_registry import expected_gguf_path, get_model_config
from src.model_wrapper import QuantModel
from src.run_eval import iter_probe_paths, probe_complete, run_probe
from src.transfer_probe_set import DEFAULT_TRANSFER_PROBES, selected_transfer_probes


USABLE_BASELINE_CLASSES = {"usable_low", "target", "usable_high"}


def transfer_recommendation(label: str) -> str:
    if label in USABLE_BASELINE_CLASSES:
        return "keep"
    if label == "ceiling":
        return "keep_as_control"
    if label == "weak_baseline":
        return "revise_or_exclude"
    return "drop"


def transfer_results_dir(results_root: Path, model_key: str) -> Path:
    return results_root / model_key


def write_fp16_calibration(raw_dir: Path, results_dir: Path, selected_probes: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    for probe in selected_probes:
        path = raw_dir / f"{probe}__fp16.jsonl"
        if not path.exists():
            continue
        values = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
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
                "recommendation": transfer_recommendation(label),
            }
        )
    out = pd.DataFrame(rows).sort_values("probe")
    results_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(results_dir / "calibration_fp16.csv", index=False)
    return out


def count_default_usable(report: pd.DataFrame) -> int:
    if report.empty:
        return 0
    default = report[report["probe"].isin(DEFAULT_TRANSFER_PROBES)]
    return int(default["baseline_class"].isin(USABLE_BASELINE_CLASSES).sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--include-controls", action="store_true")
    parser.add_argument("--probes-dir", type=Path, default=config.V2_PROBES_DIR)
    parser.add_argument("--results-root", type=Path, default=config.ROOT_DIR / "results_transfer")
    parser.add_argument("--ngl", type=int, default=config.DEFAULT_N_GPU_LAYERS)
    parser.add_argument("--ctx-size", type=int, default=config.CTX_SIZE)
    args = parser.parse_args()

    get_model_config(args.model_key)
    probes = selected_transfer_probes(include_controls=args.include_controls)
    results_dir = transfer_results_dir(args.results_root, args.model_key)
    raw_dir = results_dir / "raw"
    probe_paths = [iter_probe_paths(probe, args.probes_dir, probes)[0] for probe in probes]
    pending = [path for path in probe_paths if not probe_complete(path, "fp16", raw_dir)]

    if pending:
        gguf_path = expected_gguf_path(args.model_key, "fp16")
        if not gguf_path.exists():
            raise FileNotFoundError(f"model file not found for {args.model_key}/fp16: {gguf_path}")
        model = QuantModel(gguf_path, ctx_size=args.ctx_size, n_gpu_layers=args.ngl, logits_all=True)
        try:
            for path in pending:
                run_probe(model, path, "fp16", raw_dir=raw_dir)
        finally:
            del model
            gc.collect()
    else:
        print("all requested transfer FP16 calibration raw files already complete")

    report = write_fp16_calibration(raw_dir, results_dir, probes)
    print(report.to_string(index=False))
    usable = count_default_usable(report)
    print(f"default_transfer_usable_baselines={usable}")
    if usable < 5:
        print("DO_NOT_RUN_TRANSFER_SWEEP_YET")


if __name__ == "__main__":
    main()
