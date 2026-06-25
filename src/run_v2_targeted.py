from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.model_wrapper import QuantModel
from src.run_eval import iter_probe_paths, probe_complete, run_probe

DEFAULT_QUANTS = ["fp16", "q4_k_m", "q3_k_m", "q2_k"]
DEFAULT_PROBES = config.V2_PROBE_NAMES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="append")
    parser.add_argument("--quant", choices=config.QUANT_LEVELS, action="append")
    parser.add_argument("--model-name", default=config.MODEL_NAME)
    parser.add_argument("--probes-dir", type=Path, default=config.V2_PROBES_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_V2_DIR)
    parser.add_argument("--ngl", type=int, default=config.DEFAULT_N_GPU_LAYERS)
    parser.add_argument("--ctx-size", type=int, default=config.CTX_SIZE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    quants = args.quant or DEFAULT_QUANTS
    probes = args.probe or DEFAULT_PROBES
    raw_dir = args.results_dir / "raw"
    probe_paths = [iter_probe_paths(probe, args.probes_dir, probes)[0] for probe in probes]

    print("v2 targeted sweep matrix")
    for quant in quants:
        for path in probe_paths:
            status = "complete" if probe_complete(path, quant, raw_dir) else "pending"
            print(f"  {quant:7s} {path.stem:28s} {status}")
    if args.dry_run:
        return

    for quant in quants:
        pending = [path for path in probe_paths if not probe_complete(path, quant, raw_dir)]
        if not pending:
            print(f"skip {quant}: all requested probes complete")
            continue
        gguf_path = config.model_path(quant, args.model_name)
        if not gguf_path.exists():
            raise FileNotFoundError(f"model file not found: {gguf_path}")
        model = QuantModel(gguf_path, ctx_size=args.ctx_size, n_gpu_layers=args.ngl, logits_all=True)
        try:
            for path in pending:
                run_probe(model, path, quant, raw_dir=raw_dir)
        finally:
            del model
            gc.collect()


if __name__ == "__main__":
    main()
