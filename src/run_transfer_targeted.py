from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.model_registry import expected_gguf_path, get_model_config
from src.model_wrapper import QuantModel
from src.run_eval import iter_probe_paths, probe_complete, run_probe
from src.transfer_probe_set import DEFAULT_TARGETED_QUANTS, selected_transfer_probes


def transfer_results_dir(results_root: Path, model_key: str) -> Path:
    return results_root / model_key


def planned_probe_paths(probes: list[str], probes_dir: Path) -> list[Path]:
    return [iter_probe_paths(probe, probes_dir, probes)[0] for probe in probes]


def print_matrix(model_key: str, quants: list[str], probe_paths: list[Path], results_dir: Path) -> None:
    cfg = get_model_config(model_key)
    raw_dir = results_dir / "raw"
    print(f"transfer targeted sweep matrix: {cfg.model_key} ({cfg.display_name})")
    print(f"output_dir: {results_dir}")
    print("selected_quant_levels: " + ", ".join(quants))
    print("selected_probes: " + ", ".join(path.stem for path in probe_paths))
    for quant in quants:
        try:
            gguf_path = expected_gguf_path(model_key, quant)
            model_status = "present" if gguf_path.exists() else "missing"
        except Exception as exc:
            gguf_path = Path("<unresolved>")
            model_status = f"unresolved: {exc}"
        print(f"model {quant:7s} {model_status:10s} {gguf_path}")
        for path in probe_paths:
            status = "complete" if probe_complete(path, quant, raw_dir) else "pending"
            print(f"  {quant:7s} {path.stem:28s} {status}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--probe", action="append")
    parser.add_argument("--quant", choices=config.QUANT_LEVELS, action="append")
    parser.add_argument("--include-controls", action="store_true")
    parser.add_argument("--probes-dir", type=Path, default=config.V2_PROBES_DIR)
    parser.add_argument("--results-root", type=Path, default=config.ROOT_DIR / "results_transfer")
    parser.add_argument("--ngl", type=int, default=config.DEFAULT_N_GPU_LAYERS)
    parser.add_argument("--ctx-size", type=int, default=config.CTX_SIZE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = get_model_config(args.model_key)
    quants = args.quant or [q for q in DEFAULT_TARGETED_QUANTS if q in cfg.quant_levels]
    probes = selected_transfer_probes(include_controls=args.include_controls, explicit=args.probe)
    probe_paths = planned_probe_paths(probes, args.probes_dir)
    results_dir = transfer_results_dir(args.results_root, args.model_key)
    raw_dir = results_dir / "raw"

    print_matrix(args.model_key, quants, probe_paths, results_dir)
    if args.dry_run:
        return

    results_dir.mkdir(parents=True, exist_ok=True)
    for quant in quants:
        pending = [path for path in probe_paths if not probe_complete(path, quant, raw_dir)]
        if not pending:
            print(f"skip {args.model_key}/{quant}: all requested probes complete")
            continue
        gguf_path = expected_gguf_path(args.model_key, quant)
        if not gguf_path.exists():
            raise FileNotFoundError(f"model file not found for {args.model_key}/{quant}: {gguf_path}")
        model = QuantModel(gguf_path, ctx_size=args.ctx_size, n_gpu_layers=args.ngl, logits_all=True)
        try:
            for path in pending:
                run_probe(model, path, quant, raw_dir=raw_dir)
        finally:
            del model
            gc.collect()


if __name__ == "__main__":
    main()
