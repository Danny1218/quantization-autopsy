from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

from src import config


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["quant", "probe", "seconds", "returncode"])
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["v1", "v2"], default="v1")
    parser.add_argument("--quant", choices=config.QUANT_LEVELS, action="append")
    parser.add_argument("--probe", action="append")
    parser.add_argument("--probes-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--ngl", type=int, default=config.DEFAULT_N_GPU_LAYERS)
    parser.add_argument("--ctx-size", type=int, default=config.CTX_SIZE)
    parser.add_argument("--loglik-ctx-size", type=int, default=config.LOGLIK_CTX_SIZE)
    args = parser.parse_args()
    paths = config.experiment_paths(args.experiment, probes_dir=args.probes_dir, results_dir=args.results_dir, raw_dir=args.raw_dir)

    quants = args.quant or config.QUANT_LEVELS
    probes = args.probe or paths["probe_names"]
    log_path = paths["results_dir"] / "sweep.log"
    times_path = paths["results_dir"] / "sweep_times.csv"
    paths["results_dir"].mkdir(parents=True, exist_ok=True)

    for quant in quants:
        for probe in probes:
            cmd = [
                sys.executable,
                "-m",
                "src.run_eval",
                "--experiment",
                args.experiment,
                "--quant",
                quant,
                "--probe",
                probe,
                "--probes-dir",
                str(paths["probes_dir"]),
                "--raw-dir",
                str(paths["raw_dir"]),
                "--ngl",
                str(args.ngl),
                "--ctx-size",
                str(args.ctx_size),
                "--loglik-ctx-size",
                str(args.loglik_ctx_size),
            ]
            started = time.perf_counter()
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"\n=== START {quant}/{probe} ===\n")
                log.flush()
                result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
                seconds = time.perf_counter() - started
                log.write(f"\n=== END {quant}/{probe} rc={result.returncode} seconds={seconds:.1f} ===\n")
                log.flush()
            append_csv(
                times_path,
                {
                    "quant": quant,
                    "probe": probe,
                    "seconds": f"{seconds:.3f}",
                    "returncode": result.returncode,
                },
            )
            if result.returncode != 0:
                raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
