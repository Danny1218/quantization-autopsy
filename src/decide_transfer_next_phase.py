from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.compare_transfer import TARGETED_QUANTS, read_required
from src.model_registry import get_model_config


USABLE_BASELINE_CLASSES = {"usable_low", "target", "usable_high"}


def aggregate_clean_q2_pattern(cells: pd.DataFrame, model: str) -> bool:
    rows = cells[cells["model"] == model].set_index("quant")
    counts = {
        quant: int(rows.loc[quant, "paired_significant_degradations"])
        if quant in rows.index
        else 0
        for quant in TARGETED_QUANTS
    }
    return counts["q4_k_m"] == 0 and counts["q3_k_m"] <= 1 and counts["q2_k"] >= 4


def recommendation_from_artifacts(
    *,
    model_key: str,
    primary_results_dir: Path = config.RESULTS_V2_DIR,
    transfer_results_dir: Path | None = None,
    comparison_dir: Path | None = None,
    hardware_available: bool = False,
    cloud_planned: bool = False,
    stop_local: bool = False,
) -> tuple[str, dict[str, int | str | bool]]:
    get_model_config(model_key)
    transfer_dir = transfer_results_dir or (config.ROOT_DIR / "results_transfer" / model_key)
    compare_dir = comparison_dir or (config.ROOT_DIR / "results_transfer" / "comparison" / model_key)
    primary_cal = read_required(primary_results_dir, "calibration_report.csv", "primary")
    transfer_cal = read_required(transfer_dir, "calibration_report.csv", "transfer")
    comparison = read_required(compare_dir, "transfer_comparison.csv", "comparison")
    cells = read_required(compare_dir, "degradation_cell_comparison.csv", "comparison")

    usable_primary = set(primary_cal[primary_cal["baseline_class"].isin(USABLE_BASELINE_CLASSES)]["probe"])
    usable_transfer = set(transfer_cal[transfer_cal["baseline_class"].isin(USABLE_BASELINE_CLASSES)]["probe"])
    shared_usable = sorted(set(comparison["probe"]) & usable_primary & usable_transfer)
    replicated_probe_count = int((comparison["primary_q2_only_status"] & comparison["transfer_q2_only_status"]).sum())
    aggregate_replicates = aggregate_clean_q2_pattern(cells, "primary_v2") and aggregate_clean_q2_pattern(cells, "transfer")
    context = {
        "shared_usable_probes": len(shared_usable),
        "replicated_q2_only_probes": replicated_probe_count,
        "aggregate_q2_pattern_replicates": aggregate_replicates,
        "hardware_available": hardware_available,
        "cloud_planned": cloud_planned,
        "stop_local": stop_local,
    }

    if stop_local:
        return "stop_local_project", context
    if len(shared_usable) < 5:
        return "revise_probe_suite", context
    if (replicated_probe_count >= 4 or aggregate_replicates) and (hardware_available or cloud_planned):
        return "add_7b_same_family", context
    if replicated_probe_count >= 4 or aggregate_replicates:
        return "write_cross_model_result", context
    return "add_third_model_family", context


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--primary-results-dir", type=Path, default=config.RESULTS_V2_DIR)
    parser.add_argument("--transfer-results-dir", type=Path)
    parser.add_argument("--comparison-dir", type=Path)
    parser.add_argument("--hardware-available", action="store_true")
    parser.add_argument("--cloud-planned", action="store_true")
    parser.add_argument("--stop-local", action="store_true")
    args = parser.parse_args()

    recommendation, context = recommendation_from_artifacts(
        model_key=args.model_key,
        primary_results_dir=args.primary_results_dir,
        transfer_results_dir=args.transfer_results_dir,
        comparison_dir=args.comparison_dir,
        hardware_available=args.hardware_available,
        cloud_planned=args.cloud_planned,
        stop_local=args.stop_local,
    )
    print(recommendation)
    for key, value in context.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
