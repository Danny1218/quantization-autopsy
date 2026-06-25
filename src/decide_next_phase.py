from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_V2_DIR)
    parser.add_argument("--hardware-7b-available", action="store_true")
    args = parser.parse_args()

    calibration_path = args.results_dir / "calibration_report.csv"
    paired_path = args.results_dir / "paired_significance.csv"
    persistence_path = args.results_dir / "death_persistence.csv"
    if not calibration_path.exists() or not paired_path.exists() or not persistence_path.exists():
        raise FileNotFoundError("run analyze_v2.py before deciding the next phase")

    calibration = pd.read_csv(calibration_path)
    paired = pd.read_csv(paired_path)
    persistence = pd.read_csv(persistence_path)

    usable = calibration["baseline_class"].isin(["target", "usable_low", "usable_high"]).sum()
    unusable = calibration["baseline_class"].isin(["floor", "weak_baseline", "ceiling"]).sum()
    degradations = paired[(paired["significant_q_0_05"] == True) & (paired["direction"] == "degradation")]
    persistent = persistence[persistence["persistent_paired_death"] != "survives"]

    if usable >= 6 and len(degradations) >= 2 and len(persistent) >= 1 and unusable <= 2:
        recommendation = "run_7b_if_hardware_available" if args.hardware_7b_available else "expand_full_ladder_3b"
    elif unusable > 4 or len(degradations) < 2:
        recommendation = "revise_probes_again"
    elif usable >= 6 and len(degradations) >= 2 and not args.hardware_7b_available:
        recommendation = "add_second_model_family"
    elif usable >= 6 and len(degradations) == 0:
        recommendation = "stop_and_write_negative_result"
    else:
        recommendation = "revise_probes_again"

    print(recommendation)
    print(f"usable_or_target_baselines={int(usable)}")
    print(f"unusable_baselines={int(unusable)}")
    print(f"paired_significant_degradation_cells={len(degradations)}")
    print(f"persistent_paired_death_probes={len(persistent)}")


if __name__ == "__main__":
    main()
