from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import audit, config


EXPECTED_CSVS = [
    audit.AUDIT_DIR / "paired_flip_table.csv",
    audit.AUDIT_DIR / "paired_significance.csv",
    audit.AUDIT_DIR / "death_persistence.csv",
    audit.AUDIT_DIR / "calibration_report.csv",
]

EXPECTED_PLOTS = [
    audit.AUDIT_PLOTS_DIR / "paired_net_loss_heatmap.png",
    audit.AUDIT_PLOTS_DIR / "retention_among_fp16_correct_overlay.png",
    audit.AUDIT_PLOTS_DIR / "baseline_calibration_bar.png",
    audit.AUDIT_PLOTS_DIR / "death_persistence_comparison.png",
]


def assert_exists(path: Path) -> None:
    if not path.exists():
        raise AssertionError(f"missing expected audit artifact: {path}")
    if path.is_file() and path.stat().st_size <= 0:
        raise AssertionError(f"empty audit artifact: {path}")


def main() -> None:
    for path in EXPECTED_CSVS + EXPECTED_PLOTS:
        assert_exists(path)
    assert_exists(config.RESULTS_DIR / "REPORT_v1_AUDIT.md")

    paired = pd.read_csv(audit.AUDIT_DIR / "paired_flip_table.csv")
    expected_rows = len(config.PROBE_NAMES) * (len(config.QUANT_LEVELS) - 1)
    if len(paired) != expected_rows:
        raise AssertionError(f"paired table has {len(paired)} rows, expected {expected_rows}")
    if paired["probe"].nunique() != len(config.PROBE_NAMES):
        raise AssertionError("paired table does not contain all probes")

    calibration = pd.read_csv(audit.AUDIT_DIR / "calibration_report.csv")
    if len(calibration) != len(config.PROBE_NAMES):
        raise AssertionError(f"calibration report has {len(calibration)} rows")

    significance = pd.read_csv(audit.AUDIT_DIR / "paired_significance.csv")
    for column in ["p_value", "q_value_bh"]:
        if not significance[column].between(0.0, 1.0).all():
            raise AssertionError(f"{column} contains values outside [0, 1]")

    sample_path = audit.AUDIT_DIR / "failure_samples" / "arithmetic__q4_k_m__fp16_correct_quant_wrong.md"
    if not sample_path.exists():
        from src.sample_failures import write_failure_samples

        write_failure_samples(
            probe="arithmetic",
            quant="q4_k_m",
            mode="fp16_correct_quant_wrong",
            n=1,
            raw_dir=config.RAW_RESULTS_DIR,
            out_path=sample_path,
        )
    assert_exists(sample_path)
    print("audit validation passed")


if __name__ == "__main__":
    main()
