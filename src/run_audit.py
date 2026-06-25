from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import audit, config


def main() -> None:
    tables = audit.run_audit(config.RAW_RESULTS_DIR)
    calibration = tables["calibration"]
    persistence = tables["persistence"]

    class_counts = calibration["baseline_class"].value_counts().to_dict()
    first_paired = persistence[["probe", "first_paired_degradation_quant"]]
    non_monotonic = persistence[persistence["monotonicity_violations"].astype(int) > 0]["probe"].astype(str).tolist()

    print("V1 audit complete")
    print(f"probes: {len(calibration)}")
    print("calibration classes:")
    for label in ["floor", "weak_baseline", "usable", "ceiling"]:
        print(f"  {label}: {int(class_counts.get(label, 0))}")
    print("first paired degradation levels:")
    for row in first_paired.itertuples(index=False):
        print(f"  {row.probe}: {row.first_paired_degradation_quant}")
    print("non-monotonic probes:")
    print("  " + (", ".join(non_monotonic) if non_monotonic else "none"))
    print(f"audit report: {config.RESULTS_DIR / 'REPORT_v1_AUDIT.md'}")


if __name__ == "__main__":
    main()
