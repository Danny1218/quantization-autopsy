from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config


def md_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No rows available._"
    rows = []
    for _, row in df.loc[:, columns].iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        rows.append(values)
    return "\n".join([
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *["| " + " | ".join(values) + " |" for values in rows],
    ])


def read_required(results_dir: Path, name: str) -> pd.DataFrame:
    path = results_dir / name
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_V2_DIR)
    args = parser.parse_args()

    summary = read_required(args.results_dir, "summary.csv")
    paired = read_required(args.results_dir, "paired_significance.csv")
    persistence = read_required(args.results_dir, "death_persistence.csv")
    calibration = read_required(args.results_dir, "calibration_report.csv")
    fragility = read_required(args.results_dir, "fragility_index.csv")

    significant = paired[(paired["significant_q_0_05"] == True) & (paired["direction"] == "degradation")]
    target_baselines = calibration[calibration["baseline_class"].isin(["target", "usable_low", "usable_high"])]
    fixed_baselines = int(len(target_baselines))
    total = int(len(calibration))
    claim_check = pd.DataFrame(
        [
            {"claim": "probes analyzed", "source_csv": "calibration_report.csv", "value": total},
            {"claim": "usable/target baselines", "source_csv": "calibration_report.csv", "value": fixed_baselines},
            {"claim": "paired significant degradations", "source_csv": "paired_significance.csv", "value": int(len(significant))},
        ]
    )
    if not significant.empty:
        top_line = f"{len(significant)} paired significant degradation cells were found across {significant['probe'].nunique()} probes."
    else:
        top_line = "No paired significant degradation cells were found in the available v2 matrix."

    fixed_note = "yes" if fixed_baselines >= 6 else "not yet"
    persistent = persistence[persistence["persistent_paired_death"] != "survives"]
    expand_note = "yes" if fixed_baselines >= 6 and len(significant) >= 2 and not persistent.empty else "not yet"

    lines = [
        "# V2 Targeted Quantization Fragility Report",
        "",
        "## TL;DR",
        "",
        top_line,
        "",
        "## What Changed From V1",
        "",
        "V2 uses calibrated probe families under `probes_v2_calibrated/`, writes raw results to `results_v2/raw/`, and treats paired item-level significance as the primary degradation signal.",
        "",
        "## Probe Calibration",
        "",
        f"Did v2 fix v1's baseline problems? {fixed_note}.",
        "",
        md_table(calibration, ["probe", "fp16_accuracy", "baseline_class", "recommendation"]),
        "",
        "## Targeted Sweep Setup",
        "",
        "The intended targeted matrix is FP16, Q4_K_M, Q3_K_M, and Q2_K across the calibrated probe suite. This report reflects whichever raw files are present in `results_v2/raw/`.",
        "",
        "## Paired Degradation Results",
        "",
        md_table(significant, ["probe", "quant", "b", "c", "q_value_bh", "direction"]),
        "",
        "## First-Hit vs Persistent-Death Table",
        "",
        md_table(persistence, ["probe", "first_retention_below_80", "first_ci_death", "first_paired_degradation", "persistent_ci_death", "persistent_paired_death", "monotonicity_violations"]),
        "",
        "## Capability-Level Interpretation",
        "",
        md_table(fragility, ["probe", "fragility_index"]),
        "",
        "## Deployment Recommendations",
        "",
        "Use the paired degradation rows as deployment warnings. `survives` means no significant degradation relative to FP16 in the available matrix, not high absolute accuracy.",
        "",
        "## Whether To Expand To The Full Ladder",
        "",
        f"Full v2 expansion justified? {expand_note}.",
        "",
        "## Whether To Attempt 7B Or Another Model Family",
        "",
        "If the targeted 3B signal is clean and hardware is available, run 7B. If 7B remains impractical, add a second small model family to test whether the fragility ordering transfers.",
        "",
        "## Limitations",
        "",
        "- Exact-match and regex scoring can under-credit semantically correct answers.",
        "- Targeted v2 starts with four quant levels, not the full ladder.",
        "- Missing raw files are not treated as failures; analyze_v2 only uses present complete pairs.",
        "",
        "## Claim Check",
        "",
        md_table(claim_check, ["claim", "source_csv", "value"]),
    ]
    out_path = args.results_dir / "REPORT_v2_TARGETED.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
