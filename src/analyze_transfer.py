from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.analyze_v2 import (
    death_persistence,
    fragility_index,
    make_plots,
    paired_tables,
    summary_table,
)
from src.calibrate_transfer import transfer_recommendation
from src.calibrate_v2 import baseline_class
from src.model_registry import get_model_config
from src.run_eval import load_jsonl
from src.transfer_probe_set import selected_transfer_probes


def transfer_results_dir(results_root: Path, model_key: str) -> Path:
    return results_root / model_key


def load_complete_transfer_raw(raw_dir: Path, probes_dir: Path, probes: list[str]) -> pd.DataFrame:
    if not raw_dir.exists():
        raise FileNotFoundError(f"no transfer raw directory found: {raw_dir}")
    expected_by_probe = {
        probe: len(load_jsonl(probes_dir / f"{probe}.jsonl"))
        for probe in probes
        if (probes_dir / f"{probe}.jsonl").exists()
    }
    records: list[dict] = []
    skipped: list[str] = []
    for probe in probes:
        expected = expected_by_probe.get(probe, config.N_ITEMS_PER_PROBE)
        for path in sorted(raw_dir.glob(f"{probe}__*.jsonl")):
            rows = []
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        rows.append(json.loads(line))
            if len(rows) != expected:
                skipped.append(f"{path.name} ({len(rows)}/{expected})")
                continue
            for row in rows:
                records.append(
                    {
                        "probe": row["probe"],
                        "quant": row["quant"],
                        "id": row["id"],
                        "correct": bool(row["correct"]),
                    }
                )
    if skipped:
        print("skipped incomplete raw files:", ", ".join(skipped))
    if not records:
        raise FileNotFoundError(f"no complete transfer raw result files found in {raw_dir}")
    return pd.DataFrame(records)


def calibration_report(summary: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    rows = []
    for probe in sorted(summary["probe"].unique()):
        row = summary[(summary["probe"] == probe) & (summary["quant"] == "fp16")]
        if row.empty:
            continue
        fp16 = row.iloc[0]
        label = baseline_class(float(fp16["accuracy"]))
        rows.append(
            {
                "probe": probe,
                "fp16_accuracy": fp16["accuracy"],
                "fp16_ci_low": fp16["ci_low"],
                "fp16_ci_high": fp16["ci_high"],
                "baseline_class": label,
                "recommendation": transfer_recommendation(label),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(results_dir / "calibration_report.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--results-root", type=Path, default=config.ROOT_DIR / "results_transfer")
    parser.add_argument("--primary-results-dir", type=Path, default=config.RESULTS_V2_DIR)
    parser.add_argument("--include-controls", action="store_true")
    parser.add_argument("--probes-dir", type=Path, default=config.V2_PROBES_DIR)
    args = parser.parse_args()

    get_model_config(args.model_key)
    probes = selected_transfer_probes(include_controls=args.include_controls)
    results_dir = transfer_results_dir(args.results_root, args.model_key)
    results_dir.mkdir(parents=True, exist_ok=True)
    raw = load_complete_transfer_raw(results_dir / "raw", args.probes_dir, probes)
    summary = summary_table(raw, results_dir)
    paired, sig = paired_tables(raw, results_dir)
    calibration = calibration_report(summary, results_dir)
    persistence = death_persistence(summary, sig, results_dir)
    fragility = fragility_index(summary, results_dir)
    make_plots(summary, paired, persistence, calibration, fragility, results_dir)
    print(f"analyzed transfer results for {args.model_key} in {results_dir}")
    present = set(raw["quant"].astype(str))
    missing = [q for q in ["fp16", "q4_k_m", "q3_k_m", "q2_k"] if q not in present]
    if missing:
        print("missing targeted quants:", ", ".join(missing))


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
