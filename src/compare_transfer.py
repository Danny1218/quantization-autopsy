from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.model_registry import get_model_config
from src.write_report_v2 import md_table


USABLE_BASELINE_CLASSES = {"usable_low", "target", "usable_high"}
TARGETED_QUANTS = ["q4_k_m", "q3_k_m", "q2_k"]


def read_required(root: Path, name: str, label: str) -> pd.DataFrame:
    path = root / name
    if not path.exists():
        raise FileNotFoundError(f"missing required {label} artifact: {path}")
    return pd.read_csv(path)


def significant_degradations(sig: pd.DataFrame) -> pd.DataFrame:
    if sig.empty:
        return sig
    return sig[(sig["significant_q_0_05"] == True) & (sig["direction"] == "degradation")].copy()


def q2_only_status(sig: pd.DataFrame, probe: str) -> bool:
    rows = significant_degradations(sig)
    probe_rows = rows[rows["probe"] == probe]
    quants = set(probe_rows["quant"].astype(str))
    return "q2_k" in quants and "q4_k_m" not in quants and "q3_k_m" not in quants


def fp16_accuracy(summary: pd.DataFrame, probe: str) -> float:
    rows = summary[(summary["probe"] == probe) & (summary["quant"] == "fp16")]
    return float(rows["accuracy"].iloc[0]) if not rows.empty else float("nan")


def first_paired(persistence: pd.DataFrame, probe: str) -> str:
    rows = persistence[persistence["probe"] == probe]
    return str(rows["first_paired_degradation"].iloc[0]) if not rows.empty else "missing"


def persistent_paired(persistence: pd.DataFrame, probe: str) -> str:
    rows = persistence[persistence["probe"] == probe]
    return str(rows["persistent_paired_death"].iloc[0]) if not rows.empty else "missing"


def fragility_ranks(fragility: pd.DataFrame) -> dict[str, int]:
    ordered = fragility.sort_values("fragility_index", ascending=False).reset_index(drop=True)
    return {str(row.probe): int(idx + 1) for idx, row in ordered.iterrows()}


def degradation_counts(sig: pd.DataFrame, model_label: str) -> pd.DataFrame:
    rows = significant_degradations(sig)
    counts = rows["quant"].value_counts().to_dict()
    return pd.DataFrame(
        [
            {"model": model_label, "quant": quant, "paired_significant_degradations": int(counts.get(quant, 0))}
            for quant in TARGETED_QUANTS
        ]
    )


def mostly_q2_aggregate(counts: pd.DataFrame, model_label: str) -> bool:
    rows = counts[counts["model"] == model_label].set_index("quant")
    q4 = int(rows.loc["q4_k_m", "paired_significant_degradations"]) if "q4_k_m" in rows.index else 0
    q3 = int(rows.loc["q3_k_m", "paired_significant_degradations"]) if "q3_k_m" in rows.index else 0
    q2 = int(rows.loc["q2_k", "paired_significant_degradations"]) if "q2_k" in rows.index else 0
    return q4 == 0 and q3 <= 1 and q2 >= 4


def classify_transfer(comparison: pd.DataFrame, degradation_cells: pd.DataFrame, primary_cal: pd.DataFrame, transfer_cal: pd.DataFrame) -> str:
    if comparison.empty:
        return "insufficient_calibration"
    usable_primary = set(primary_cal[primary_cal["baseline_class"].isin(USABLE_BASELINE_CLASSES)]["probe"])
    usable_transfer = set(transfer_cal[transfer_cal["baseline_class"].isin(USABLE_BASELINE_CLASSES)]["probe"])
    shared_usable = sorted(set(comparison["probe"]) & usable_primary & usable_transfer)
    if len(shared_usable) < 5:
        return "insufficient_calibration"

    replicated_probe_count = int((comparison["primary_q2_only_status"] & comparison["transfer_q2_only_status"]).sum())
    primary_clean = mostly_q2_aggregate(degradation_cells, "primary_v2")
    transfer_clean = mostly_q2_aggregate(degradation_cells, "transfer")
    if replicated_probe_count >= 4 or (primary_clean and transfer_clean):
        return "replicates_mostly_q2_only"

    counts = degradation_cells.pivot(index="model", columns="quant", values="paired_significant_degradations").fillna(0)
    primary_early = int(counts.loc["primary_v2", "q4_k_m"] + counts.loc["primary_v2", "q3_k_m"])
    transfer_early = int(counts.loc["transfer", "q4_k_m"] + counts.loc["transfer", "q3_k_m"])
    primary_total = int(counts.loc["primary_v2"].sum())
    transfer_total = int(counts.loc["transfer"].sum())
    if transfer_early > primary_early:
        return "earlier_degradation_in_transfer_model"
    if transfer_total < max(2, primary_total // 2):
        return "weaker_or_no_degradation_in_transfer_model"
    return "mixed_family_specific_pattern"


def make_plots(
    comparison: pd.DataFrame,
    degradation_cells: pd.DataFrame,
    primary_summary: pd.DataFrame,
    transfer_summary: pd.DataFrame,
    out_dir: Path,
) -> None:
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    pivot = degradation_cells.pivot(index="quant", columns="model", values="paired_significant_degradations").reindex(TARGETED_QUANTS)
    ax = pivot.plot(kind="bar", figsize=(8, 5))
    ax.set_ylabel("paired significant degradation cells")
    ax.set_xlabel("quant")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(plots_dir / "paired_degradation_counts_by_quant.png", dpi=150)
    plt.close()

    rank_rows = comparison.dropna(subset=["primary_fragility_rank", "transfer_fragility_rank"])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(rank_rows["primary_fragility_rank"], rank_rows["transfer_fragility_rank"])
    for row in rank_rows.itertuples(index=False):
        ax.annotate(row.probe, (row.primary_fragility_rank, row.transfer_fragility_rank), fontsize=8)
    ax.set_xlabel("primary fragility rank")
    ax.set_ylabel("transfer fragility rank")
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "fragility_rank_overlay.png", dpi=150)
    plt.close(fig)

    shared = sorted(comparison["probe"].unique())
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, summary in [("primary_v2", primary_summary), ("transfer", transfer_summary)]:
        rows = []
        for probe in shared:
            pdf = summary[summary["probe"] == probe].copy()
            if pdf.empty or "fp16" not in set(pdf["quant"]):
                continue
            fp16 = max(float(pdf[pdf["quant"] == "fp16"]["accuracy"].iloc[0]), 1e-12)
            pdf["retention"] = (pdf["accuracy"].astype(float) / fp16).clip(0, 1.1)
            rows.append(pdf[["quant", "retention"]])
        if rows:
            all_rows = pd.concat(rows)
            mean_retention = all_rows.groupby("quant")["retention"].mean().reindex(["fp16", *TARGETED_QUANTS]).dropna()
            bits = [config.BITS_PER_WEIGHT[q] for q in mean_retention.index]
            ax.plot(bits, mean_retention.to_numpy(), marker="o", label=label)
    ax.axhline(0.8, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("bits per weight")
    ax.set_ylabel("mean retention vs FP16")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "retention_overlay_by_model.png", dpi=150)
    plt.close(fig)

    levels = ["q4_k_m", "q3_k_m", "q2_k", "survives", "missing"]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(comparison))
    width = 0.35
    primary = [levels.index(v) if v in levels else len(levels) - 1 for v in comparison["primary_first_paired_degradation"]]
    transfer = [levels.index(v) if v in levels else len(levels) - 1 for v in comparison["transfer_first_paired_degradation"]]
    ax.bar(x - width / 2, primary, width, label="primary_v2")
    ax.bar(x + width / 2, transfer, width, label="transfer")
    ax.set_xticks(x, comparison["probe"], rotation=45, ha="right")
    ax.set_yticks(range(len(levels)), levels)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "first_paired_degradation_by_probe.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--primary-results-dir", type=Path, default=config.RESULTS_V2_DIR)
    parser.add_argument("--transfer-results-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()

    cfg = get_model_config(args.model_key)
    transfer_dir = args.transfer_results_dir or (config.ROOT_DIR / "results_transfer" / args.model_key)
    out_dir = args.out_dir or (config.ROOT_DIR / "results_transfer" / "comparison" / args.model_key)

    primary_summary = read_required(args.primary_results_dir, "summary.csv", "primary")
    primary_sig = read_required(args.primary_results_dir, "paired_significance.csv", "primary")
    primary_persistence = read_required(args.primary_results_dir, "death_persistence.csv", "primary")
    primary_fragility = read_required(args.primary_results_dir, "fragility_index.csv", "primary")
    primary_cal = read_required(args.primary_results_dir, "calibration_report.csv", "primary")

    transfer_summary = read_required(transfer_dir, "summary.csv", "transfer")
    transfer_sig = read_required(transfer_dir, "paired_significance.csv", "transfer")
    transfer_persistence = read_required(transfer_dir, "death_persistence.csv", "transfer")
    transfer_fragility = read_required(transfer_dir, "fragility_index.csv", "transfer")
    transfer_cal = read_required(transfer_dir, "calibration_report.csv", "transfer")

    primary_ranks = fragility_ranks(primary_fragility)
    transfer_ranks = fragility_ranks(transfer_fragility)
    shared_probes = sorted(set(primary_summary["probe"]) & set(transfer_summary["probe"]))
    rows = []
    for probe in shared_probes:
        primary_first = first_paired(primary_persistence, probe)
        transfer_first = first_paired(transfer_persistence, probe)
        primary_q2 = q2_only_status(primary_sig, probe)
        transfer_q2 = q2_only_status(transfer_sig, probe)
        rows.append(
            {
                "probe": probe,
                "primary_fp16_accuracy": fp16_accuracy(primary_summary, probe),
                "transfer_fp16_accuracy": fp16_accuracy(transfer_summary, probe),
                "primary_first_paired_degradation": primary_first,
                "transfer_first_paired_degradation": transfer_first,
                "primary_persistent_paired_death": persistent_paired(primary_persistence, probe),
                "transfer_persistent_paired_death": persistent_paired(transfer_persistence, probe),
                "primary_fragility_rank": primary_ranks.get(probe),
                "transfer_fragility_rank": transfer_ranks.get(probe),
                "same_first_degradation_level": primary_first == transfer_first,
                "primary_q2_only_status": primary_q2,
                "transfer_q2_only_status": transfer_q2,
                "same_q2_only_status": primary_q2 == transfer_q2,
            }
        )
    comparison = pd.DataFrame(
        rows,
        columns=[
            "probe",
            "primary_fp16_accuracy",
            "transfer_fp16_accuracy",
            "primary_first_paired_degradation",
            "transfer_first_paired_degradation",
            "primary_persistent_paired_death",
            "transfer_persistent_paired_death",
            "primary_fragility_rank",
            "transfer_fragility_rank",
            "same_first_degradation_level",
            "primary_q2_only_status",
            "transfer_q2_only_status",
            "same_q2_only_status",
        ],
    )
    fragility_rank_comparison = comparison[
        ["probe", "primary_fragility_rank", "transfer_fragility_rank"]
    ].sort_values(["primary_fragility_rank", "transfer_fragility_rank"], na_position="last")
    degradation_cells = pd.concat(
        [
            degradation_counts(primary_sig, "primary_v2"),
            degradation_counts(transfer_sig, "transfer"),
        ],
        ignore_index=True,
    )
    classification = classify_transfer(comparison, degradation_cells, primary_cal, transfer_cal)

    out_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out_dir / "transfer_comparison.csv", index=False)
    fragility_rank_comparison.to_csv(out_dir / "fragility_rank_comparison.csv", index=False)
    degradation_cells.to_csv(out_dir / "degradation_cell_comparison.csv", index=False)
    make_plots(comparison, degradation_cells, primary_summary, transfer_summary, out_dir)

    claim_check = pd.DataFrame(
        [
            {"claim": "shared probes", "source_csv": "transfer_comparison.csv", "value": len(comparison)},
            {"claim": "transfer classification", "source_csv": "degradation_cell_comparison.csv", "value": classification},
            {"claim": "primary q2-only probes", "source_csv": "transfer_comparison.csv", "value": int(comparison["primary_q2_only_status"].sum()) if not comparison.empty else 0},
            {"claim": "transfer q2-only probes", "source_csv": "transfer_comparison.csv", "value": int(comparison["transfer_q2_only_status"].sum()) if not comparison.empty else 0},
        ]
    )
    report = [
        "# Transfer Comparison Report",
        "",
        f"Transfer model: {cfg.display_name} (`{cfg.model_key}`).",
        "",
        f"High-level classification: `{classification}`.",
        "",
        "## Degradation Counts",
        "",
        md_table(degradation_cells, ["model", "quant", "paired_significant_degradations"]),
        "",
        "## Shared Probe Comparison",
        "",
        md_table(
            comparison,
            [
                "probe",
                "primary_fp16_accuracy",
                "transfer_fp16_accuracy",
                "primary_first_paired_degradation",
                "transfer_first_paired_degradation",
                "same_q2_only_status",
            ],
        ),
        "",
        "## Fragility Rank Comparison",
        "",
        md_table(fragility_rank_comparison, ["probe", "primary_fragility_rank", "transfer_fragility_rank"]),
        "",
        "## Claim Check",
        "",
        md_table(claim_check, ["claim", "source_csv", "value"]),
    ]
    (out_dir / "REPORT_TRANSFER_COMPARISON.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote transfer comparison for {args.model_key} to {out_dir}")
    print(f"classification={classification}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
