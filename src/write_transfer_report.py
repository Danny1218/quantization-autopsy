from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.compare_transfer import read_required
from src.decide_transfer_next_phase import recommendation_from_artifacts
from src.model_registry import get_model_config
from src.write_report_v2 import md_table


def significant_degradations(sig: pd.DataFrame) -> pd.DataFrame:
    if sig.empty:
        return sig
    return sig[(sig["significant_q_0_05"] == True) & (sig["direction"] == "degradation")].copy()


def q2_pattern_text(cells: pd.DataFrame) -> str:
    rows = cells.pivot(index="quant", columns="model", values="paired_significant_degradations").fillna(0)
    pieces = []
    for model in ["primary_v2", "transfer"]:
        if model not in rows.columns:
            pieces.append(f"{model}: missing")
            continue
        q4 = int(rows.loc["q4_k_m", model]) if "q4_k_m" in rows.index else 0
        q3 = int(rows.loc["q3_k_m", model]) if "q3_k_m" in rows.index else 0
        q2 = int(rows.loc["q2_k", model]) if "q2_k" in rows.index else 0
        pieces.append(f"{model}: Q4={q4}, Q3={q3}, Q2={q2}")
    return "; ".join(pieces)


def model_degradation_counts(cells: pd.DataFrame, model: str) -> dict[str, int]:
    rows = cells[cells["model"] == model]
    return {
        str(row["quant"]): int(row["paired_significant_degradations"])
        for _, row in rows.iterrows()
    }


def deployment_implication_text(cells: pd.DataFrame, primary_q2_only_count: int, transfer_q2_only_count: int) -> str:
    transfer_counts = model_degradation_counts(cells, "transfer")
    q4 = transfer_counts.get("q4_k_m", 0)
    q3 = transfer_counts.get("q3_k_m", 0)
    q2 = transfer_counts.get("q2_k", 0)
    early = q4 + q3
    if early > 0:
        return (
            f"This transfer run contradicts a universal Qwen-derived Q2-only deployment rule: "
            f"SmolLM2 has {early} paired-significant Q4/Q3 degradation cells "
            f"(Q4={q4}, Q3={q3}) in addition to Q2={q2}. "
            f"Only {transfer_q2_only_count} shared probes are Q2-only in SmolLM2 versus "
            f"{primary_q2_only_count} in Qwen2.5-3B, so current evidence supports a "
            "model-family-specific fragility result rather than a cross-model rule."
        )
    if q2 > 0:
        return (
            f"SmolLM2 preserves the mostly-Q2-only deployment pattern: Q4={q4}, Q3={q3}, Q2={q2}, "
            f"with {transfer_q2_only_count} shared Q2-only probes. Current evidence supports "
            "Q4_K_M/Q3_K_M as safer local deployment candidates for this transfer family."
        )
    return (
        f"SmolLM2 shows no paired-significant transfer degradation cells at the targeted levels "
        f"(Q4={q4}, Q3={q3}, Q2={q2}). Current evidence weakens the Qwen-derived fragility rule "
        "for this smaller family and motivates adding another model family before generalizing."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--primary-results-dir", type=Path, default=config.RESULTS_V2_DIR)
    parser.add_argument("--results-root", type=Path, default=config.ROOT_DIR / "results_transfer")
    parser.add_argument("--comparison-dir", type=Path)
    args = parser.parse_args()

    cfg = get_model_config(args.model_key)
    transfer_dir = args.results_root / args.model_key
    comparison_dir = args.comparison_dir or (args.results_root / "comparison" / args.model_key)

    summary = read_required(transfer_dir, "summary.csv", "transfer")
    sig = read_required(transfer_dir, "paired_significance.csv", "transfer")
    persistence = read_required(transfer_dir, "death_persistence.csv", "transfer")
    calibration = read_required(transfer_dir, "calibration_report.csv", "transfer")
    fragility = read_required(transfer_dir, "fragility_index.csv", "transfer")
    comparison = read_required(comparison_dir, "transfer_comparison.csv", "comparison")
    fragility_compare = read_required(comparison_dir, "fragility_rank_comparison.csv", "comparison")
    cells = read_required(comparison_dir, "degradation_cell_comparison.csv", "comparison")

    significant = significant_degradations(sig)
    recommendation, context = recommendation_from_artifacts(
        model_key=args.model_key,
        primary_results_dir=args.primary_results_dir,
        transfer_results_dir=transfer_dir,
        comparison_dir=comparison_dir,
    )
    transfer_q2_only_count = int(comparison["transfer_q2_only_status"].sum()) if not comparison.empty else 0
    primary_q2_only_count = int(comparison["primary_q2_only_status"].sum()) if not comparison.empty else 0
    claim_check = pd.DataFrame(
        [
            {"claim": "transfer probes analyzed", "source_csv": "summary.csv", "value": int(summary["probe"].nunique())},
            {"claim": "transfer paired significant degradations", "source_csv": "paired_significance.csv", "value": int(len(significant))},
            {"claim": "primary q2-only shared probes", "source_csv": "transfer_comparison.csv", "value": primary_q2_only_count},
            {"claim": "transfer q2-only shared probes", "source_csv": "transfer_comparison.csv", "value": transfer_q2_only_count},
            {"claim": "next recommendation", "source_csv": "comparison artifacts", "value": recommendation},
        ]
    )
    tldr = (
        f"{cfg.display_name} transfer run has {len(significant)} paired-significant degradation cells. "
        f"Q2-only shared-probe count: primary={primary_q2_only_count}, transfer={transfer_q2_only_count}."
    )
    deployment_text = deployment_implication_text(cells, primary_q2_only_count, transfer_q2_only_count)
    lines = [
        "# Transfer Run Report",
        "",
        "## TL;DR",
        "",
        tldr,
        "",
        "## Model and Setup",
        "",
        f"- model_key: `{cfg.model_key}`",
        f"- display_name: {cfg.display_name}",
        f"- family: {cfg.family}",
        f"- size_label: {cfg.size_label}",
        f"- gguf_prefix: `{cfg.gguf_prefix}`",
        "",
        "## Probe Calibration",
        "",
        md_table(calibration, ["probe", "fp16_accuracy", "baseline_class", "recommendation"]),
        "",
        "## Paired Degradation Results",
        "",
        md_table(significant, ["probe", "quant", "b", "c", "q_value_bh", "direction"]),
        "",
        "## First-Hit vs Persistent-Death Table",
        "",
        md_table(persistence, ["probe", "first_paired_degradation", "persistent_paired_death", "monotonicity_violations"]),
        "",
        "## Comparison to Qwen2.5-3B Primary V2",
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
        "## Does Mostly Q2-Only Replicate?",
        "",
        q2_pattern_text(cells),
        "",
        "## Fragility Ordering Comparison",
        "",
        md_table(fragility_compare, ["probe", "primary_fragility_rank", "transfer_fragility_rank"]),
        "",
        "Transfer fragility ranking:",
        "",
        md_table(fragility, ["probe", "fragility_index"]),
        "",
        "## Deployment Implications",
        "",
        deployment_text,
        "",
        "## Limitations",
        "",
        "- Transfer conclusions require complete, calibrated FP16/quant pairs.",
        "- Exact-match and regex scorers can under-credit semantically correct generations.",
        "- This report compares against the frozen Qwen2.5-3B primary v2 run.",
        "",
        "## Next Recommendation",
        "",
        f"`{recommendation}`",
        "",
        md_table(pd.DataFrame([context]), list(context.keys())),
        "",
        "## Claim Check",
        "",
        md_table(claim_check, ["claim", "source_csv", "value"]),
    ]
    out_path = transfer_dir / "REPORT_TRANSFER.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
