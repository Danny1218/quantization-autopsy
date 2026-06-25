from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.check_final_report_claims import (
    COMPARISON_DIR,
    FINAL_REPORT_DIR,
    TRANSFER_DIR,
    build_claim_rows,
    significant_degradations,
    write_claim_check,
)


FIGURES_DIR = FINAL_REPORT_DIR / "figures"
QUANT_LABELS = {
    "q4_k_m": "Q4_K_M",
    "q3_k_m": "Q3_K_M",
    "q2_k": "Q2_K",
}
QUANT_ORDER = ["q4_k_m", "q3_k_m", "q2_k"]


def require_path(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"missing required {label}: {path}")
    return path


def read_csv(path: Path, label: str) -> pd.DataFrame:
    require_path(path, label)
    return pd.read_csv(path)


def read_text(path: Path, label: str) -> str:
    require_path(path, label)
    return path.read_text(encoding="utf-8")


def rel(path: Path) -> str:
    try:
        return path.relative_to(FINAL_REPORT_DIR).as_posix()
    except ValueError:
        return path.relative_to(config.ROOT_DIR).as_posix()


def md_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_No rows available._"
    rows: list[list[str]] = []
    for _, row in df.loc[:, columns].iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        rows.append(values)
    return "\n".join(
        [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
            *["| " + " | ".join(values) + " |" for values in rows],
        ]
    )


def quant_counts_from_paired(paired: pd.DataFrame) -> dict[str, int]:
    sig = significant_degradations(paired)
    return {quant: int((sig["quant"] == quant).sum()) for quant in QUANT_ORDER}


def compact_counts(counts: dict[str, int]) -> str:
    return f"Q4={counts['q4_k_m']}, Q3={counts['q3_k_m']}, Q2={counts['q2_k']}"


def plot_single_counts(counts: dict[str, int], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = [QUANT_LABELS[q] for q in QUANT_ORDER]
    values = [counts[q] for q in QUANT_ORDER]
    ax.bar(labels, values, color=["#4C78A8", "#F58518", "#E45756"])
    ax.set_ylabel("Paired-significant degradation cells")
    ax.set_title(title)
    ax.set_ylim(0, max(values + [1]) + 1)
    for index, value in enumerate(values):
        ax.text(index, value + 0.08, str(value), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_side_by_side_counts(cells: pd.DataFrame, path: Path) -> None:
    pivot = cells.pivot(index="quant", columns="model", values="paired_significant_degradations").reindex(QUANT_ORDER)
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(QUANT_ORDER))
    width = 0.36
    primary = [int(v) for v in pivot["primary_v2"].tolist()]
    transfer = [int(v) for v in pivot["transfer"].tolist()]
    ax.bar([i - width / 2 for i in x], primary, width=width, label="Qwen2.5-3B", color="#4C78A8")
    ax.bar([i + width / 2 for i in x], transfer, width=width, label="SmolLM2 1.7B", color="#E45756")
    ax.set_xticks(list(x), [QUANT_LABELS[q] for q in QUANT_ORDER])
    ax.set_ylabel("Paired-significant degradation cells")
    ax.set_title("Degradation Counts by Quant")
    ax.legend()
    ax.set_ylim(0, max(primary + transfer + [1]) + 1)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_first_degradation(comparison: pd.DataFrame, path: Path) -> None:
    level_order = ["q4_k_m", "q3_k_m", "q2_k", "survives"]
    level_labels = ["Q4_K_M", "Q3_K_M", "Q2_K", "survives"]
    level_index = {level: idx for idx, level in enumerate(level_order)}
    rows = comparison.sort_values("probe")
    y = list(range(len(rows)))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        [level_index.get(v, len(level_order) - 1) - 0.06 for v in rows["primary_first_paired_degradation"]],
        y,
        label="Qwen2.5-3B",
        color="#4C78A8",
        marker="o",
    )
    ax.scatter(
        [level_index.get(v, len(level_order) - 1) + 0.06 for v in rows["transfer_first_paired_degradation"]],
        y,
        label="SmolLM2 1.7B",
        color="#E45756",
        marker="s",
    )
    ax.set_yticks(y, rows["probe"].tolist())
    ax.set_xticks(list(range(len(level_labels))), level_labels)
    ax.set_xlabel("First paired degradation level")
    ax.set_title("First Paired Degradation by Shared Probe")
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_fragility_ranks(rank_compare: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(rank_compare["primary_fragility_rank"], rank_compare["transfer_fragility_rank"], color="#54A24B")
    for _, row in rank_compare.iterrows():
        ax.annotate(row["probe"], (row["primary_fragility_rank"], row["transfer_fragility_rank"]), fontsize=8)
    max_rank = int(max(rank_compare["primary_fragility_rank"].max(), rank_compare["transfer_fragility_rank"].max()))
    ax.plot([1, max_rank], [1, max_rank], linestyle="--", color="#888888", linewidth=1)
    ax.set_xlabel("Qwen2.5-3B fragility rank")
    ax.set_ylabel("SmolLM2 fragility rank")
    ax.set_title("Fragility Rank Comparison")
    ax.set_xticks(range(1, max_rank + 1))
    ax.set_yticks(range(1, max_rank + 1))
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def generate_figures(
    qwen_paired: pd.DataFrame,
    transfer_paired: pd.DataFrame,
    cells: pd.DataFrame,
    comparison: pd.DataFrame,
    rank_compare: pd.DataFrame,
) -> dict[str, Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures = {
        "qwen_counts": FIGURES_DIR / "qwen_v2_paired_degradation_counts.png",
        "smollm_counts": FIGURES_DIR / "smollm2_paired_degradation_counts.png",
        "comparison_counts": FIGURES_DIR / "degradation_count_comparison.png",
        "first_degradation": FIGURES_DIR / "first_paired_degradation_by_shared_probe.png",
        "fragility_ranks": FIGURES_DIR / "fragility_rank_comparison.png",
    }
    plot_single_counts(quant_counts_from_paired(qwen_paired), "Qwen2.5-3B V2 Degradation Counts", figures["qwen_counts"])
    plot_single_counts(quant_counts_from_paired(transfer_paired), "SmolLM2 1.7B Transfer Degradation Counts", figures["smollm_counts"])
    plot_side_by_side_counts(cells, figures["comparison_counts"])
    plot_first_degradation(comparison, figures["first_degradation"])
    plot_fragility_ranks(rank_compare, figures["fragility_ranks"])
    return figures


def significant_table(paired: pd.DataFrame) -> pd.DataFrame:
    return significant_degradations(paired).sort_values(["quant", "probe"])


def bool_count(df: pd.DataFrame, column: str) -> int:
    values = df[column]
    if values.dtype == bool:
        return int(values.sum())
    return int(values.astype(str).str.lower().isin({"true", "1", "yes"}).sum())


def build_abstract(qwen_counts: dict[str, int], transfer_counts: dict[str, int], primary_q2_only: int, transfer_q2_only: int) -> str:
    return "\n".join(
        [
            "# Abstract",
            "",
            (
                "Quantization often gets summarized as an average benchmark loss, but deployment failures "
                "usually arrive as capability-specific regressions. This project builds a paired, item-level "
                "GGUF quantization fragility benchmark to ask which capability families degrade first and "
                "whether that death order transfers across model families. A calibrated Qwen2.5-3B Instruct "
                f"targeted run found {sum(qwen_counts.values())} paired-significant degradation cells "
                f"({compact_counts(qwen_counts)}), a mostly Q2_K-driven pattern. A second-family SmolLM2 "
                f"1.7B Instruct transfer run passed FP16 calibration with five usable/target baselines, then "
                f"found {sum(transfer_counts.values())} paired-significant degradation cells "
                f"({compact_counts(transfer_counts)}). Shared Q2-only probes dropped from {primary_q2_only} "
                f"in Qwen2.5-3B to {transfer_q2_only} in SmolLM2, and the comparison classified SmolLM2 as "
                "`earlier_degradation_in_transfer_model`. The result is not a universal Qwen-derived "
                "deployment rule. Instead, current evidence supports model-family-specific fragility: Q2_K "
                "is broadly risky in both models, but Q4_K_M and Q3_K_M safety did not transfer cleanly. "
                "The package includes reproducibility commands, final figures, and a generated claim-check "
                "CSV so each public numerical claim can be traced back to source artifacts."
            ),
            "",
        ]
    )


def build_reproducibility() -> str:
    return "\n".join(
        [
            "# Reproducibility",
            "",
            "This package is designed to be regenerated from local artifacts without internet access. Raw generations and local GGUF model files are intentionally ignored by git, so a fresh machine must regenerate raw outputs from local model files before re-running analyses.",
            "",
            "## Environment Assumptions",
            "",
            "- Windows PowerShell.",
            "- Python 3.12 virtual environment at `.venv/`.",
            "- Dependencies installed from `requirements.txt`.",
            "- `llama-cpp-python` installed with a working CPU or CUDA backend.",
            "- Local GGUF files under `models/`.",
            "",
            "## Required Local GGUF Models",
            "",
            "- `models/qwen2.5-3b-instruct-fp16.gguf`",
            "- `models/qwen2.5-3b-instruct-q4_k_m.gguf`",
            "- `models/qwen2.5-3b-instruct-q3_k_m.gguf`",
            "- `models/qwen2.5-3b-instruct-q2_k.gguf`",
            "- `models/smollm2-1.7b-instruct-fp16.gguf`",
            "- `models/smollm2-1.7b-instruct-q4_k_m.gguf`",
            "- `models/smollm2-1.7b-instruct-q3_k_m.gguf`",
            "- `models/smollm2-1.7b-instruct-q2_k.gguf`",
            "",
            "## Commands",
            "",
            "V1 audit from frozen v1 outputs:",
            "",
            "```powershell",
            ".\\.venv\\Scripts\\python.exe src\\run_audit.py",
            ".\\.venv\\Scripts\\python.exe src\\validate_audit.py",
            "```",
            "",
            "V2 Qwen analysis from existing v2 raw outputs:",
            "",
            "```powershell",
            ".\\.venv\\Scripts\\python.exe src\\analyze_v2.py",
            ".\\.venv\\Scripts\\python.exe src\\write_report_v2.py",
            ".\\.venv\\Scripts\\python.exe src\\decide_next_phase.py",
            "```",
            "",
            "SmolLM2 transfer analysis from existing transfer raw outputs:",
            "",
            "```powershell",
            ".\\.venv\\Scripts\\python.exe src\\analyze_transfer.py --model-key smollm2_1_7b_instruct",
            ".\\.venv\\Scripts\\python.exe src\\compare_transfer.py --model-key smollm2_1_7b_instruct",
            ".\\.venv\\Scripts\\python.exe src\\write_transfer_report.py --model-key smollm2_1_7b_instruct",
            ".\\.venv\\Scripts\\python.exe src\\decide_transfer_next_phase.py --model-key smollm2_1_7b_instruct",
            "```",
            "",
            "Final report generation and claim checking:",
            "",
            "```powershell",
            ".\\.venv\\Scripts\\python.exe src\\write_final_report.py",
            ".\\.venv\\Scripts\\python.exe src\\check_final_report_claims.py",
            "```",
            "",
            "To regenerate raw outputs locally, follow the README sections for v1, v2 calibration/sweep, and transfer calibration/sweep. Do not commit raw JSONL generations or model files.",
            "",
        ]
    )


def build_limitations() -> str:
    return "\n".join(
        [
            "# Limitations",
            "",
            "## Methodological Limitations",
            "",
            "- The final claim rests on two model families, not a broad population of model families.",
            "- The transfer matrix is targeted: FP16, Q4_K_M, Q3_K_M, and Q2_K. It is not a full seven-level transfer ladder.",
            "- Probe prompts are fixed; prompt variants and random seeds were not swept.",
            "",
            "## Scoring Limitations",
            "",
            "- Exact-match and regex scorers can under-credit semantically correct generations.",
            "- Code probes use automated correctness checks and may miss partial-credit behavior.",
            "- Log-likelihood and generated-answer probes are mixed in one benchmark, which makes probe-level interpretation more reliable than a single aggregate score.",
            "- Weak or floor FP16 baselines should not carry headline claims.",
            "",
            "## Model-Selection Limitations",
            "",
            "- Qwen2.5-3B and SmolLM2 1.7B are both small instruct models.",
            "- A third family would better separate general deployment guidance from family-specific behavior.",
            "",
            "## Hardware Limitations",
            "",
            "- No 7B confirmation was run because local hardware did not have enough VRAM/disk margin for the original 7B plan.",
            "- Some conclusions are therefore about small-model quantization fragility, not all deployment settings.",
            "",
            "## Statistical Limitations",
            "",
            "- Paired item-level significance is the primary evidence, but each probe has 100 items.",
            "- Multiple-testing correction is applied within the generated analysis, but wider prompt/model sweeps would add new multiplicity questions.",
            "- Bootstrap confidence intervals are secondary evidence, not the headline decision rule.",
            "",
            "## Deployment Limitations",
            "",
            "- `survives` means no paired-significant degradation relative to FP16 in this matrix, not high absolute capability.",
            "- Quantization recommendations should be recalibrated for the exact model family, task mix, and scorer used in deployment.",
            "",
        ]
    )


def build_results_index() -> str:
    artifacts = [
        ("results/REPORT.md", "Original v1 pilot report."),
        ("results/REPORT_v1_AUDIT.md", "V1 audit report with paired degradation and calibration review."),
        ("results/audit/paired_significance.csv", "V1 audit paired item-level significance table."),
        ("results/audit/death_persistence.csv", "V1 audit death/persistence table."),
        ("results_v2/REPORT_v2_TARGETED.md", "Frozen calibrated Qwen2.5-3B v2 targeted report."),
        ("results_v2/paired_significance.csv", "Qwen v2 paired item-level significance source for headline counts."),
        ("results_v2/calibration_report.csv", "Qwen v2 FP16 baseline calibration report."),
        ("results_v2/fragility_index.csv", "Qwen v2 probe fragility ranking."),
        ("results_v2/plots/v2_paired_net_loss_heatmap.png", "Qwen v2 paired net-loss heatmap."),
        ("results_transfer/smollm2_1_7b_instruct/REPORT_TRANSFER.md", "SmolLM2 transfer report."),
        ("results_transfer/smollm2_1_7b_instruct/paired_significance.csv", "SmolLM2 paired significance source for headline counts."),
        ("results_transfer/smollm2_1_7b_instruct/calibration_report.csv", "SmolLM2 FP16 transfer calibration report."),
        ("results_transfer/smollm2_1_7b_instruct/fragility_index.csv", "SmolLM2 transfer fragility ranking."),
        ("results_transfer/comparison/smollm2_1_7b_instruct/REPORT_TRANSFER_COMPARISON.md", "Cross-model comparison report."),
        ("results_transfer/comparison/smollm2_1_7b_instruct/transfer_comparison.csv", "Shared-probe comparison and Q2-only status source."),
        ("results_transfer/comparison/smollm2_1_7b_instruct/degradation_cell_comparison.csv", "Side-by-side degradation counts by quant."),
        ("results_transfer/comparison/smollm2_1_7b_instruct/fragility_rank_comparison.csv", "Cross-model fragility rank comparison."),
        ("final_report/CLAIM_CHECK.csv", "Final public-report claim verification table."),
    ]
    lines = ["# Results Index", ""]
    for path, description in artifacts:
        lines.append(f"- `{path}` - {description}")
    lines.extend(
        [
            "",
            "Final figures generated from CSVs:",
            "",
            "- `final_report/figures/qwen_v2_paired_degradation_counts.png`",
            "- `final_report/figures/smollm2_paired_degradation_counts.png`",
            "- `final_report/figures/degradation_count_comparison.png`",
            "- `final_report/figures/first_paired_degradation_by_shared_probe.png`",
            "- `final_report/figures/fragility_rank_comparison.png`",
            "",
        ]
    )
    return "\n".join(lines)


def build_final_report(
    *,
    qwen_counts: dict[str, int],
    transfer_counts: dict[str, int],
    qwen_calibration: pd.DataFrame,
    transfer_calibration: pd.DataFrame,
    qwen_significant: pd.DataFrame,
    transfer_significant: pd.DataFrame,
    comparison: pd.DataFrame,
    rank_compare: pd.DataFrame,
    claim_rows: list[dict[str, str]],
    figures: dict[str, Path],
) -> str:
    primary_q2_only = bool_count(comparison, "primary_q2_only_status")
    transfer_q2_only = bool_count(comparison, "transfer_q2_only_status")
    same_first = comparison[comparison["same_first_degradation_level"].astype(str).str.lower().isin({"true", "1"})]["probe"].tolist()
    diverged_first = comparison[~comparison["same_first_degradation_level"].astype(str).str.lower().isin({"true", "1"})]["probe"].tolist()
    claim_df = pd.DataFrame(claim_rows)[["claim", "source", "actual", "status"]]

    return "\n".join(
        [
            "# The Quantization Autopsy: Capability Fragility Is Model-Family-Specific",
            "",
            "## Abstract / TL;DR",
            "",
            (
                f"Qwen2.5-3B found 7 paired-significant degradation cells in the calibrated v2 targeted run "
                f"({compact_counts(qwen_counts)}), a mostly Q2-only pattern. SmolLM2 found 7 "
                f"paired-significant degradation cells in the transfer run ({compact_counts(transfer_counts)}), "
                f"including earlier Q4/Q3 degradation. The shared Q2-only probes dropped from 5 in Qwen2.5-3B "
                f"to 2 in SmolLM2, and the cross-model comparison classified the transfer run as "
                "`earlier_degradation_in_transfer_model`. The final conclusion is model-family-specific "
                "fragility: Q2_K is broadly risky in both models, but Q4_K_M/Q3_K_M safety did not transfer "
                "as a universal deployment rule."
            ),
            "",
            f"![Side-by-side degradation counts]({rel(figures['comparison_counts'])})",
            "",
            "## Research Question",
            "",
            "The project asks whether quantization failure can be understood at the capability level instead of only as aggregate benchmark loss. The concrete goals were to identify which capabilities degrade first under GGUF quantization and to test whether the observed death order transfers across model families.",
            "",
            "## Experimental Timeline",
            "",
            "- V1 pilot: broad probe battery over the Qwen GGUF ladder, useful for finding failure modes but not yet calibrated enough for headline claims.",
            "- V1 audit: paired item-level audit of the frozen v1 artifacts, with calibration review and failure sampling.",
            "- V2 calibrated Qwen run: targeted calibrated probe suite for Qwen2.5-3B across FP16, Q4_K_M, Q3_K_M, and Q2_K.",
            "- SmolLM2 transfer run: second-family validation on SmolLM2 1.7B Instruct using the same targeted transfer matrix and shared probes.",
            "",
            "## Methods",
            "",
            "- GGUF quant levels: v1 used the full local ladder where available; the calibrated v2 and transfer evidence use FP16, Q4_K_M, Q3_K_M, and Q2_K.",
            "- Primary evidence: paired item-level significance comparing FP16 correctness against each quant level on the same items.",
            "- Secondary evidence: calibration tables, bootstrap confidence intervals, retention curves, and fragility indices.",
            "- Decoding: deterministic generation with fixed seed and zero temperature where generation is used.",
            "- Scoring families: exact-match generated answers, regex/format scoring, code correctness checks, and log-likelihood choice scoring depending on probe type.",
            "- Headline rule: weak, floor, or ceiling FP16 baselines are treated cautiously and should not carry unsupported deployment claims.",
            "",
            "## Qwen2.5-3B Result",
            "",
            (
                f"The calibrated Qwen2.5-3B v2 run found {sum(qwen_counts.values())} paired-significant "
                f"degradation cells: {compact_counts(qwen_counts)}. This supports a mostly Q2-only conclusion "
                "for this Qwen run. It is a single-model deployment result, not a universal quantization rule."
            ),
            "",
            md_table(qwen_calibration, ["probe", "fp16_accuracy", "baseline_class", "recommendation"]),
            "",
            md_table(qwen_significant, ["probe", "quant", "b", "c", "q_value_bh", "direction"]),
            "",
            f"![Qwen v2 paired degradation counts]({rel(figures['qwen_counts'])})",
            "",
            "## SmolLM2 Transfer Result",
            "",
            (
                f"SmolLM2 1.7B Instruct passed the transfer calibration gate with 5 usable/target FP16 baselines. "
                f"The transfer run then found {sum(transfer_counts.values())} paired-significant degradation "
                f"cells: {compact_counts(transfer_counts)}. The shared Q2-only probes dropped from {primary_q2_only} "
                f"in Qwen2.5-3B to {transfer_q2_only} in SmolLM2, and the comparison classification was "
                "`earlier_degradation_in_transfer_model`."
            ),
            "",
            md_table(transfer_calibration, ["probe", "fp16_accuracy", "baseline_class", "recommendation"]),
            "",
            md_table(transfer_significant, ["probe", "quant", "b", "c", "q_value_bh", "direction"]),
            "",
            f"![SmolLM2 paired degradation counts]({rel(figures['smollm_counts'])})",
            "",
            "## Cross-Model Comparison",
            "",
            "The shared-probe table shows where the Qwen death order replicated and where it diverged.",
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
            f"First paired degradation replicated on: {', '.join(same_first) if same_first else 'none'}.",
            f"First paired degradation diverged on: {', '.join(diverged_first) if diverged_first else 'none'}.",
            "",
            f"![First paired degradation by shared probe]({rel(figures['first_degradation'])})",
            "",
            "Fragility rank comparison:",
            "",
            md_table(rank_compare, ["probe", "primary_fragility_rank", "transfer_fragility_rank"]),
            "",
            f"![Fragility rank comparison]({rel(figures['fragility_ranks'])})",
            "",
            "## Main Finding",
            "",
            "Model-family-specific fragility is the main finding. Q2_K is broadly risky in both models, but Q4_K_M and Q3_K_M safety is not universal: SmolLM2 showed paired-significant Q4/Q3 degradation where Qwen2.5-3B mostly concentrated losses at Q2_K.",
            "",
            "## Deployment Recommendations",
            "",
            "- For Qwen2.5-3B, Q4_K_M looked safe in the targeted matrix and Q2_K was broadly unsafe.",
            "- For SmolLM2 1.7B, do not assume Q4_K_M/Q3_K_M are safe; paired-significant Q4/Q3 degradation appeared.",
            "- For unknown models, calibrate before adopting a quant level. A quant choice that survives on one family may fail earlier on another.",
            "",
            "## Limitations",
            "",
            "- Two model families only.",
            "- Targeted four-level matrix, not a full seven-level ladder for every transfer model.",
            "- Exact-match and regex scoring can under-credit valid outputs.",
            "- Weak/floor probes should not carry headline claims.",
            "- No human semantic grading.",
            "- No 7B confirmation due local hardware constraints.",
            "",
            "## What Would Strengthen The Result",
            "",
            "- Add a third model family.",
            "- Run a 7B same-family validation.",
            "- Add a human-labeled failure taxonomy.",
            "- Add a harder but calibrated needle probe.",
            "- Repeat with multiple random seeds or prompt variants.",
            "",
            "## Conclusion",
            "",
            "The project succeeded in showing that aggregate degradation hides capability- and family-specific patterns. Current evidence supports model-family-specific quantization fragility rather than a universal Qwen-derived deployment rule.",
            "",
            "## Claim Check",
            "",
            "The generated claim-check table is `final_report/CLAIM_CHECK.csv`. A compact view:",
            "",
            md_table(claim_df, ["claim", "source", "actual", "status"]),
            "",
        ]
    )


def main() -> None:
    FINAL_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    read_text(config.RESULTS_DIR / "REPORT.md", "v1 pilot report")
    read_text(config.RESULTS_DIR / "REPORT_v1_AUDIT.md", "v1 audit report")
    read_text(config.RESULTS_V2_DIR / "REPORT_v2_TARGETED.md", "v2 targeted report")
    read_text(TRANSFER_DIR / "REPORT_TRANSFER.md", "SmolLM2 transfer report")
    read_text(COMPARISON_DIR / "REPORT_TRANSFER_COMPARISON.md", "transfer comparison report")

    qwen_paired = read_csv(config.RESULTS_V2_DIR / "paired_significance.csv", "Qwen v2 paired significance")
    qwen_calibration = read_csv(config.RESULTS_V2_DIR / "calibration_report.csv", "Qwen v2 calibration")
    transfer_paired = read_csv(TRANSFER_DIR / "paired_significance.csv", "SmolLM2 paired significance")
    transfer_calibration = read_csv(TRANSFER_DIR / "calibration_report.csv", "SmolLM2 calibration")
    comparison = read_csv(COMPARISON_DIR / "transfer_comparison.csv", "transfer comparison")
    rank_compare = read_csv(COMPARISON_DIR / "fragility_rank_comparison.csv", "fragility rank comparison")
    cells = read_csv(COMPARISON_DIR / "degradation_cell_comparison.csv", "degradation cell comparison")

    qwen_counts = quant_counts_from_paired(qwen_paired)
    transfer_counts = quant_counts_from_paired(transfer_paired)
    figures = generate_figures(qwen_paired, transfer_paired, cells, comparison, rank_compare)
    claim_rows = build_claim_rows(require_final_report=False)

    primary_q2_only = bool_count(comparison, "primary_q2_only_status")
    transfer_q2_only = bool_count(comparison, "transfer_q2_only_status")
    (FINAL_REPORT_DIR / "ABSTRACT.md").write_text(
        build_abstract(qwen_counts, transfer_counts, primary_q2_only, transfer_q2_only),
        encoding="utf-8",
    )
    (FINAL_REPORT_DIR / "REPRODUCIBILITY.md").write_text(build_reproducibility(), encoding="utf-8")
    (FINAL_REPORT_DIR / "LIMITATIONS.md").write_text(build_limitations(), encoding="utf-8")
    (FINAL_REPORT_DIR / "RESULTS_INDEX.md").write_text(build_results_index(), encoding="utf-8")
    (FINAL_REPORT_DIR / "FINAL_REPORT.md").write_text(
        build_final_report(
            qwen_counts=qwen_counts,
            transfer_counts=transfer_counts,
            qwen_calibration=qwen_calibration,
            transfer_calibration=transfer_calibration,
            qwen_significant=significant_table(qwen_paired),
            transfer_significant=significant_table(transfer_paired),
            comparison=comparison,
            rank_compare=rank_compare,
            claim_rows=claim_rows,
            figures=figures,
        ),
        encoding="utf-8",
    )
    claim_check = write_claim_check(require_final_report=True)
    print(f"wrote final report package to {FINAL_REPORT_DIR}")
    print(f"verified {len(claim_check)} final-report claims")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
