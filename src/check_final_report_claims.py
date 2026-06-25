from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config


FINAL_REPORT_DIR = config.ROOT_DIR / "final_report"
FINAL_REPORT_PATH = FINAL_REPORT_DIR / "FINAL_REPORT.md"
CLAIM_CHECK_PATH = FINAL_REPORT_DIR / "CLAIM_CHECK.csv"
TRANSFER_MODEL_KEY = "smollm2_1_7b_instruct"
TRANSFER_DIR = config.ROOT_DIR / "results_transfer" / TRANSFER_MODEL_KEY
COMPARISON_DIR = config.ROOT_DIR / "results_transfer" / "comparison" / TRANSFER_MODEL_KEY
COMPARISON_REPORT_PATH = COMPARISON_DIR / "REPORT_TRANSFER_COMPARISON.md"


def read_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"missing required CSV: {path}")
    return pd.read_csv(path)


def read_required_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"missing required artifact: {path}")
    return path.read_text(encoding="utf-8")


def bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def significant_degradations(paired: pd.DataFrame) -> pd.DataFrame:
    significant = bool_series(paired["significant_q_0_05"])
    degradation = paired["direction"].astype(str) == "degradation"
    return paired[significant & degradation].copy()


def degradation_count(paired: pd.DataFrame, quant: str | None = None) -> int:
    rows = significant_degradations(paired)
    if quant is not None:
        rows = rows[rows["quant"] == quant]
    return int(len(rows))


def q2_only_count(comparison: pd.DataFrame, column: str) -> int:
    return int(bool_series(comparison[column]).sum())


def comparison_classification(report_text: str) -> str:
    match = re.search(r"High-level classification:\s*`([^`]+)`", report_text)
    if not match:
        raise ValueError(f"could not find high-level classification in {COMPARISON_REPORT_PATH}")
    return match.group(1)


def conclusion_from_sources(cells: pd.DataFrame, comparison: pd.DataFrame, classification: str) -> str:
    transfer = cells[cells["model"] == "transfer"].set_index("quant")["paired_significant_degradations"].astype(int)
    q4 = int(transfer.get("q4_k_m", 0))
    q3 = int(transfer.get("q3_k_m", 0))
    primary_q2_only = q2_only_count(comparison, "primary_q2_only_status")
    transfer_q2_only = q2_only_count(comparison, "transfer_q2_only_status")
    if classification == "earlier_degradation_in_transfer_model" and (q4 + q3) > 0 and transfer_q2_only < primary_q2_only:
        return "model-family-specific fragility"
    return "not established"


def row(
    *,
    claim: str,
    expected: object,
    actual: object,
    source: str,
    report_snippet: str,
    report_text: str,
) -> dict[str, str]:
    expected_text = str(expected)
    actual_text = str(actual)
    snippet_present = report_snippet in report_text
    status = "PASS" if expected_text == actual_text and snippet_present else "FAIL"
    return {
        "claim": claim,
        "expected": expected_text,
        "actual": actual_text,
        "source": source,
        "report_snippet": report_snippet,
        "snippet_present": str(snippet_present).lower(),
        "status": status,
    }


def build_claim_rows(*, require_final_report: bool = True) -> list[dict[str, str]]:
    qwen_paired = read_required_csv(config.RESULTS_V2_DIR / "paired_significance.csv")
    transfer_paired = read_required_csv(TRANSFER_DIR / "paired_significance.csv")
    comparison = read_required_csv(COMPARISON_DIR / "transfer_comparison.csv")
    cells = read_required_csv(COMPARISON_DIR / "degradation_cell_comparison.csv")
    comparison_report = read_required_text(COMPARISON_REPORT_PATH)
    report_text = read_required_text(FINAL_REPORT_PATH) if require_final_report else ""

    classification = comparison_classification(comparison_report)
    conclusion = conclusion_from_sources(cells, comparison, classification)
    qwen_counts = {
        "total": degradation_count(qwen_paired),
        "q4_k_m": degradation_count(qwen_paired, "q4_k_m"),
        "q3_k_m": degradation_count(qwen_paired, "q3_k_m"),
        "q2_k": degradation_count(qwen_paired, "q2_k"),
    }
    transfer_counts = {
        "total": degradation_count(transfer_paired),
        "q4_k_m": degradation_count(transfer_paired, "q4_k_m"),
        "q3_k_m": degradation_count(transfer_paired, "q3_k_m"),
        "q2_k": degradation_count(transfer_paired, "q2_k"),
    }
    primary_q2_only = q2_only_count(comparison, "primary_q2_only_status")
    transfer_q2_only = q2_only_count(comparison, "transfer_q2_only_status")

    rows = [
        row(
            claim="Qwen v2 paired significant degradation count",
            expected=7,
            actual=qwen_counts["total"],
            source="results_v2/paired_significance.csv",
            report_snippet="Qwen2.5-3B found 7 paired-significant degradation cells",
            report_text=report_text,
        ),
        row(
            claim="Qwen Q4 degradation count",
            expected=0,
            actual=qwen_counts["q4_k_m"],
            source="results_v2/paired_significance.csv",
            report_snippet="Q4=0, Q3=1, Q2=6",
            report_text=report_text,
        ),
        row(
            claim="Qwen Q3 degradation count",
            expected=1,
            actual=qwen_counts["q3_k_m"],
            source="results_v2/paired_significance.csv",
            report_snippet="Q4=0, Q3=1, Q2=6",
            report_text=report_text,
        ),
        row(
            claim="Qwen Q2 degradation count",
            expected=6,
            actual=qwen_counts["q2_k"],
            source="results_v2/paired_significance.csv",
            report_snippet="Q4=0, Q3=1, Q2=6",
            report_text=report_text,
        ),
        row(
            claim="SmolLM2 paired significant degradation count",
            expected=7,
            actual=transfer_counts["total"],
            source="results_transfer/smollm2_1_7b_instruct/paired_significance.csv",
            report_snippet="SmolLM2 found 7 paired-significant degradation cells",
            report_text=report_text,
        ),
        row(
            claim="SmolLM2 Q4 degradation count",
            expected=1,
            actual=transfer_counts["q4_k_m"],
            source="results_transfer/smollm2_1_7b_instruct/paired_significance.csv",
            report_snippet="Q4=1, Q3=2, Q2=4",
            report_text=report_text,
        ),
        row(
            claim="SmolLM2 Q3 degradation count",
            expected=2,
            actual=transfer_counts["q3_k_m"],
            source="results_transfer/smollm2_1_7b_instruct/paired_significance.csv",
            report_snippet="Q4=1, Q3=2, Q2=4",
            report_text=report_text,
        ),
        row(
            claim="SmolLM2 Q2 degradation count",
            expected=4,
            actual=transfer_counts["q2_k"],
            source="results_transfer/smollm2_1_7b_instruct/paired_significance.csv",
            report_snippet="Q4=1, Q3=2, Q2=4",
            report_text=report_text,
        ),
        row(
            claim="Qwen Q2-only shared-probe count",
            expected=5,
            actual=primary_q2_only,
            source="results_transfer/comparison/smollm2_1_7b_instruct/transfer_comparison.csv",
            report_snippet="shared Q2-only probes dropped from 5 in Qwen2.5-3B to 2 in SmolLM2",
            report_text=report_text,
        ),
        row(
            claim="SmolLM2 Q2-only shared-probe count",
            expected=2,
            actual=transfer_q2_only,
            source="results_transfer/comparison/smollm2_1_7b_instruct/transfer_comparison.csv",
            report_snippet="shared Q2-only probes dropped from 5 in Qwen2.5-3B to 2 in SmolLM2",
            report_text=report_text,
        ),
        row(
            claim="SmolLM2 comparison classification",
            expected="earlier_degradation_in_transfer_model",
            actual=classification,
            source="results_transfer/comparison/smollm2_1_7b_instruct/REPORT_TRANSFER_COMPARISON.md",
            report_snippet="earlier_degradation_in_transfer_model",
            report_text=report_text,
        ),
        row(
            claim="final conclusion",
            expected="model-family-specific fragility",
            actual=conclusion,
            source="results_transfer/comparison/smollm2_1_7b_instruct/degradation_cell_comparison.csv",
            report_snippet="model-family-specific fragility",
            report_text=report_text,
        ),
    ]
    if not require_final_report:
        for item in rows:
            item["snippet_present"] = "not_checked"
            item["status"] = "PASS" if item["expected"] == item["actual"] else "FAIL"
    return rows


def write_claim_check(*, require_final_report: bool = True) -> pd.DataFrame:
    FINAL_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = build_claim_rows(require_final_report=require_final_report)
    out = pd.DataFrame(rows)
    out.to_csv(CLAIM_CHECK_PATH, index=False)
    failures = out[out["status"] != "PASS"]
    if not failures.empty:
        failed = "; ".join(failures["claim"].astype(str).tolist())
        raise AssertionError(f"final report claim check failed: {failed}")
    return out


def main() -> None:
    out = write_claim_check(require_final_report=True)
    print(f"wrote {CLAIM_CHECK_PATH}")
    print(f"verified {len(out)} final-report claims")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
