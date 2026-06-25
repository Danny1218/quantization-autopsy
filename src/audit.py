from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.analyze import ci_overlaps

AUDIT_DIR = config.RESULTS_DIR / "audit"
AUDIT_PLOTS_DIR = config.PLOTS_DIR / "audit"

NON_FP16_QUANTS = config.QUANT_LEVELS[1:]


def load_raw_results(raw_dir: Path) -> pd.DataFrame:
    records: list[dict] = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                records.append(
                    {
                        "probe": row["probe"],
                        "quant": row["quant"],
                        "id": row["id"],
                        "correct": bool(row["correct"]),
                        "response": row.get("response", ""),
                    }
                )
    if not records:
        raise FileNotFoundError(f"no raw result files found in {raw_dir}")
    df = pd.DataFrame.from_records(records)
    df["probe"] = pd.Categorical(df["probe"], categories=config.PROBE_NAMES, ordered=True)
    df["quant"] = pd.Categorical(df["quant"], categories=config.QUANT_LEVELS, ordered=True)
    return df.sort_values(["probe", "id", "quant"]).reset_index(drop=True)


def make_correctness_matrix(df: pd.DataFrame) -> pd.DataFrame:
    matrix = (
        df.pivot_table(
            index=["probe", "id"],
            columns="quant",
            values="correct",
            aggfunc="first",
            observed=False,
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    missing = [quant for quant in config.QUANT_LEVELS if quant not in matrix.columns]
    if missing:
        raise ValueError(f"missing quant columns in correctness matrix: {missing}")
    for quant in config.QUANT_LEVELS:
        if matrix[quant].isna().any():
            raise ValueError(f"missing correctness values for quant {quant}")
        matrix[quant] = matrix[quant].astype(bool)
    matrix["probe"] = pd.Categorical(matrix["probe"], categories=config.PROBE_NAMES, ordered=True)
    return matrix.sort_values(["probe", "id"]).reset_index(drop=True)


def _safe_rate(numer: int, denom: int) -> float:
    return float(numer / denom) if denom else math.nan


def paired_flip_table(matrix: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for probe in config.PROBE_NAMES:
        probe_df = matrix[matrix["probe"] == probe]
        if probe_df.empty:
            continue
        fp16 = probe_df["fp16"].astype(bool)
        fp16_correct = int(fp16.sum())
        fp16_wrong = int((~fp16).sum())
        for quant in NON_FP16_QUANTS:
            q = probe_df[quant].astype(bool)
            stable_correct = int((fp16 & q).sum())
            stable_wrong = int((~fp16 & ~q).sum())
            b = int((fp16 & ~q).sum())
            c = int((~fp16 & q).sum())
            quant_correct = int(q.sum())
            rows.append(
                {
                    "probe": probe,
                    "quant": quant,
                    "n": int(len(probe_df)),
                    "fp16_correct": fp16_correct,
                    "quant_correct": quant_correct,
                    "stable_correct": stable_correct,
                    "stable_wrong": stable_wrong,
                    "fp16_correct_quant_wrong": b,
                    "fp16_wrong_quant_correct": c,
                    "net_loss": b - c,
                    "retention_among_fp16_correct": _safe_rate(stable_correct, fp16_correct),
                    "recovery_rate_among_fp16_wrong": _safe_rate(c, fp16_wrong),
                }
            )
    out = pd.DataFrame(rows)
    out["probe"] = pd.Categorical(out["probe"], categories=config.PROBE_NAMES, ordered=True)
    out["quant"] = pd.Categorical(out["quant"], categories=NON_FP16_QUANTS, ordered=True)
    return out.sort_values(["probe", "quant"]).reset_index(drop=True)


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    discordant = int(b + c)
    if discordant == 0:
        return 1.0
    tail = min(int(b), int(c))
    probability = sum(math.comb(discordant, k) for k in range(tail + 1)) / (2**discordant)
    return min(1.0, 2.0 * probability)


def add_fdr_bh(pvalues: list[float]) -> list[float]:
    n = len(pvalues)
    if n == 0:
        return []
    indexed = sorted(enumerate(pvalues), key=lambda item: item[1])
    adjusted = [1.0] * n
    running_min = 1.0
    for rank, (original_index, pvalue) in reversed(list(enumerate(indexed, start=1))):
        value = min(running_min, float(pvalue) * n / rank)
        running_min = value
        adjusted[original_index] = min(1.0, value)
    return adjusted


def paired_significance_table(paired: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for row in paired.itertuples(index=False):
        b = int(row.fp16_correct_quant_wrong)
        c = int(row.fp16_wrong_quant_correct)
        if b > c:
            direction = "degradation"
        elif c > b:
            direction = "improvement"
        else:
            direction = "tie/no_discordance"
        rows.append(
            {
                "probe": str(row.probe),
                "quant": str(row.quant),
                "b": b,
                "c": c,
                "p_value": mcnemar_exact_pvalue(b, c),
                "direction": direction,
            }
        )
    out = pd.DataFrame(rows)
    out["q_value_bh"] = add_fdr_bh(out["p_value"].astype(float).tolist())
    out["significant_q_0_05"] = out["q_value_bh"].astype(float) < 0.05
    out = out[["probe", "quant", "b", "c", "p_value", "q_value_bh", "significant_q_0_05", "direction"]]
    out["probe"] = pd.Categorical(out["probe"], categories=config.PROBE_NAMES, ordered=True)
    out["quant"] = pd.Categorical(out["quant"], categories=NON_FP16_QUANTS, ordered=True)
    return out.sort_values(["probe", "quant"]).reset_index(drop=True)


def _ci_death_mask(summary: pd.DataFrame, probe: str) -> dict[str, bool]:
    probe_df = summary[summary["probe"].astype(str) == probe].set_index("quant")
    if "fp16" not in probe_df.index:
        return {quant: False for quant in NON_FP16_QUANTS}
    fp16 = probe_df.loc["fp16"]
    fp16_acc = max(float(fp16["accuracy"]), 1e-12)
    out: dict[str, bool] = {}
    for quant in NON_FP16_QUANTS:
        if quant not in probe_df.index:
            out[quant] = False
            continue
        row = probe_df.loc[quant]
        retention = float(row["accuracy"]) / fp16_acc
        out[quant] = retention < 0.80 and not ci_overlaps(row, fp16) and float(row["ci_high"]) < float(fp16["ci_low"])
    return out


def _first_true(mask: dict[str, bool]) -> str:
    for quant in NON_FP16_QUANTS:
        if mask.get(quant, False):
            return quant
    return "survives"


def _first_persistent(mask: dict[str, bool]) -> str:
    for idx, quant in enumerate(NON_FP16_QUANTS):
        suffix = NON_FP16_QUANTS[idx:]
        if all(mask.get(q, False) for q in suffix):
            return quant
    return "survives"


def _first_retention_below_80(summary: pd.DataFrame, probe: str) -> str:
    probe_df = summary[summary["probe"].astype(str) == probe].set_index("quant")
    if "fp16" not in probe_df.index:
        return "survives"
    fp16_acc = max(float(probe_df.loc["fp16", "accuracy"]), 1e-12)
    for quant in NON_FP16_QUANTS:
        if quant in probe_df.index and float(probe_df.loc[quant, "accuracy"]) / fp16_acc < 0.80:
            return quant
    return "survives"


def _monotonicity_violations(summary: pd.DataFrame, probe: str) -> int:
    probe_df = summary[summary["probe"].astype(str) == probe].set_index("quant")
    accuracies = [float(probe_df.loc[quant, "accuracy"]) for quant in config.QUANT_LEVELS if quant in probe_df.index]
    return sum(1 for left, right in zip(accuracies, accuracies[1:]) if right > left)


def _interpretation_flag(
    *,
    baseline_class: str,
    first_ci_death: str,
    first_paired_degradation: str,
    first_retention_below_80: str,
    persistent_ci_death: str,
    persistent_paired_death: str,
    monotonicity_violations: int,
) -> str:
    if baseline_class == "ceiling":
        return "ceiling_fp16_baseline"
    has_any_hit = any(
        value != "survives"
        for value in [
            first_ci_death,
            first_paired_degradation,
            first_retention_below_80,
            persistent_ci_death,
            persistent_paired_death,
        ]
    )
    if monotonicity_violations and has_any_hit:
        return "non_monotonic"
    if baseline_class in {"floor", "weak_baseline"}:
        return "low_fp16_baseline"
    if persistent_ci_death != "survives" or persistent_paired_death != "survives":
        return "clean_degradation"
    if first_ci_death == "q2_k" or first_paired_degradation == "q2_k":
        return "q2_only_degradation"
    return "survives"


def first_hit_and_persistent_death(summary: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    paired_df = paired.copy()
    if "significant_q_0_05" not in paired_df.columns:
        paired_df = paired_significance_table(paired_df)
    calibration = calibration_report(summary).set_index("probe")
    rows: list[dict] = []
    for probe in config.PROBE_NAMES:
        ci_mask = _ci_death_mask(summary, probe)
        paired_probe = paired_df[paired_df["probe"].astype(str) == probe].set_index("quant")
        paired_mask = {
            quant: bool(
                quant in paired_probe.index
                and bool(paired_probe.loc[quant, "significant_q_0_05"])
                and str(paired_probe.loc[quant, "direction"]) == "degradation"
            )
            for quant in NON_FP16_QUANTS
        }
        first_ci_death = _first_true(ci_mask)
        first_paired_degradation = _first_true(paired_mask)
        first_retention = _first_retention_below_80(summary, probe)
        persistent_ci = _first_persistent(ci_mask)
        persistent_paired = _first_persistent(paired_mask)
        violations = _monotonicity_violations(summary, probe)
        baseline_class = str(calibration.loc[probe, "baseline_class"]) if probe in calibration.index else "usable"
        rows.append(
            {
                "probe": probe,
                "first_ci_death_quant": first_ci_death,
                "first_paired_degradation_quant": first_paired_degradation,
                "first_retention_below_80_quant": first_retention,
                "persistent_ci_death_quant": persistent_ci,
                "persistent_paired_death_quant": persistent_paired,
                "monotonicity_violations": violations,
                "interpretation_flag": _interpretation_flag(
                    baseline_class=baseline_class,
                    first_ci_death=first_ci_death,
                    first_paired_degradation=first_paired_degradation,
                    first_retention_below_80=first_retention,
                    persistent_ci_death=persistent_ci,
                    persistent_paired_death=persistent_paired,
                    monotonicity_violations=violations,
                ),
            }
        )
    out = pd.DataFrame(rows)
    out["probe"] = pd.Categorical(out["probe"], categories=config.PROBE_NAMES, ordered=True)
    return out.sort_values("probe").reset_index(drop=True)


def _baseline_class(fp16_accuracy: float) -> str:
    if fp16_accuracy < 0.10:
        return "floor"
    if fp16_accuracy < 0.25:
        return "weak_baseline"
    if fp16_accuracy <= 0.95:
        return "usable"
    return "ceiling"


def calibration_report(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for probe in config.PROBE_NAMES:
        fp16 = summary[(summary["probe"].astype(str) == probe) & (summary["quant"].astype(str) == "fp16")]
        if fp16.empty:
            continue
        row = fp16.iloc[0]
        accuracy = float(row["accuracy"])
        ci_low = float(row["ci_low"])
        ci_high = float(row["ci_high"])
        baseline = _baseline_class(accuracy)
        zero_width = ci_low == ci_high
        if baseline == "floor":
            note = "FP16 is below 10%; degradation is hard to interpret."
        elif baseline == "weak_baseline":
            note = "FP16 is weak; treat absolute failures as task/model difficulty."
        elif baseline == "ceiling":
            note = "FP16 is at/near ceiling; useful mainly for catastrophic failure checks."
        else:
            note = "FP16 baseline is usable for degradation analysis."
        if zero_width:
            note += " Bootstrap CI has zero width."
        rows.append(
            {
                "probe": probe,
                "fp16_accuracy": accuracy,
                "fp16_ci_low": ci_low,
                "fp16_ci_high": ci_high,
                "baseline_class": baseline,
                "zero_width_ci": zero_width,
                "interpretability_note": note,
            }
        )
    out = pd.DataFrame(rows)
    out["probe"] = pd.Categorical(out["probe"], categories=config.PROBE_NAMES, ordered=True)
    return out.sort_values("probe").reset_index(drop=True)


def ensure_audit_dirs() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    (AUDIT_DIR / "failure_samples").mkdir(parents=True, exist_ok=True)


def write_audit_tables(summary: pd.DataFrame, raw_dir: Path = config.RAW_RESULTS_DIR) -> dict[str, pd.DataFrame]:
    ensure_audit_dirs()
    raw = load_raw_results(raw_dir)
    matrix = make_correctness_matrix(raw)
    paired = paired_flip_table(matrix)
    significance = paired_significance_table(paired)
    persistence = first_hit_and_persistent_death(summary, significance)
    calibration = calibration_report(summary)

    paired.to_csv(AUDIT_DIR / "paired_flip_table.csv", index=False)
    significance.to_csv(AUDIT_DIR / "paired_significance.csv", index=False)
    persistence.to_csv(AUDIT_DIR / "death_persistence.csv", index=False)
    calibration.to_csv(AUDIT_DIR / "calibration_report.csv", index=False)

    return {
        "raw": raw,
        "matrix": matrix,
        "paired": paired,
        "significance": significance,
        "persistence": persistence,
        "calibration": calibration,
    }


def plot_paired_net_loss_heatmap(paired: pd.DataFrame) -> None:
    matrix = paired.pivot(index="probe", columns="quant", values="net_loss").reindex(config.PROBE_NAMES)
    fig, ax = plt.subplots(figsize=(9, 7))
    vmax = max(1.0, float(np.nanmax(np.abs(matrix.to_numpy(dtype=float)))))
    im = ax.imshow(matrix.to_numpy(dtype=float), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_xticks(range(len(NON_FP16_QUANTS)), NON_FP16_QUANTS, rotation=45, ha="right")
    for y in range(matrix.shape[0]):
        for x in range(matrix.shape[1]):
            value = matrix.iloc[y, x]
            ax.text(x, y, f"{int(value)}", ha="center", va="center", fontsize=8)
    ax.set_title("Paired net loss vs FP16")
    fig.colorbar(im, ax=ax, label="FP16-correct lost minus recovered")
    fig.tight_layout()
    fig.savefig(AUDIT_PLOTS_DIR / "paired_net_loss_heatmap.png", dpi=150)
    plt.close(fig)


def plot_retention_among_fp16_correct_overlay(paired: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    x = np.arange(len(NON_FP16_QUANTS))
    for probe in config.PROBE_NAMES:
        rows = paired[paired["probe"].astype(str) == probe].set_index("quant").reindex(NON_FP16_QUANTS)
        ax.plot(x, rows["retention_among_fp16_correct"].astype(float), marker="o", label=probe)
    ax.set_xticks(x, NON_FP16_QUANTS, rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction of FP16-correct items still correct")
    ax.set_title("Paired retention among FP16-correct items")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(AUDIT_PLOTS_DIR / "retention_among_fp16_correct_overlay.png", dpi=150)
    plt.close(fig)


def plot_baseline_calibration_bar(calibration: pd.DataFrame) -> None:
    colors = {
        "floor": "#b2182b",
        "weak_baseline": "#ef8a62",
        "usable": "#67a9cf",
        "ceiling": "#2166ac",
    }
    ordered = calibration.copy()
    ordered["probe"] = pd.Categorical(ordered["probe"], categories=config.PROBE_NAMES, ordered=True)
    ordered = ordered.sort_values("probe")
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(ordered))
    bar_colors = [colors[str(cls)] for cls in ordered["baseline_class"]]
    ax.bar(x, ordered["fp16_accuracy"].astype(float), color=bar_colors)
    ax.set_xticks(x, ordered["probe"], rotation=45, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("FP16 accuracy")
    ax.set_title("Baseline calibration by probe")
    ax.axhline(0.10, color="black", linestyle="--", linewidth=0.8)
    ax.axhline(0.25, color="black", linestyle="--", linewidth=0.8)
    ax.axhline(0.95, color="black", linestyle="--", linewidth=0.8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, label=label) for label, color in colors.items()]
    ax.legend(handles=handles, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(AUDIT_PLOTS_DIR / "baseline_calibration_bar.png", dpi=150)
    plt.close(fig)


def _quant_position(value: str) -> float:
    if value == "survives" or not value:
        return float(len(NON_FP16_QUANTS))
    return float(NON_FP16_QUANTS.index(value)) if value in NON_FP16_QUANTS else float("nan")


def plot_death_persistence_comparison(persistence: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    y = np.arange(len(config.PROBE_NAMES))
    fields = [
        ("first_ci_death_quant", "first CI death", "o"),
        ("persistent_ci_death_quant", "persistent CI death", "s"),
        ("first_paired_degradation_quant", "first paired degradation", "^"),
    ]
    offsets = [-0.18, 0.0, 0.18]
    for (field, label, marker), offset in zip(fields, offsets):
        x = [_quant_position(str(value)) for value in persistence[field]]
        ax.scatter(x, y + offset, marker=marker, label=label, s=55)
    ax.set_yticks(y, persistence["probe"])
    ax.set_xticks(range(len(NON_FP16_QUANTS) + 1), NON_FP16_QUANTS + ["survives"], rotation=45, ha="right")
    ax.set_xlim(-0.5, len(NON_FP16_QUANTS) + 0.5)
    ax.set_title("First-hit vs persistent death")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(AUDIT_PLOTS_DIR / "death_persistence_comparison.png", dpi=150)
    plt.close(fig)


def make_audit_plots(tables: dict[str, pd.DataFrame]) -> None:
    ensure_audit_dirs()
    plot_paired_net_loss_heatmap(tables["paired"])
    plot_retention_among_fp16_correct_overlay(tables["paired"])
    plot_baseline_calibration_bar(tables["calibration"])
    plot_death_persistence_comparison(tables["persistence"])


def _markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    rows = []
    for _, row in df.loc[:, columns].iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                if math.isnan(value):
                    values.append("")
                else:
                    values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        rows.append(values)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(values) + " |" for values in rows]
    return "\n".join([header, separator, *body])


def _format_death_summary(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for probe in config.PROBE_NAMES:
        mask = _ci_death_mask(summary, probe)
        rows.append({"probe": probe, "first_ci_death_quant": _first_true(mask)})
    return pd.DataFrame(rows)


def generate_audit_report(
    summary: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    out_path: Path = config.RESULTS_DIR / "REPORT_v1_AUDIT.md",
) -> None:
    paired_sig = tables["significance"]
    calibration = tables["calibration"]
    persistence = tables["persistence"]
    death_summary = _format_death_summary(summary)
    first_paired = persistence[["probe", "first_paired_degradation_quant", "persistent_paired_death_quant", "interpretation_flag"]]

    significant = paired_sig[(paired_sig["significant_q_0_05"]) & (paired_sig["direction"] == "degradation")]
    sig_summary = (
        significant.groupby("probe", observed=False)["quant"]
        .apply(lambda values: ", ".join(str(value) for value in values))
        .reset_index(name="paired_degradation_quants")
    )
    sig_summary = sig_summary[sig_summary["paired_degradation_quants"] != ""]

    class_counts = calibration["baseline_class"].value_counts().reindex(["floor", "weak_baseline", "usable", "ceiling"], fill_value=0)
    arithmetic = persistence[persistence["probe"].astype(str) == "arithmetic"].iloc[0]
    arithmetic_note = "Arithmetic's Q4_K_M CI hit is non-persistent/non-monotonic." if (
        str(arithmetic["first_ci_death_quant"]) == "q4_k_m"
        and str(arithmetic["persistent_ci_death_quant"]) == "survives"
        and int(arithmetic["monotonicity_violations"]) > 0
    ) else "Arithmetic did not show the expected non-persistent Q4_K_M pattern in this audit."

    lines = [
        "# V1 Audit: Qwen2.5-3B Quantization Autopsy",
        "",
        "## Revised Conservative TL;DR",
        "",
        "The v1 run is valuable as a pilot, but the stronger item-paired audit makes the result more cautious: several apparent deaths are Q2-only or non-persistent, and some probes have weak or ceiling FP16 baselines. Treat `survives` as `no statistically significant degradation versus FP16`, not as high absolute performance.",
        "",
        arithmetic_note,
        "",
        "## Current Death Order Summary",
        "",
        _markdown_table(death_summary, ["probe", "first_ci_death_quant"]),
        "",
        "## Paired Significance Summary",
        "",
        "Exact two-sided binomial tests are run on paired discordant items, then adjusted with Benjamini-Hochberg FDR across all probe/quant comparisons.",
        "",
        _markdown_table(first_paired, ["probe", "first_paired_degradation_quant", "persistent_paired_death_quant", "interpretation_flag"]),
        "",
    ]
    if sig_summary.empty:
        lines.extend(["No paired degradation survived q < 0.05.", ""])
    else:
        lines.extend([
            "Paired significant degradation by probe:",
            "",
            _markdown_table(sig_summary, ["probe", "paired_degradation_quants"]),
            "",
        ])
    lines.extend(
        [
            "## Calibration Report Summary",
            "",
            f"Baseline classes: floor={int(class_counts['floor'])}, weak_baseline={int(class_counts['weak_baseline'])}, usable={int(class_counts['usable'])}, ceiling={int(class_counts['ceiling'])}.",
            "",
            _markdown_table(calibration, ["probe", "fp16_accuracy", "baseline_class", "zero_width_ci"]),
            "",
            "## First-Hit vs Persistent Death",
            "",
            _markdown_table(
                persistence,
                [
                    "probe",
                    "first_ci_death_quant",
                    "first_paired_degradation_quant",
                    "first_retention_below_80_quant",
                    "persistent_ci_death_quant",
                    "persistent_paired_death_quant",
                    "monotonicity_violations",
                    "interpretation_flag",
                ],
            ),
            "",
            "## Audit Plots",
            "",
            "![paired net loss heatmap](plots/audit/paired_net_loss_heatmap.png)",
            "",
            "![paired retention overlay](plots/audit/retention_among_fp16_correct_overlay.png)",
            "",
            "![baseline calibration](plots/audit/baseline_calibration_bar.png)",
            "",
            "![death persistence comparison](plots/audit/death_persistence_comparison.png)",
            "",
            "## Should We Continue?",
            "",
            "Yes, but treat this as a pilot. The v1 run already shows useful failure structure, especially around Q2_K and arithmetic, but a v2 run should use calibrated probes and paired statistics as the primary analysis rather than a post-hoc audit.",
            "",
            "## Recommended V2 Run",
            "",
            "- Add new calibrated prompts under `probes_v2_calibrated/` instead of overwriting `probes/`.",
            "- Prioritize arithmetic, code, translation, trivia, needle retrieval, and one robust control.",
            "- Run the first v2 sweep on FP16, Q4_K_M, Q3_K_M, and Q2_K before expanding the full ladder.",
            "- Use paired item-level significance as the default death rule.",
            "",
            "## Outputs",
            "",
            "- `results/audit/paired_flip_table.csv`",
            "- `results/audit/paired_significance.csv`",
            "- `results/audit/death_persistence.csv`",
            "- `results/audit/calibration_report.csv`",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_audit(raw_dir: Path = config.RAW_RESULTS_DIR) -> dict[str, pd.DataFrame]:
    summary_path = config.RESULTS_DIR / "summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    summary = pd.read_csv(summary_path)
    tables = write_audit_tables(summary, raw_dir=raw_dir)
    make_audit_plots(tables)
    generate_audit_report(summary, tables)
    return tables
