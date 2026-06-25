from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import config
from src.analyze import bootstrap_ci, ci_overlaps
from src.audit import add_fdr_bh, mcnemar_exact_pvalue
from src.calibrate_v2 import baseline_class, recommendation


def load_raw(raw_dir: Path) -> pd.DataFrame:
    records = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    records.append({"probe": row["probe"], "quant": row["quant"], "id": row["id"], "correct": bool(row["correct"])})
    if not records:
        raise FileNotFoundError(f"no raw v2 results found in {raw_dir}")
    return pd.DataFrame(records)


def available_quants(df: pd.DataFrame) -> list[str]:
    present = set(df["quant"].astype(str))
    return [quant for quant in config.QUANT_LEVELS if quant in present]


def summary_table(df: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    rows = []
    for (probe, quant), group in df.groupby(["probe", "quant"], sort=False):
        acc, ci_low, ci_high = bootstrap_ci(group["correct"].to_numpy(dtype=bool))
        rows.append({"probe": probe, "quant": quant, "bits_per_weight": config.BITS_PER_WEIGHT[quant], "n": len(group), "accuracy": acc, "ci_low": ci_low, "ci_high": ci_high})
    out = pd.DataFrame(rows)
    out["quant"] = pd.Categorical(out["quant"], categories=config.QUANT_LEVELS, ordered=True)
    out = out.sort_values(["probe", "quant"]).reset_index(drop=True)
    out.to_csv(results_dir / "summary.csv", index=False)
    return out


def paired_tables(df: pd.DataFrame, results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for probe in sorted(df["probe"].unique()):
        fp16 = df[(df["probe"] == probe) & (df["quant"] == "fp16")].set_index("id")
        if fp16.empty:
            continue
        for quant in [q for q in available_quants(df) if q != "fp16"]:
            qdf = df[(df["probe"] == probe) & (df["quant"] == quant)].set_index("id")
            ids = sorted(set(fp16.index) & set(qdf.index))
            if not ids:
                continue
            f = fp16.loc[ids, "correct"].astype(bool)
            q = qdf.loc[ids, "correct"].astype(bool)
            stable_correct = int((f & q).sum())
            stable_wrong = int((~f & ~q).sum())
            b = int((f & ~q).sum())
            c = int((~f & q).sum())
            fp16_correct = int(f.sum())
            fp16_wrong = int((~f).sum())
            rows.append({
                "probe": probe,
                "quant": quant,
                "n": len(ids),
                "fp16_correct": fp16_correct,
                "quant_correct": int(q.sum()),
                "stable_correct": stable_correct,
                "stable_wrong": stable_wrong,
                "fp16_correct_quant_wrong": b,
                "fp16_wrong_quant_correct": c,
                "net_loss": b - c,
                "retention_among_fp16_correct": stable_correct / fp16_correct if fp16_correct else math.nan,
                "recovery_rate_among_fp16_wrong": c / fp16_wrong if fp16_wrong else math.nan,
            })
    paired = pd.DataFrame(rows)
    paired.to_csv(results_dir / "paired_flip_table.csv", index=False)
    sig_rows = []
    for row in paired.itertuples(index=False):
        b = int(row.fp16_correct_quant_wrong)
        c = int(row.fp16_wrong_quant_correct)
        direction = "degradation" if b > c else "improvement" if c > b else "tie/no_discordance"
        sig_rows.append({"probe": row.probe, "quant": row.quant, "b": b, "c": c, "p_value": mcnemar_exact_pvalue(b, c), "direction": direction})
    sig = pd.DataFrame(sig_rows)
    if not sig.empty:
        sig["q_value_bh"] = add_fdr_bh(sig["p_value"].astype(float).tolist())
        sig["significant_q_0_05"] = sig["q_value_bh"].astype(float) < 0.05
        sig = sig[["probe", "quant", "b", "c", "p_value", "q_value_bh", "significant_q_0_05", "direction"]]
    sig.to_csv(results_dir / "paired_significance.csv", index=False)
    return paired, sig


def calibration_report(summary: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    rows = []
    for probe in sorted(summary["probe"].unique()):
        row = summary[(summary["probe"] == probe) & (summary["quant"] == "fp16")]
        if row.empty:
            continue
        fp16 = row.iloc[0]
        label = baseline_class(float(fp16["accuracy"]))
        rows.append({"probe": probe, "fp16_accuracy": fp16["accuracy"], "fp16_ci_low": fp16["ci_low"], "fp16_ci_high": fp16["ci_high"], "baseline_class": label, "recommendation": recommendation(label)})
    out = pd.DataFrame(rows)
    out.to_csv(results_dir / "calibration_report.csv", index=False)
    return out


def _first(values: dict[str, bool], quants: list[str]) -> str:
    for quant in quants:
        if values.get(quant, False):
            return quant
    return "survives"


def _persistent(values: dict[str, bool], quants: list[str]) -> str:
    for idx, quant in enumerate(quants):
        if all(values.get(q, False) for q in quants[idx:]):
            return quant
    return "survives"


def death_persistence(summary: pd.DataFrame, sig: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    global_quants = [q for q in config.QUANT_LEVELS if q in set(summary["quant"].astype(str)) and q != "fp16"]
    rows = []
    for probe in sorted(summary["probe"].unique()):
        pdf = summary[summary["probe"] == probe].set_index("quant")
        if "fp16" not in pdf.index:
            continue
        quants = [q for q in global_quants if q in pdf.index]
        fp16 = pdf.loc["fp16"]
        fp16_acc = max(float(fp16["accuracy"]), 1e-12)
        ci_mask = {}
        retention_mask = {}
        accuracies = [float(pdf.loc[q, "accuracy"]) for q in ["fp16", *quants] if q in pdf.index]
        for quant in quants:
            row = pdf.loc[quant]
            retention = float(row["accuracy"]) / fp16_acc
            retention_mask[quant] = retention < 0.80
            ci_mask[quant] = retention < 0.80 and not ci_overlaps(row, fp16) and float(row["ci_high"]) < float(fp16["ci_low"])
        sp = sig[sig["probe"] == probe].set_index("quant") if not sig.empty else pd.DataFrame()
        paired_mask = {quant: bool(quant in sp.index and bool(sp.loc[quant, "significant_q_0_05"]) and str(sp.loc[quant, "direction"]) == "degradation") for quant in quants}
        violations = sum(1 for left, right in zip(accuracies, accuracies[1:]) if right > left)
        rows.append({
            "probe": probe,
            "first_retention_below_80": _first(retention_mask, quants),
            "first_ci_death": _first(ci_mask, quants),
            "first_paired_degradation": _first(paired_mask, quants),
            "persistent_ci_death": _persistent(ci_mask, quants),
            "persistent_paired_death": _persistent(paired_mask, quants),
            "monotonicity_violations": violations,
            "survival_note": "survives means no significant degradation relative to FP16",
        })
    out = pd.DataFrame(rows)
    out.to_csv(results_dir / "death_persistence.csv", index=False)
    return out


def fragility_index(summary: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    rows = []
    for probe in sorted(summary["probe"].unique()):
        pdf = summary[summary["probe"] == probe].copy()
        if "fp16" not in set(pdf["quant"]):
            continue
        fp16 = max(float(pdf[pdf["quant"] == "fp16"]["accuracy"].iloc[0]), 1e-12)
        pdf["retention"] = (pdf["accuracy"].astype(float) / fp16).clip(0, 1)
        pdf = pdf.sort_values("bits_per_weight")
        if len(pdf) < 2:
            continue
        span = max(float(pdf["bits_per_weight"].max() - pdf["bits_per_weight"].min()), 1e-12)
        area = float(np.trapz(pdf["retention"], pdf["bits_per_weight"]))
        rows.append({"probe": probe, "fragility_index": 1 - area / span})
    out = pd.DataFrame(rows).sort_values("fragility_index", ascending=False)
    out.to_csv(results_dir / "fragility_index.csv", index=False)
    return out


def make_plots(summary: pd.DataFrame, paired: pd.DataFrame, persistence: pd.DataFrame, calibration: pd.DataFrame, fragility: pd.DataFrame, results_dir: Path) -> None:
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    quants = [q for q in config.QUANT_LEVELS if q in set(summary["quant"].astype(str))]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), sharex=True, sharey=True)
    for ax, probe in zip(axes.flat, sorted(summary["probe"].unique())):
        pdf = summary[summary["probe"] == probe].set_index("quant").reindex(quants).dropna(subset=["accuracy"])
        ax.plot(pdf["bits_per_weight"], pdf["accuracy"], marker="o")
        ax.fill_between(pdf["bits_per_weight"], pdf["ci_low"], pdf["ci_high"], alpha=0.2)
        ax.set_title(probe)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "v2_accuracy_grid.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    for probe in sorted(summary["probe"].unique()):
        pdf = summary[summary["probe"] == probe].set_index("quant").reindex(quants).dropna(subset=["accuracy"]).copy()
        fp16 = max(float(pdf.loc["fp16", "accuracy"]), 1e-12) if "fp16" in pdf.index else 1e-12
        ax.plot(pdf["bits_per_weight"], (pdf["accuracy"] / fp16).clip(0, 1.1), marker="o", label=probe)
    ax.axhline(0.8, color="black", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "v2_retention_overlay.png", dpi=150)
    plt.close(fig)

    if not paired.empty:
        matrix = paired.pivot(index="probe", columns="quant", values="net_loss")
        fig, ax = plt.subplots(figsize=(9, 7))
        vmax = max(1.0, float(np.nanmax(np.abs(matrix.to_numpy(dtype=float)))))
        im = ax.imshow(matrix.to_numpy(dtype=float), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_yticks(range(len(matrix.index)), matrix.index)
        ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
        fig.colorbar(im, ax=ax, label="net loss")
        fig.tight_layout()
        fig.savefig(plots_dir / "v2_paired_net_loss_heatmap.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    xlabels = [q for q in config.QUANT_LEVELS if q != "fp16"] + ["survives"]
    for field, marker in [("first_ci_death", "o"), ("persistent_ci_death", "s"), ("first_paired_degradation", "^")]:
        x = [xlabels.index(v) if v in xlabels else len(xlabels) - 1 for v in persistence[field]]
        ax.scatter(x, range(len(persistence)), marker=marker, label=field)
    ax.set_yticks(range(len(persistence)), persistence["probe"])
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=45, ha="right")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "v2_death_persistence.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(calibration))
    ax.bar(x, calibration["fp16_accuracy"])
    ax.set_ylim(0, 1)
    ax.set_xticks(x, calibration["probe"], rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(plots_dir / "v2_calibration_bar.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(fragility["probe"], fragility["fragility_index"])
    fig.tight_layout()
    fig.savefig(plots_dir / "v2_fragility_bar.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_V2_DIR)
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw(args.results_dir / "raw")
    summary = summary_table(raw, args.results_dir)
    paired, sig = paired_tables(raw, args.results_dir)
    calibration = calibration_report(summary, args.results_dir)
    persistence = death_persistence(summary, sig, args.results_dir)
    fragility = fragility_index(summary, args.results_dir)
    make_plots(summary, paired, persistence, calibration, fragility, args.results_dir)
    print(f"analyzed v2 results in {args.results_dir}")
    if set(config.QUANT_LEVELS) - set(available_quants(raw)):
        print("missing quants:", ", ".join(q for q in config.QUANT_LEVELS if q not in set(available_quants(raw))))


if __name__ == "__main__":
    main()
