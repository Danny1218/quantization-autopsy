from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config


def load_results(raw_dir: Path) -> pd.DataFrame:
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
                    }
                )
    if not records:
        raise FileNotFoundError(f"no raw result files found in {raw_dir}")
    return pd.DataFrame.from_records(records)


def bootstrap_ci(correct: np.ndarray, n_boot: int = 10000, seed: int = config.SEED) -> tuple[float, float, float]:
    values = correct.astype(float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True)
    means = samples.mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (probe, quant), group in df.groupby(["probe", "quant"], sort=False):
        acc, ci_low, ci_high = bootstrap_ci(group["correct"].to_numpy(dtype=bool))
        rows.append(
            {
                "probe": probe,
                "quant": quant,
                "bits_per_weight": config.BITS_PER_WEIGHT[quant],
                "n": len(group),
                "accuracy": acc,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )
    summary = pd.DataFrame(rows)
    summary["probe"] = pd.Categorical(summary["probe"], categories=config.PROBE_NAMES, ordered=True)
    summary["quant"] = pd.Categorical(summary["quant"], categories=config.QUANT_LEVELS, ordered=True)
    summary = summary.sort_values(["probe", "quant"]).reset_index(drop=True)
    out_path = config.RESULTS_DIR / "summary.csv"
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    return summary


def ci_overlaps(row_a: pd.Series, row_b: pd.Series) -> bool:
    return not (float(row_a["ci_high"]) < float(row_b["ci_low"]) or float(row_b["ci_high"]) < float(row_a["ci_low"]))


def death_order(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for probe in config.PROBE_NAMES:
        probe_df = summary[summary["probe"] == probe].set_index("quant")
        if "fp16" not in probe_df.index:
            continue
        fp16 = probe_df.loc["fp16"]
        fp16_acc = max(float(fp16["accuracy"]), 1e-12)
        death_quant = "survives"
        death_bits = np.nan
        retention_at_death = np.nan
        significant = False
        for quant in config.QUANT_LEVELS[1:]:
            if quant not in probe_df.index:
                continue
            row = probe_df.loc[quant]
            retention = float(row["accuracy"]) / fp16_acc
            is_significant_drop = retention < 0.80 and not ci_overlaps(row, fp16) and float(row["ci_high"]) < float(fp16["ci_low"])
            if is_significant_drop:
                death_quant = quant
                death_bits = float(row["bits_per_weight"])
                retention_at_death = retention
                significant = True
                break
        rows.append(
            {
                "probe": probe,
                "death_quant": death_quant,
                "death_bits": death_bits,
                "retention_at_death": retention_at_death,
                "significant": significant,
            }
        )
    death = pd.DataFrame(rows)
    quant_rank = {q: i for i, q in enumerate(config.QUANT_LEVELS)}
    death["_rank"] = death["death_quant"].map(lambda q: quant_rank.get(q, len(config.QUANT_LEVELS)))
    death = death.sort_values(["_rank", "probe"]).drop(columns=["_rank"]).reset_index(drop=True)
    death.to_csv(config.RESULTS_DIR / "death_order.csv", index=False)
    return death


def fragility_index(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for probe in config.PROBE_NAMES:
        probe_df = summary[summary["probe"] == probe].copy()
        if probe_df.empty or "fp16" not in set(probe_df["quant"]):
            continue
        fp16_acc = max(float(probe_df.loc[probe_df["quant"] == "fp16", "accuracy"].iloc[0]), 1e-12)
        probe_df["retention"] = (probe_df["accuracy"].astype(float) / fp16_acc).clip(lower=0.0, upper=1.0)
        probe_df = probe_df.sort_values("bits_per_weight")
        x = probe_df["bits_per_weight"].to_numpy(dtype=float)
        y = probe_df["retention"].to_numpy(dtype=float)
        area = float(np.trapz(y, x))
        span = max(config.BITS_PER_WEIGHT["fp16"] - config.BITS_PER_WEIGHT["q2_k"], 1e-12)
        fi = 1.0 - (area / span)
        rows.append({"probe": probe, "fragility_index": fi})
    fi_df = pd.DataFrame(rows).sort_values("fragility_index", ascending=False).reset_index(drop=True)
    fi_df.to_csv(config.RESULTS_DIR / "fragility_index.csv", index=False)
    return fi_df


def add_retention(summary: pd.DataFrame) -> pd.DataFrame:
    out = summary.copy()
    out["retention"] = np.nan
    for probe in config.PROBE_NAMES:
        mask = out["probe"] == probe
        fp16 = out.loc[mask & (out["quant"] == "fp16"), "accuracy"]
        if fp16.empty:
            continue
        out.loc[mask, "retention"] = out.loc[mask, "accuracy"].astype(float) / max(float(fp16.iloc[0]), 1e-12)
    return out


def make_plots(summary: pd.DataFrame) -> None:
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = add_retention(summary)
    fi_df = fragility_index(summary)
    fi_order = fi_df["probe"].tolist()

    fig, axes = plt.subplots(3, 4, figsize=(16, 10), sharex=True, sharey=True)
    for ax, probe in zip(axes.flat, config.PROBE_NAMES):
        probe_df = summary[summary["probe"] == probe].sort_values("bits_per_weight", ascending=False)
        x = probe_df["bits_per_weight"].to_numpy(dtype=float)
        y = probe_df["accuracy"].to_numpy(dtype=float)
        ax.plot(x, y, marker="o", linewidth=1.8)
        ax.fill_between(x, probe_df["ci_low"].astype(float), probe_df["ci_high"].astype(float), alpha=0.2)
        ax.set_title(probe)
        ax.set_ylim(0, 1)
        ax.set_xlim(config.BITS_PER_WEIGHT["fp16"], config.BITS_PER_WEIGHT["q2_k"])
        ax.grid(alpha=0.25)
    fig.supxlabel("Bits per weight")
    fig.supylabel("Accuracy")
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "degradation_grid.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 7))
    for probe in fi_order:
        probe_df = summary[summary["probe"] == probe].sort_values("bits_per_weight", ascending=False)
        ax.plot(probe_df["bits_per_weight"], probe_df["retention"].clip(0, 1.1), marker="o", label=probe)
    ax.axhline(0.80, linestyle="--", color="black", linewidth=1)
    ax.set_xlim(config.BITS_PER_WEIGHT["fp16"], config.BITS_PER_WEIGHT["q2_k"])
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Bits per weight")
    ax.set_ylabel("Retention vs FP16")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "retention_overlay.png", dpi=150)
    plt.close(fig)

    matrix = []
    sig = []
    for probe in fi_order:
        probe_df = summary[summary["probe"] == probe].set_index("quant")
        fp16 = probe_df.loc["fp16"]
        row = []
        sig_row = []
        for quant in config.QUANT_LEVELS:
            qrow = probe_df.loc[quant]
            row.append(float(qrow["retention"]))
            sig_row.append(quant != "fp16" and not ci_overlaps(qrow, fp16) and float(qrow["ci_high"]) < float(fp16["ci_low"]))
        matrix.append(row)
        sig.append(sig_row)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(np.clip(matrix, 0, 1.1), aspect="auto", cmap="viridis", vmin=0, vmax=1.1)
    ax.set_yticks(range(len(fi_order)), fi_order)
    ax.set_xticks(range(len(config.QUANT_LEVELS)), config.QUANT_LEVELS, rotation=45, ha="right")
    for y, row in enumerate(sig):
        for x, is_sig in enumerate(row):
            if is_sig:
                ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=1.5))
    fig.colorbar(im, ax=ax, label="Retention")
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "death_order_heatmap.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    bar_df = fi_df.sort_values("fragility_index")
    ax.barh(bar_df["probe"], bar_df["fragility_index"])
    ax.set_xlabel("Fragility index")
    ax.set_xlim(0, max(1.0, float(bar_df["fragility_index"].max()) if not bar_df.empty else 1.0))
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "fragility_bar.png", dpi=150)
    plt.close(fig)


def headline(death: pd.DataFrame, fi_df: pd.DataFrame) -> str:
    if death.empty or fi_df.empty:
        return "No headline: results are incomplete."
    fragile = fi_df.iloc[0]["probe"]
    robust = fi_df.iloc[-1]["probe"]
    fragile_death = death.loc[death["probe"] == fragile, "death_quant"].iloc[0]
    robust_death = death.loc[death["probe"] == robust, "death_quant"].iloc[0]
    return f"{fragile} is most fragile ({fragile_death}); {robust} is most robust ({robust_death})."


def main() -> None:
    df = load_results(config.RAW_RESULTS_DIR)
    summary = summary_table(df)
    death = death_order(summary)
    fi_df = fragility_index(summary)
    make_plots(summary)
    print("\nDeath order")
    print(death.to_string(index=False))
    print("\nTop 3 fragility")
    print(fi_df.head(3).to_string(index=False))
    print("\nBottom 3 fragility")
    print(fi_df.tail(3).to_string(index=False))
    print("\nHeadline")
    print(headline(death, fi_df))


if __name__ == "__main__":
    main()
