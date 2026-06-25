from __future__ import annotations

import csv
from pathlib import Path

from src import config


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def pct(value: str | float, digits: int = 0) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def main() -> None:
    report = (config.RESULTS_DIR / "REPORT.md").read_text(encoding="utf-8")
    summary = {(row["probe"], row["quant"]): row for row in read_csv(config.RESULTS_DIR / "summary.csv")}
    death = {row["probe"]: row for row in read_csv(config.RESULTS_DIR / "death_order.csv")}
    fragility = {row["probe"]: row for row in read_csv(config.RESULTS_DIR / "fragility_index.csv")}

    checks = [
        ("arithmetic FP16", pct(summary[("arithmetic", "fp16")]["accuracy"])),
        ("arithmetic Q4", pct(summary[("arithmetic", "q4_k_m")]["accuracy"])),
        ("code Q2 retention", pct(death["code_humaneval"]["retention_at_death"], 1)),
        ("needle Q2 retention", pct(death["needle_haystack"]["retention_at_death"], 1)),
        ("translation Q2 retention", pct(death["translation_ende"]["retention_at_death"], 1)),
        ("trivia Q2 retention", pct(death["trivia_recall"]["retention_at_death"], 1)),
        ("arithmetic FI", f'{float(fragility["arithmetic"]["fragility_index"]):.3f}'),
        ("blimp FI", f'{float(fragility["blimp_grammar"]["fragility_index"]):.3f}'),
        ("needle FP16", pct(summary[("needle_haystack", "fp16")]["accuracy"])),
        ("char FP16", pct(summary[("char_manipulation", "fp16")]["accuracy"])),
    ]
    missing = [label for label, snippet in checks if snippet not in report]
    if missing:
        raise AssertionError(f"report is missing CSV-backed claim snippets: {missing}")
    print(f"verified {len(checks)} report claim snippets against generated CSVs")


if __name__ == "__main__":
    main()
